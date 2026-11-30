import argparse
import logging
import math

import torch

from src.data.datasets import PairedDataset, RealDataset
from src.eval.metrics import gaussian_w2, latent_features
from src.models.pix2pix import PatchDiscriminator, init_weights
from src.logging_config import log_startup, setup_logging
from src.models.vae import VAE, LatentDiscriminator
from src.train.common import Timer, ckpt_path, linear_decay, lsgan_d, lsgan_g, make_loader, save_grid
from src.train.losses import latent_d_loss, latent_enc_loss, vae_loss
from src.utils import ROOT, load_config, seed_everything

logger = logging.getLogger(__name__)


# This function repeats a data loader forever.
# It goes through all batches of the loader.
# When they finish, it starts the loader again.
# This keeps real photo batches available during VAE1 training.
def cycle(loader):
    while True:
        yield from loader


# This function measures the gap between real and synthetic latents.
# It encodes up to 100 samples from each dataset without gradients.
# It makes short feature summaries and calculates their Wasserstein distance.
# It sets the model back to training mode and returns the distance.
@torch.no_grad()
def latent_gap(vae, real_ds, paired_ds, dev, n=100):
    vae.eval()
    zr = torch.cat([vae.encode(real_ds[i]["r"][None].to(dev))[0] for i in range(min(n, len(real_ds)))])
    zx = torch.cat([vae.encode(paired_ds[i]["x"][None].to(dev))[0] for i in range(min(n, len(paired_ds)))])
    vae.train()
    return gaussian_w2(latent_features(zr), latent_features(zx))


# This function trains either VAE1 or VAE2.
# VAE2 uses clean images, while VAE1 uses both synthetic and real photos.
# It uses reconstruction, KL and GAN losses, and VAE1 can also use a latent discriminator.
# It saves samples and a checkpoint after each epoch, and logs the latent gap for VAE1.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["vae1", "vae2"], required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--decay-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--no-latent-disc", action="store_true", help="fallback: VAE1 without D_R,X")
    ap.add_argument("--kl-weight", type=float, default=0.01)
    ap.add_argument("--name", default=None)
    ap.add_argument("--init", default=None, help="checkpoint name to continue from (weights only; optimizers start fresh)")
    args = ap.parse_args()
    name = args.name or args.which + ("_nolat" if args.no_latent_disc else "")
    setup_logging(f"train_{name}")
    cfg = load_config()
    log_startup(logger, f"{args.which} training", **vars(args))
    seed_everything(cfg["seed"])
    dev = "cuda"
    bs = args.batch_size or cfg["train"]["batch_size"]
    alpha, nw = cfg["loss"]["alpha"], cfg["train"]["num_workers"]
    lr, betas = cfg["train"]["lr"], tuple(cfg["train"]["betas"])

    paired = make_loader(PairedDataset("train", cfg), bs, True, nw)
    val_paired = PairedDataset("val", cfg)
    vae1 = args.which == "vae1"
    if vae1:
        real_ds = RealDataset("train_r", cfg)
        real_it = cycle(make_loader(real_ds, bs, True, nw))
        real_val = RealDataset("test", cfg, train=False)
    vae = VAE(cfg["latent_channels"]).to(dev)
    if args.init:
        vae.load_state_dict(torch.load(ckpt_path(f"{args.init}.pth", cfg), map_location=dev)["vae"])
        logger.info("Initialised VAE weights from %s.pth", args.init)
    D = init_weights(PatchDiscriminator(in_ch=3)).to(dev)
    use_lat = vae1 and not args.no_latent_disc
    DL = LatentDiscriminator(cfg["latent_channels"]).to(dev) if use_lat else None
    oV = torch.optim.Adam(vae.parameters(), lr, betas=betas)
    oD = torch.optim.Adam(D.parameters(), lr, betas=betas)
    oL = torch.optim.Adam(DL.parameters(), lr, betas=betas) if use_lat else None
    scheds = [linear_decay(o, args.epochs, args.decay_epochs) for o in (oV, oD, oL) if o is not None]
    logger.info("VAE params=%.1fM latent_discriminator=%s batch_size=%d", sum(p.numel() for p in vae.parameters()) / 1e6,
                "on" if use_lat else "off", bs)

    timer, it = Timer(), 0
    for ep in range(args.epochs):
        vae.train()
        for b in paired:
            # domain batches: VAE2 -> y ; VAE1 -> x and r
            imgs = [b["x"] if vae1 else b["y"]] + ([next(real_it)["r"]] if vae1 else [])
            imgs = [i.to(dev) for i in imgs]
            outs = [vae(i) for i in imgs]  # (recon, mu, logvar)
            zs = [vae.sample(o[1], o[2]) for o in outs]

            # image discriminator
            oD.zero_grad()
            ld = sum(lsgan_d(D(i), D(o[0].detach())) for i, o in zip(imgs, outs)) / len(imgs)
            ld.backward()
            oD.step()
            # latent discriminator
            if use_lat:
                oL.zero_grad()
                zx_, zr_ = zs[0].detach(), zs[1].detach()
                ll = latent_d_loss(DL(zr_), DL(zx_))
                ll.backward()
                oL.step()
            # VAE
            oV.zero_grad()
            tot, parts = 0, {}
            for i, o in zip(imgs, outs):
                l, p = vae_loss(o[0], i, o[1], o[2], alpha, args.kl_weight)
                tot = tot + l + lsgan_g(D(o[0]))
                parts = p
            if use_lat:
                tot = tot + latent_enc_loss(DL(zs[1]), DL(zs[0]))
            tot.backward()
            oV.step()
            it += 1
            if it % 50 == 0:
                if not math.isfinite(tot.item()):
                    logger.error("Non-finite loss at iteration %d: training has diverged", it)
                logger.info("ep %d it %d loss %.3f kl %.3f l1 %.4f D %.3f%s %.0fs", ep, it, tot.item(), parts["kl"],
                            parts["l1"], ld.item(), f" DL {ll.item():.3f}" if use_lat else "", timer.elapsed())
            if args.max_iters and it >= args.max_iters:
                break
        for s in scheds:
            s.step()
        vae.eval()
        with torch.no_grad():
            vb = torch.utils.data.default_collate([val_paired[i] for i in range(4)])
            cols = [vb["x"] if vae1 else vb["y"]]
            cols.append(vae.decode(vae.encode(cols[0].to(dev))[0]).cpu())
            if vae1:
                rb = torch.utils.data.default_collate([real_val[i] for i in range(4)])["r"]
                cols += [rb, vae.decode(vae.encode(rb.to(dev))[0]).cpu()]
            save_grid(ROOT / "outputs" / name / "samples" / f"ep{ep:03d}.png", cols)
        msg = f"epoch {ep} done"
        if vae1:
            msg += f" W(Z_R,Z_X)={latent_gap(vae, real_val, val_paired, dev):.4f}"
        logger.info(msg)
        torch.save({"vae": vae.state_dict(), "epoch": ep}, ckpt_path(f"{name}.pth", cfg))
        logger.info("Checkpoint saved: %s (epoch %d)", ckpt_path(f"{name}.pth", cfg).name, ep)
        if args.max_iters and it >= args.max_iters:
            break
    logger.info("done %d iters %.0fs", it, timer.elapsed())


if __name__ == "__main__":
    main()
