"""Train the latent mapping network T on synthetic pairs with both VAEs frozen (paper eq. 5-6).

L_T = lambda1 * l1(T(z_x), z_y) + LSGAN(G_Y(T(z_x))) + lambda2 * FM,
FM  = feature matching between G_Y(T(z_x)) and G_Y(z_y) on the discriminator and on VGG19.

python -m src.train.train_mapping --epochs 20 --decay-epochs 10                  # variant B (local only)
python -m src.train.train_mapping --use-global --name map_full                   # variant C
python -m src.train.train_mapping --use-global --fusion sum --name map_nofuse    # variant D
The training mask is the ground-truth defect mask from the degradation pipeline.
"""
import argparse
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.data.datasets import PairedDataset
from src.logging_config import log_startup, setup_logging
from src.models.mapping import MappingNetwork
from src.models.pix2pix import PatchDiscriminator, init_weights
from src.models.vae import VAE
from src.train.common import Timer, ckpt_path, linear_decay, lsgan_d, lsgan_g, make_loader, save_grid
from src.utils import ROOT, load_config, seed_everything

logger = logging.getLogger(__name__)


class VGGFeatures(nn.Module):
    """Frozen VGG19 relu1_1..relu5_1 activations for [-1,1] images."""
    LAYERS = (2, 7, 12, 21, 30)

    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features.eval()
        self.vgg = vgg[: self.LAYERS[-1] + 1]
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = ((x + 1) / 2 - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.LAYERS:
                feats.append(x)
        return feats


def latent_mask(mask):
    """Pixel mask [B,1,256,256] -> latent-size mask [B,1,64,64]; a latent cell is defective if any pixel is."""
    return F.max_pool2d(mask, 4)


def feature_matching(d_fake, d_ref, v_fake, v_ref):
    """Eq. 6: mean-l1 per layer over discriminator features and VGG features."""
    fm_d = sum(F.l1_loss(a, b.detach()) for a, b in zip(d_fake, d_ref)) / len(d_fake)
    fm_v = sum(F.l1_loss(a, b.detach()) for a, b in zip(v_fake, v_ref)) / len(v_fake)
    return fm_d + fm_v


def load_frozen_vaes(cfg, dev, vae1_name="vae1", vae2_name="vae2"):
    vaes = []
    for n in (vae1_name, vae2_name):
        v = VAE(cfg["latent_channels"]).to(dev)
        v.load_state_dict(torch.load(ckpt_path(f"{n}.pth", cfg), map_location=dev)["vae"])
        v.eval().requires_grad_(False)
        vaes.append(v)
    return vaes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--decay-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--use-global", action="store_true")
    ap.add_argument("--fusion", choices=["mask", "sum"], default="mask")
    ap.add_argument("--vae1", default="vae1")
    ap.add_argument("--vae2", default="vae2")
    ap.add_argument("--name", default="map_local")
    args = ap.parse_args()
    setup_logging(f"train_{args.name}")
    cfg = load_config()
    log_startup(logger, "Mapping network training", **vars(args))
    seed_everything(cfg["seed"])
    dev = "cuda"
    bs = args.batch_size or cfg["train"]["batch_size"]
    lam1, lam2 = cfg["loss"]["lambda1"], cfg["loss"]["lambda2"]
    lr, betas = cfg["train"]["lr"], tuple(cfg["train"]["betas"])

    loader = make_loader(PairedDataset("train", cfg), bs, True, cfg["train"]["num_workers"])
    val = PairedDataset("val", cfg)
    vae1, vae2 = load_frozen_vaes(cfg, dev, args.vae1, args.vae2)
    T = MappingNetwork(cfg["latent_channels"], use_global=args.use_global, fusion=args.fusion).to(dev)
    D = init_weights(PatchDiscriminator(in_ch=3)).to(dev)
    vgg = VGGFeatures().to(dev)
    oT = torch.optim.Adam(T.parameters(), lr, betas=betas)
    oD = torch.optim.Adam(D.parameters(), lr, betas=betas)
    scheds = [linear_decay(o, args.epochs, args.decay_epochs) for o in (oT, oD)]
    logger.info("Mapping params=%.2fM global_branch=%s fusion=%s frozen VAEs: %s / %s",
                sum(p.numel() for p in T.parameters()) / 1e6, args.use_global, args.fusion, args.vae1, args.vae2)

    timer, it = Timer(), 0
    for ep in range(args.epochs):
        T.train()
        D.train()
        for b in loader:
            x, y, m = b["x"].to(dev), b["y"].to(dev), latent_mask(b["mask"].to(dev))
            with torch.no_grad():
                zx, zy = vae1.encode(x)[0], vae2.encode(y)[0]
                y_yy = vae2.decode(zy)
            zhat = T(zx, m)
            x_xy = vae2.decode(zhat)  # grads flow through frozen G_Y into T

            oD.zero_grad()
            ld = lsgan_d(D(y), D(x_xy.detach()))
            ld.backward()
            oD.step()

            oT.zero_grad()
            l_lat = F.l1_loss(zhat, zy)
            logits, d_fake = D(x_xy, return_feats=True)
            with torch.no_grad():
                _, d_ref = D(y_yy, return_feats=True)
            l_gan = lsgan_g(logits)
            l_fm = feature_matching(d_fake, d_ref, vgg(x_xy), vgg(y_yy))
            tot = lam1 * l_lat + l_gan + lam2 * l_fm
            tot.backward()
            oT.step()
            it += 1
            if it % 50 == 0:
                if not math.isfinite(tot.item()):
                    logger.error("Non-finite loss at iteration %d: training has diverged", it)
                logger.info("ep %d it %d total %.3f lat_l1 %.4f gan %.3f fm %.3f D %.3f %.0fs", ep, it, tot.item(),
                            l_lat.item(), l_gan.item(), l_fm.item(), ld.item(), timer.elapsed())
            if args.max_iters and it >= args.max_iters:
                break
        for s in scheds:
            s.step()
        T.eval()
        with torch.no_grad():
            vb = torch.utils.data.default_collate([val[i] for i in range(4)])
            vx, vy, vm = vb["x"].to(dev), vb["y"], latent_mask(vb["mask"].to(dev))
            out = vae2.decode(T(vae1.encode(vx)[0], vm)).cpu()
            save_grid(ROOT / "outputs" / args.name / "samples" / f"ep{ep:03d}.png", [vb["x"], out, vy])
        torch.save({"T": T.state_dict(), "epoch": ep, "use_global": args.use_global, "fusion": args.fusion},
                   ckpt_path(f"{args.name}.pth", cfg))
        logger.info("epoch %d done, checkpoint saved: %s", ep, ckpt_path(f"{args.name}.pth", cfg).name)
        if args.max_iters and it >= args.max_iters:
            break
    logger.info("done %d iters %.0fs", it, timer.elapsed())


if __name__ == "__main__":
    main()
