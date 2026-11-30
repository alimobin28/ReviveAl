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
    LAYERS = (2, 7, 12, 21, 30)

    # This method prepares a frozen VGG19 feature extractor.
    # It loads the ImageNet pretrained weights from torchvision.
    # It keeps only the layers up to the last needed one and turns off gradients for the weights.
    # It stores the ImageNet mean and standard deviation for input scaling.
    def __init__(self):
        super().__init__()
        vgg = torchvision.models.vgg19(weights=torchvision.models.VGG19_Weights.IMAGENET1K_V1).features.eval()
        self.vgg = vgg[: self.LAYERS[-1] + 1]
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    # This method gets image features from VGG19.
    # It converts the input from the -1 to 1 range and applies ImageNet normalization.
    # It sends the image through the layers one by one.
    # It collects and returns the outputs at five chosen layer positions.
    def forward(self, x):
        x = ((x + 1) / 2 - self.mean) / self.std
        feats = []
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            if i in self.LAYERS:
                feats.append(x)
        return feats


# This function shrinks a pixel mask to the latent size.
# It uses max pooling with a size of four.
# A latent cell is damaged if any pixel in its area is damaged.
# It returns the smaller mask for the mapping network.
def latent_mask(mask):
    return F.max_pool2d(mask, 4)


# This function compares features of generated and reference images.
# It finds the average L1 difference across discriminator layers.
# It does the same for VGG layers.
# It adds the two results and sends no gradients through the reference features.
def feature_matching(d_fake, d_ref, v_fake, v_ref):
    fm_d = sum(F.l1_loss(a, b.detach()) for a, b in zip(d_fake, d_ref)) / len(d_fake)
    fm_v = sum(F.l1_loss(a, b.detach()) for a, b in zip(v_fake, v_ref)) / len(v_fake)
    return fm_d + fm_v


# This function loads the two trained autoencoders.
# It reads their weights from the named checkpoints.
# It puts them in evaluation mode.
# It turns off their gradients and returns both models.
def load_frozen_vaes(cfg, dev, vae1_name="vae1", vae2_name="vae2"):
    vaes = []
    for n in (vae1_name, vae2_name):
        v = VAE(cfg["latent_channels"]).to(dev)
        v.load_state_dict(torch.load(ckpt_path(f"{n}.pth", cfg), map_location=dev)["vae"])
        v.eval().requires_grad_(False)
        vaes.append(v)
    return vaes


# This function trains the mapping network.
# It loads data, frozen autoencoders, a new discriminator and VGG19.
# In each step, it updates the discriminator and then the mapping network using latent, GAN and feature matching losses.
# It saves sample images and a checkpoint after each epoch.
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
