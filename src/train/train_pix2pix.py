import argparse
import logging
import math

import torch
import torch.nn.functional as F

from src.data.datasets import PairedDataset
from src.models.pix2pix import PatchDiscriminator, UNetGenerator, init_weights
from src.logging_config import log_startup, setup_logging
from src.train.common import Timer, ckpt_path, linear_decay, lsgan_d, lsgan_g, make_loader, save_grid
from src.utils import ROOT, load_config, seed_everything

L1_WEIGHT = 100.0
logger = logging.getLogger(__name__)


# This function trains the Pix2Pix model.
# It loads paired data and creates a new generator and discriminator.
# In each step, it first trains the discriminator and then the generator with GAN and weighted L1 losses.
# It saves samples and the generator checkpoint after each epoch.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--decay-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None, help="stop after this many iterations (smoke tests)")
    ap.add_argument("--name", default="pix2pix")
    args = ap.parse_args()
    setup_logging(f"train_{args.name}")
    cfg = load_config()
    log_startup(logger, "Pix2Pix training", **vars(args))
    seed_everything(cfg["seed"])
    dev = "cuda"
    bs = args.batch_size or cfg["train"]["batch_size"]
    loader = make_loader(PairedDataset("train", cfg), bs, True, cfg["train"]["num_workers"])
    val = PairedDataset("val", cfg)
    G = init_weights(UNetGenerator()).to(dev)
    D = init_weights(PatchDiscriminator()).to(dev)
    logger.info("Generator params=%.1fM, discriminator params=%.1fM, batch_size=%d",
                sum(p.numel() for p in G.parameters()) / 1e6, sum(p.numel() for p in D.parameters()) / 1e6, bs)
    lr, betas = cfg["train"]["lr"], tuple(cfg["train"]["betas"])
    oG = torch.optim.Adam(G.parameters(), lr, betas=betas)
    oD = torch.optim.Adam(D.parameters(), lr, betas=betas)
    sG, sD = linear_decay(oG, args.epochs, args.decay_epochs), linear_decay(oD, args.epochs, args.decay_epochs)
    timer, it = Timer(), 0
    for ep in range(args.epochs):
        G.train()
        D.train()
        for b in loader:
            x, y = b["x"].to(dev), b["y"].to(dev)
            fake = G(x)
            oD.zero_grad()
            ld = lsgan_d(D(torch.cat([x, y], 1)), D(torch.cat([x, fake.detach()], 1)))
            ld.backward()
            oD.step()
            oG.zero_grad()
            adv = lsgan_g(D(torch.cat([x, fake], 1)))
            l1 = F.l1_loss(fake, y)
            (adv + L1_WEIGHT * l1).backward()
            oG.step()
            it += 1
            if it % 50 == 0:
                if not math.isfinite(l1.item()):
                    logger.error("Non-finite L1 loss at iteration %d: training has diverged", it)
                logger.info("ep %d it %d D %.3f G_adv %.3f L1 %.4f %.0fs", ep, it, ld.item(), adv.item(), l1.item(),
                            timer.elapsed())
            if args.max_iters and it >= args.max_iters:
                break
        sG.step()
        sD.step()
        G.eval()
        with torch.no_grad():
            vb = torch.utils.data.default_collate([val[i] for i in range(4)])
            save_grid(ROOT / "outputs" / args.name / "samples" / f"ep{ep:03d}.png",
                      [vb["x"], G(vb["x"].to(dev)).cpu(), vb["y"]])
        torch.save({"G": G.state_dict(), "epoch": ep}, ckpt_path(f"{args.name}.pth", cfg))
        logger.info("Epoch %d finished, checkpoint saved: %s", ep, ckpt_path(f"{args.name}.pth", cfg).name)
        if args.max_iters and it >= args.max_iters:
            break
    logger.info("done %d iters %.0fs", it, timer.elapsed())


if __name__ == "__main__":
    main()
