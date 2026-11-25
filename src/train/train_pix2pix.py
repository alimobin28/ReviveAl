"""Train the Pix2Pix baseline on on-the-fly synthetic pairs.

python -m src.train.train_pix2pix --epochs 20 --decay-epochs 10
"""
import argparse

import torch
import torch.nn.functional as F

from src.data.datasets import PairedDataset
from src.models.pix2pix import PatchDiscriminator, UNetGenerator, init_weights
from src.train.common import Timer, ckpt_path, linear_decay, lsgan_d, lsgan_g, make_loader, save_grid
from src.utils import ROOT, load_config, seed_everything

L1_WEIGHT = 100.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--decay-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-iters", type=int, default=None, help="stop after this many iterations (smoke tests)")
    ap.add_argument("--name", default="pix2pix")
    args = ap.parse_args()
    cfg = load_config()
    seed_everything(cfg["seed"])
    dev = "cuda"
    bs = args.batch_size or cfg["train"]["batch_size"]
    loader = make_loader(PairedDataset("train", cfg), bs, True, cfg["train"]["num_workers"])
    val = PairedDataset("val", cfg)
    G = init_weights(UNetGenerator()).to(dev)
    D = init_weights(PatchDiscriminator()).to(dev)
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
                print(f"ep {ep} it {it} D {ld.item():.3f} G_adv {adv.item():.3f} L1 {l1.item():.4f} "
                      f"{timer.elapsed():.0f}s", flush=True)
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
        if args.max_iters and it >= args.max_iters:
            break
    print("done", it, "iters", f"{timer.elapsed():.0f}s")


if __name__ == "__main__":
    main()
