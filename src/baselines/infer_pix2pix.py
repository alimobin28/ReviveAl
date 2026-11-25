"""Restore a directory with the trained Pix2Pix baseline (images padded to a multiple of 256 is NOT needed:
input must be 256x256, larger images are processed in 256x256 tiles).

python -m src.baselines.infer_pix2pix --in-dir datasets/div2k_test/x --out-dir outputs/pix2pix/synthetic
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.pix2pix import UNetGenerator
from src.train.common import ckpt_path
from src.utils import load_config, to_image, to_tensor

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


@torch.no_grad()
def restore(img, G, dev="cuda", tile=256):
    """Tile with reflect padding so any size works (the 8-level U-Net needs multiples of 256)."""
    h, w = img.shape[:2]
    ph, pw = (-h) % tile, (-w) % tile
    p = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    out = np.zeros_like(p)
    for t in range(0, p.shape[0], tile):
        for l in range(0, p.shape[1], tile):
            out[t:t + tile, l:l + tile] = to_image(G(to_tensor(p[t:t + tile, l:l + tile].copy())[None].to(dev)))
    return out[:h, :w]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="pix2pix")
    args = ap.parse_args()
    cfg = load_config()
    G = UNetGenerator().cuda().eval()
    G.load_state_dict(torch.load(ckpt_path(f"{args.name}.pth", cfg), map_location="cuda")["G"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(args.in_dir).iterdir()):
        if p.suffix.lower() in IMG_EXT:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            cv2.imwrite(str(out / f"{p.stem}.png"), cv2.cvtColor(restore(img, G), cv2.COLOR_RGB2BGR))
            n += 1
    print(f"pix2pix: {n} images -> {out}")


if __name__ == "__main__":
    main()
