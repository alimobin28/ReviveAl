"""Run the scratch detector on a directory and write binary masks (0/255 PNG, one per image).

python -m src.detect --in-dir datasets/real_standin/test --out-dir outputs/masks/real --name scratch_unet
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.unet_scratch import ScratchUNet
from src.train.common import ckpt_path
from src.utils import load_config, to_tensor

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


@torch.no_grad()
def detect(img_rgb, net, dev="cuda", thr=0.3):
    h, w = img_rgb.shape[:2]
    ph, pw = (-h) % 16, (-w) % 16
    p = np.pad(img_rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    prob = torch.sigmoid(net(to_tensor(p)[None].to(dev)))[0, 0].cpu().numpy()[:h, :w]
    return (prob > thr).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="scratch_unet")
    args = ap.parse_args()
    cfg = load_config()
    net = ScratchUNet().cuda().eval()
    net.load_state_dict(torch.load(ckpt_path(f"{args.name}.pth", cfg), map_location="cuda")["net"])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(args.in_dir).iterdir()):
        if p.suffix.lower() in IMG_EXT:
            m = detect(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), net)
            cv2.imwrite(str(out / f"{p.stem}.png"), m * 255)
            n += 1
    print(f"detect: {n} masks -> {out}")


if __name__ == "__main__":
    main()
