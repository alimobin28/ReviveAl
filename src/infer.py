"""Restore images with the latent pipeline  r -> E_R,X -> T -> G_Y.

python -m src.infer --in-dir datasets/div2k_test/x --out-dir outputs/ours_local/synthetic --t map_local
python -m src.infer ... --t map_full --masks datasets/div2k_test/mask     # global branch, mask dir
python -m src.infer ... --t map_full --detector scratch_unet              # detected masks (real photos)

Input sizes must be divisible by 4. Images are restored at full size (no cropping).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.models.mapping import MappingNetwork
from src.models.vae import VAE
from src.train.common import ckpt_path
from src.utils import ROOT, load_config, to_image, to_tensor

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def load_pipeline(cfg, t_name, dev="cuda", vae1="vae1", vae2="vae2"):
    e, g = VAE(cfg["latent_channels"]).to(dev), VAE(cfg["latent_channels"]).to(dev)
    e.load_state_dict(torch.load(ckpt_path(f"{vae1}.pth", cfg), map_location=dev)["vae"])
    g.load_state_dict(torch.load(ckpt_path(f"{vae2}.pth", cfg), map_location=dev)["vae"])
    ck = torch.load(ckpt_path(f"{t_name}.pth", cfg), map_location=dev)
    t = MappingNetwork(cfg["latent_channels"], use_global=ck["use_global"], fusion=ck["fusion"]).to(dev)
    t.load_state_dict(ck["T"])
    return e.eval(), t.eval(), g.eval()


@torch.no_grad()
def restore(img_rgb: np.ndarray, e, t, g, mask: np.ndarray = None, dev="cuda") -> np.ndarray:
    """img_rgb HxWx3 uint8 (H, W divisible by 4); mask HxW in {0,1} or None -> restored uint8."""
    x = to_tensor(img_rgb)[None].to(dev)
    m = None
    if mask is not None:
        m = F.max_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None].to(dev), 4)
    return to_image(g.decode(t(e.encode(x)[0], m)))


def pad_to_multiple(img, k=4):
    h, w = img.shape[:2]
    ph, pw = (-h) % k, (-w) % k
    return (np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect") if ph or pw else img), (h, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--t", default="map_local")
    ap.add_argument("--vae1", default="vae1")
    ap.add_argument("--vae2", default="vae2")
    ap.add_argument("--masks", default=None, help="dir with <stem>.png masks (0/255)")
    args = ap.parse_args()
    cfg = load_config()
    e, t, g = load_pipeline(cfg, args.t, vae1=args.vae1, vae2=args.vae2)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(args.in_dir).iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        img, (h, w) = pad_to_multiple(img)
        mask = None
        if args.masks:
            mask = (cv2.imread(str(Path(args.masks) / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE) > 127)
            mask = np.pad(mask, ((0, img.shape[0] - h), (0, img.shape[1] - w)))
        res = restore(img, e, t, g, mask)[:h, :w]
        cv2.imwrite(str(out / f"{p.stem}.png"), cv2.cvtColor(res, cv2.COLOR_RGB2BGR))
    print("restored ->", out)


if __name__ == "__main__":
    main()
