"""Baselines that restore a directory of images: DIP and sequential BM3D + inpainting.

python -m src.baselines.run_baselines --method dip  --in-dir datasets/div2k_test/x --out-dir outputs/dip/synthetic
python -m src.baselines.run_baselines --method seq  --in-dir datasets/div2k_test/x --out-dir outputs/sequential/synthetic --masks datasets/div2k_test/mask

Deviation from the proposal: EdgeConnect has no pretrained weights in this repo and training it is out of budget,
so the sequential baseline is BM3D denoising followed by OpenCV Telea inpainting of the defect mask.
DIP is blind (no mask) with a fixed iteration budget, the same for every image.
"""
import argparse
import logging
from pathlib import Path

import bm3d
import cv2
import numpy as np
import torch
import torch.nn as nn

from src.logging_config import log_startup, setup_logging

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
logger = logging.getLogger(__name__)


# ---------- Deep Image Prior ----------
class DIPNet(nn.Module):
    """Small encoder-decoder with skip connections (reduced version of the 'skip' net of Ulyanov et al.)."""

    def __init__(self, in_ch=32, ch=64, depth=4, skip_ch=4):
        super().__init__()

        def cb(i, o, st):
            return nn.Sequential(nn.Conv2d(i, o, 3, st, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, True),
                                 nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o), nn.LeakyReLU(0.2, True))

        self.down = nn.ModuleList([cb(in_ch if i == 0 else ch, ch, 2) for i in range(depth)])
        self.skip = nn.ModuleList([nn.Sequential(nn.Conv2d(in_ch if i == 0 else ch, skip_ch, 1),
                                                 nn.BatchNorm2d(skip_ch), nn.LeakyReLU(0.2, True)) for i in range(depth)])
        self.up = nn.ModuleList([nn.Sequential(nn.Conv2d(ch + skip_ch, ch, 3, 1, 1), nn.BatchNorm2d(ch),
                                               nn.LeakyReLU(0.2, True)) for _ in range(depth)])
        self.out = nn.Conv2d(ch, 3, 1)

    def forward(self, z):
        inputs = [z]
        for d in self.down:
            inputs.append(d(inputs[-1]))
        x = inputs[-1]
        for i in reversed(range(len(self.down))):
            x = nn.functional.interpolate(x, size=inputs[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.up[i](torch.cat([x, self.skip[i](inputs[i])], 1))
        return torch.sigmoid(self.out(x))


def dip_restore(img_rgb: np.ndarray, iters=400, lr=0.01, dev="cuda", seed=0) -> np.ndarray:
    logger.debug("DIP: image %dx%d iters=%d lr=%s", img_rgb.shape[1], img_rgb.shape[0], iters, lr)
    torch.manual_seed(seed)
    h, w = img_rgb.shape[:2]
    target = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255)[None].to(dev)
    z0 = torch.rand(1, 32, h, w, device=dev) * 0.1
    net = DIPNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr)
    for _ in range(iters):
        opt.zero_grad()
        out = net(z0 + torch.randn_like(z0) * 0.03)  # input noise regularisation
        ((out - target) ** 2).mean().backward()
        opt.step()
    with torch.no_grad():
        out = net(z0)
    return (out[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)


# ---------- Sequential: BM3D then inpainting ----------
def sequential_restore(img_rgb: np.ndarray, mask: np.ndarray = None, sigma=0.08) -> np.ndarray:
    logger.debug("Sequential: BM3D sigma=%s, inpaint=%s", sigma, mask is not None and bool(mask.any()))
    den = bm3d.bm3d(img_rgb.astype(np.float32) / 255.0, sigma_psd=sigma)
    den = (np.clip(den, 0, 1) * 255).round().astype(np.uint8)
    if mask is not None and mask.any():
        m = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
        den = cv2.cvtColor(cv2.inpaint(cv2.cvtColor(den, cv2.COLOR_RGB2BGR), m, 3, cv2.INPAINT_TELEA), cv2.COLOR_BGR2RGB)
    return den


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["dip", "seq"], required=True)
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--masks", default=None)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    setup_logging(f"baseline_{args.method}")
    log_startup(logger, f"Baseline {args.method}", **vars(args))
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = [p for p in sorted(Path(args.in_dir).iterdir()) if p.suffix.lower() in IMG_EXT][: args.limit]
    logger.info("Restoring %d images with %s", len(files), args.method)
    for p in files:
        try:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        except cv2.error:
            logger.exception("Could not read image %s", p)
            raise
        if args.method == "dip":
            res = dip_restore(img, args.iters)
        else:
            mask = None
            if args.masks:
                mask = cv2.imread(str(Path(args.masks) / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE) > 127
            res = sequential_restore(img, mask)
        cv2.imwrite(str(out / f"{p.stem}.png"), cv2.cvtColor(res, cv2.COLOR_RGB2BGR))
    logger.info("%s: %d images -> %s", args.method, len(files), out)


if __name__ == "__main__":
    main()
