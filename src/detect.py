import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.unet_scratch import ScratchUNet
from src.train.common import ckpt_path
from src.logging_config import log_startup, setup_logging
from src.utils import load_config, to_tensor

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
logger = logging.getLogger(__name__)


# This function finds damaged pixels in one image.
# It pads the image so both sides are multiples of 16.
# The detector gives each pixel a damage probability, and the padding is then removed.
# Pixels above the threshold, 0.3 by default, are marked as damaged in the mask.
@torch.no_grad()
def detect(img_rgb, net, dev="cuda", thr=0.3):
    h, w = img_rgb.shape[:2]
    ph, pw = (-h) % 16, (-w) % 16
    p = np.pad(img_rgb, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    prob = torch.sigmoid(net(to_tensor(p)[None].to(dev)))[0, 0].cpu().numpy()[:h, :w]
    mask = (prob > thr).astype(np.uint8)
    logger.debug("detect: image %dx%d threshold=%.2f defect_pixels=%.2f%%", w, h, thr, 100.0 * mask.mean())
    return mask


# This is the command line program for scratch detection.
# It loads the chosen detector checkpoint on the GPU.
# It runs detection on every supported image in the input folder.
# It saves each mask as a black and white PNG.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="scratch_unet")
    args = ap.parse_args()
    setup_logging("detect")
    log_startup(logger, "Scratch detection", **vars(args))
    cfg = load_config()
    net = ScratchUNet().cuda().eval()
    try:
        net.load_state_dict(torch.load(ckpt_path(f"{args.name}.pth", cfg), map_location="cuda")["net"])
    except (OSError, KeyError, RuntimeError):
        logger.exception("Could not load detector checkpoint %s", args.name)
        raise
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(args.in_dir).iterdir()):
        if p.suffix.lower() in IMG_EXT:
            m = detect(cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB), net)
            cv2.imwrite(str(out / f"{p.stem}.png"), m * 255)
            n += 1
    logger.info("detect: %d masks -> %s", n, out)


if __name__ == "__main__":
    main()
