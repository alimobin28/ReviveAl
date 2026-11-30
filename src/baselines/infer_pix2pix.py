import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from src.models.pix2pix import UNetGenerator
from src.logging_config import log_startup, setup_logging
from src.train.common import ckpt_path
from src.utils import load_config, to_image, to_tensor

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
logger = logging.getLogger(__name__)


# This function restores one image with the trained Pix2Pix generator.
# It pads the image by mirroring its edges so both sides become multiples of 256.
# It sends each 256 by 256 tile through the model without calculating gradients.
# It joins the output tiles, which are not blended, and crops the result to the original size.
@torch.no_grad()
def restore(img, G, dev="cuda", tile=256):
    h, w = img.shape[:2]
    logger.debug("pix2pix restore: image %dx%d tile=%d", w, h, tile)
    ph, pw = (-h) % tile, (-w) % tile
    p = np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")
    out = np.zeros_like(p)
    for t in range(0, p.shape[0], tile):
        for l in range(0, p.shape[1], tile):
            out[t:t + tile, l:l + tile] = to_image(G(to_tensor(p[t:t + tile, l:l + tile].copy())[None].to(dev)))
    return out[:h, :w]


# This is the command line program for Pix2Pix restoration.
# It reads the input folder, output folder and checkpoint name.
# It loads the generator on the GPU, and logs an error and stops if loading fails.
# It restores every supported image in the folder and saves each result as a PNG.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="pix2pix")
    args = ap.parse_args()
    setup_logging("infer_pix2pix")
    log_startup(logger, "Pix2Pix inference", **vars(args))
    cfg = load_config()
    G = UNetGenerator().cuda().eval()
    try:
        G.load_state_dict(torch.load(ckpt_path(f"{args.name}.pth", cfg), map_location="cuda")["G"])
    except (OSError, KeyError, RuntimeError):
        logger.exception("Could not load Pix2Pix checkpoint %s", args.name)
        raise
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(args.in_dir).iterdir()):
        if p.suffix.lower() in IMG_EXT:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            cv2.imwrite(str(out / f"{p.stem}.png"), cv2.cvtColor(restore(img, G), cv2.COLOR_RGB2BGR))
            n += 1
    logger.info("pix2pix: %d images -> %s", n, out)


if __name__ == "__main__":
    main()
