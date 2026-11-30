import argparse
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.logging_config import log_startup, setup_logging
from src.models.mapping import MappingNetwork
from src.models.vae import VAE
from src.train.common import ckpt_path
from src.utils import ROOT, load_config, to_image, to_tensor

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
logger = logging.getLogger(__name__)


# This function loads the three parts of the latent restoration system.
# It loads two autoencoders and one mapping network from checkpoints.
# It reads the saved settings to build the correct kind of mapping network.
# It returns all three in evaluation mode, and logs an error if loading files fails.
def load_pipeline(cfg, t_name, dev="cuda", vae1="vae1", vae2="vae2"):
    logger.info("Loading latent pipeline: encoder=%s decoder=%s mapping=%s device=%s", vae1, vae2, t_name, dev)
    e, g = VAE(cfg["latent_channels"]).to(dev), VAE(cfg["latent_channels"]).to(dev)
    try:
        e.load_state_dict(torch.load(ckpt_path(f"{vae1}.pth", cfg), map_location=dev)["vae"])
        g.load_state_dict(torch.load(ckpt_path(f"{vae2}.pth", cfg), map_location=dev)["vae"])
        ck = torch.load(ckpt_path(f"{t_name}.pth", cfg), map_location=dev)
    except (OSError, KeyError, RuntimeError):
        logger.exception("Could not load checkpoints for pipeline %s/%s/%s", vae1, vae2, t_name)
        raise
    t = MappingNetwork(cfg["latent_channels"], use_global=ck["use_global"], fusion=ck["fusion"]).to(dev)
    t.load_state_dict(ck["T"])
    logger.info("Pipeline ready: global_branch=%s fusion=%s", ck["use_global"], ck["fusion"])
    return e.eval(), t.eval(), g.eval()


# This function restores one image with the latent system.
# It encodes the image and takes the latent mean without random noise.
# It shrinks the optional mask and gives both to the mapping network.
# It decodes the new latent with the second autoencoder and returns the image.
@torch.no_grad()
def restore(img_rgb: np.ndarray, e, t, g, mask: np.ndarray = None, dev="cuda") -> np.ndarray:
    logger.debug("restore: image %dx%d mask=%s", img_rgb.shape[1], img_rgb.shape[0], mask is not None)
    x = to_tensor(img_rgb)[None].to(dev)
    m = None
    if mask is not None:
        m = F.max_pool2d(torch.from_numpy(mask.astype(np.float32))[None, None].to(dev), 4)
    return to_image(g.decode(t(e.encode(x)[0], m)))


# This function makes image sides divisible by a chosen number.
# It adds mirrored pixels only at the bottom and right edges.
# If the size is already correct, it returns the image unchanged.
# It also returns the original size so the result can be cropped later.
def pad_to_multiple(img, k=4):
    h, w = img.shape[:2]
    ph, pw = (-h) % k, (-w) % k
    return (np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect") if ph or pw else img), (h, w)


# This is the command line program for latent restoration.
# It loads the selected checkpoints and creates the output folder.
# It pads each input image and uses its mask if a mask folder is given.
# It restores the image, crops it to the original size and saves it as a PNG.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--t", default="map_local")
    ap.add_argument("--vae1", default="vae1")
    ap.add_argument("--vae2", default="vae2")
    ap.add_argument("--masks", default=None, help="dir with <stem>.png masks (0/255)")
    args = ap.parse_args()
    setup_logging("infer")
    log_startup(logger, "Latent inference", **vars(args))
    cfg = load_config()
    e, t, g = load_pipeline(cfg, args.t, vae1=args.vae1, vae2=args.vae2)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(Path(args.in_dir).iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            logger.debug("Skipping non-image file %s", p.name)
            continue
        try:
            img = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        except cv2.error:
            logger.exception("Could not read image %s", p)
            raise
        img, (h, w) = pad_to_multiple(img)
        mask = None
        if args.masks:
            mask = (cv2.imread(str(Path(args.masks) / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE) > 127)
            mask = np.pad(mask, ((0, img.shape[0] - h), (0, img.shape[1] - w)))
        res = restore(img, e, t, g, mask)[:h, :w]
        cv2.imwrite(str(out / f"{p.stem}.png"), cv2.cvtColor(res, cv2.COLOR_RGB2BGR))
        n += 1
        logger.debug("Restored %s", p.name)
    logger.info("restored %d images -> %s", n, out)


if __name__ == "__main__":
    main()
