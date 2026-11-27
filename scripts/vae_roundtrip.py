"""VAE round-trip quality on the stored test set (REPORT 4.3), so different VAE checkpoints are measured the same way.

python scripts/vae_roundtrip.py --vae1 vae1 --vae2 vae2
Rows: VAE2 on clean images (upper bound of every latent variant), VAE1 on degraded images, VAE1 encoder into
VAE2 decoder without the mapping T. Latent means are used, no sampling. Writes outputs/vae_roundtrip_<vae1>_<vae2>.csv.
"""
import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.datasets import FixedTestSet
from src.eval.metrics import psnr, ssim
from src.logging_config import log_startup, setup_logging
from src.models.vae import VAE
from src.train.common import ckpt_path
from src.utils import ROOT, load_config, to_image

logger = logging.getLogger("scripts.vae_roundtrip")


def load_vae(name, cfg, dev):
    v = VAE(cfg["latent_channels"]).to(dev).eval()
    v.load_state_dict(torch.load(ckpt_path(f"{name}.pth", cfg), map_location=dev)["vae"])
    return v


@torch.no_grad()
def roundtrip(v1, v2, ts, dev):
    rows = {"vae2_clean": [], "vae1_degraded": [], "vae1_into_vae2_no_T": []}
    for i in range(len(ts)):
        b = ts[i]
        x, y = b["x"][None].to(dev), b["y"][None].to(dev)
        X, Y = to_image(x), to_image(y)
        for key, out, ref in (("vae2_clean", v2.decode(v2.encode(y)[0]), Y),
                              ("vae1_degraded", v1.decode(v1.encode(x)[0]), X),
                              ("vae1_into_vae2_no_T", v2.decode(v1.encode(x)[0]), Y)):
            img = to_image(out)
            rows[key].append((psnr(img, ref), ssim(img, ref)))
    return {k: np.mean(v, 0) for k, v in rows.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae1", default="vae1")
    ap.add_argument("--vae2", default="vae2")
    ap.add_argument("--test", default="div2k_test")
    args = ap.parse_args()
    setup_logging("scripts_vae_roundtrip")
    log_startup(logger, "VAE round trip", **vars(args))
    cfg = load_config()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = roundtrip(load_vae(args.vae1, cfg, dev), load_vae(args.vae2, cfg, dev), FixedTestSet(args.test, cfg), dev)
    out = ROOT / cfg["paths"]["outputs"] / f"vae_roundtrip_{args.vae1}_{args.vae2}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["measurement", "psnr", "ssim"])
        for k, (p, s) in res.items():
            w.writerow([k, f"{p:.3f}", f"{s:.4f}"])
            logger.info("%s: PSNR %.2f SSIM %.3f", k, p, s)
    logger.info("wrote %s", out)


if __name__ == "__main__":
    main()
