"""Build a STAND-IN for real old photos from DIV2K train images, because the repo has no real old photos.

This is NOT real data. Each image gets the synthetic damage plus extra effects that the
training degradation lacks (sepia, color fading, vignette, different grain), so the
stand-in domain differs from the synthetic domain X. It only lets us test the VAE1
latent-alignment pipeline end to end. Real photos dropped into datasets/real/ replace it
(set paths.real in configs/base.yaml to datasets/real).

Output: datasets/real_standin/{train_r,test}/  (700 train, 50 test, distinct source images)
"""
import logging
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.degrade.degrade import degrade
from src.logging_config import log_startup, setup_logging
from src.utils import ROOT, load_config

logger = logging.getLogger("scripts.make_standin_real")

DIV_ZIP = ROOT / "Dataset" / "Dataset2.zip"
PREFIX = "DIV2K_train_HR/DIV2K_train_HR/"
SEPIA = np.array([[0.393, 0.769, 0.189], [0.349, 0.686, 0.168], [0.272, 0.534, 0.131]], np.float32)


def standin_effects(img, rng):
    f = img.astype(np.float32)
    s = rng.uniform(0.5, 1.0)
    f = (1 - s) * f + s * (f @ SEPIA.T)  # sepia
    fade = rng.uniform(0.1, 0.4)
    f = f * (1 - fade) + fade * rng.uniform(150, 220)  # color fading
    h, w = f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    f *= (1 - rng.uniform(0.1, 0.5) * np.clip(d - 0.3, 0, 1))[..., None]  # vignette
    f += rng.normal(0, rng.uniform(3, 10), f.shape[:2])[..., None] * 1.5  # different grain
    return np.clip(f, 0, 255).astype(np.uint8)


def main():
    setup_logging("scripts_make_standin_real")
    log_startup(logger, "Stand-in real photo creation (synthetic, NOT real photos)")
    cfg = load_config()
    out = ROOT / cfg["paths"]["datasets"] / "real_standin"
    with zipfile.ZipFile(DIV_ZIP) as zf:
        names = sorted(n for n in zf.namelist() if n.startswith(PREFIX) and n.endswith(".png"))
        splits = {"train_r": names[:700], "test": names[700:750]}
        for split, lst in splits.items():
            (out / split).mkdir(parents=True, exist_ok=True)
            for i, n in enumerate(lst):
                dst = out / split / (Path(n).stem + ".jpg")
                if dst.exists():
                    continue
                img = cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                h, w = img.shape[:2]
                s = 384 / min(h, w)
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                rng = np.random.default_rng([cfg["seed"], 2, i + (0 if split == "train_r" else 10000)])
                x, _ = degrade(img, rng)
                x = standin_effects(x, rng)
                cv2.imwrite(str(dst), cv2.cvtColor(x, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    logger.info("Stand-in photos: %s", {k: len(list((out / k).glob("*.jpg"))) for k in splits})


if __name__ == "__main__":
    main()
