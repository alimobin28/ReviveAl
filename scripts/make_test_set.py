"""Corrupt the 100 DIV2K validation images ONCE with fixed seeds and store x, y, mask.

Each image: resize short side to 256, center crop 256x256 (matches training size).
Two sets: div2k_test (random defect mix) and div2k_test_full (all four defects).
Re-running reproduces identical files.
"""
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.degrade.degrade import ALL_MODES, degrade
from src.logging_config import log_startup, setup_logging
from src.utils import ROOT, load_config

logger = logging.getLogger("scripts.make_test_set")


def main():
    setup_logging("scripts_make_test_set")
    log_startup(logger, "Test set creation")
    cfg = load_config()
    ds, size, seed = ROOT / cfg["paths"]["datasets"], cfg["image_size"], cfg["seed"]
    files = sorted((ds / "div2k_valid").glob("*.png"))[: cfg["data"]["div2k_test_count"]]
    for name, modes in (("div2k_test", None), ("div2k_test_full", ALL_MODES)):
        for sub in ("x", "y", "mask"):
            (ds / name / sub).mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(files):
            y = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
            h, w = y.shape[:2]
            s = size / min(h, w)
            y = cv2.resize(y, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_AREA)
            t, l = (y.shape[0] - size) // 2, (y.shape[1] - size) // 2
            y = y[t:t + size, l:l + size]
            x, m = degrade(y, np.random.default_rng([seed, 1, i]), modes)
            cv2.imwrite(str(ds / name / "y" / f"{f.stem}.png"), cv2.cvtColor(y, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(ds / name / "x" / f"{f.stem}.png"), cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(ds / name / "mask" / f"{f.stem}.png"), m * 255)
        logger.info("Wrote %s: %d images (x, y, mask)", name, len(files))


if __name__ == "__main__":
    main()
