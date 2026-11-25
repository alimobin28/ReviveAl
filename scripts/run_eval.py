"""Evaluate every method found under outputs/<method>/{synthetic,real} and write outputs/results.csv.

python scripts/run_eval.py                       # all methods
python scripts/run_eval.py --methods pix2pix input
Synthetic metrics use datasets/div2k_test/y as reference. 'input' = the degraded images themselves.
"""
import argparse
import csv
import logging
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.eval.evaluate import brisque_dir, evaluate
from src.logging_config import log_startup, setup_logging
from src.utils import ROOT, load_config

logger = logging.getLogger("scripts.run_eval")

SKIP = {"debug"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--test", default="div2k_test")
    args = ap.parse_args()
    setup_logging("scripts_run_eval")
    log_startup(logger, "Evaluation", methods=args.methods, test=args.test)
    cfg = load_config()
    out, ds = ROOT / cfg["paths"]["outputs"], ROOT / cfg["paths"]["datasets"]
    gt = ds / args.test / "y"
    real_in = ROOT / cfg["paths"].get("real", "datasets/real") / "test"
    # the degraded inputs are the 'input' reference row
    inp = out / "input"
    if not (inp / "synthetic").exists():
        shutil.copytree(ds / args.test / "x", inp / "synthetic")
    if real_in.exists() and not (inp / "real").exists():
        (inp / "real").mkdir(parents=True, exist_ok=True)
        import cv2
        for p in real_in.glob("*.jpg"):
            cv2.imwrite(str(inp / "real" / f"{p.stem}.png"), cv2.imread(str(p)))
    methods = args.methods or sorted(d.name for d in out.iterdir() if d.is_dir() and d.name not in SKIP
                                     and ((d / "synthetic").exists() or (d / "real").exists()))
    rows = []
    for m in methods:
        row = {"method": m}
        if (out / m / "synthetic").exists():
            row.update(evaluate(out / m / "synthetic", gt))
        if (out / m / "real").exists():
            row["brisque_real"] = brisque_dir(out / m / "real")
        rows.append(row)
        logger.info("Evaluated %s", row)
    keys = ["method", "psnr", "ssim", "lpips", "fid", "n", "brisque_real"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    logger.info("wrote %s", out / "results.csv")


if __name__ == "__main__":
    main()
