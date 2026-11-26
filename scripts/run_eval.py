"""Evaluate every method found under outputs/<method>/{synthetic,real} and write outputs/results.csv.

python scripts/run_eval.py                       # all methods
python scripts/run_eval.py --methods pix2pix input
Synthetic metrics use datasets/<test>/y as reference. 'input' = the degraded images themselves.
For another test set (--test div2k_test_full) predictions are read from outputs/<method>/<test>/ and the
table goes to outputs/results_<test>.csv; the main results.csv and the real photos are left alone.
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
    default = args.test == "div2k_test"
    pred = "synthetic" if default else args.test  # each test set needs its own prediction folder
    csv_path = out / ("results.csv" if default else f"results_{args.test}.csv")
    real_in = ROOT / cfg["paths"].get("real", "datasets/real") / "test"
    # the degraded inputs are the 'input' reference row
    inp = out / "input"
    if not (inp / pred).exists():
        shutil.copytree(ds / args.test / "x", inp / pred)
    if default and real_in.exists() and not (inp / "real").exists():
        (inp / "real").mkdir(parents=True, exist_ok=True)
        import cv2
        for p in real_in.glob("*.jpg"):
            cv2.imwrite(str(inp / "real" / f"{p.stem}.png"), cv2.imread(str(p)))
    methods = args.methods or sorted(d.name for d in out.iterdir() if d.is_dir() and d.name not in SKIP
                                     and ((d / pred).exists() or (default and (d / "real").exists())))
    rows = []
    for m in methods:
        row = {"method": m}
        if (out / m / pred).exists():
            row.update(evaluate(out / m / pred, gt))
        if default and (out / m / "real").exists():
            row["brisque_real"] = brisque_dir(out / m / "real")
        rows.append(row)
        logger.info("Evaluated %s", row)
    keys = ["method", "psnr", "ssim", "lpips", "fid", "n", "brisque_real"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    logger.info("wrote %s", csv_path)


if __name__ == "__main__":
    main()
