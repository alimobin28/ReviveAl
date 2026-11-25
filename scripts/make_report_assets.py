"""Build comparison figures and markdown tables for the report from outputs/.

python scripts/make_report_assets.py
Writes outputs/report/{synthetic_comparison.png, real_standin_comparison.png, results_table.md}.
Needs outputs/results.csv (scripts/run_eval.py) and the per-method output folders.
"""
import csv
import logging
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.logging_config import log_startup, setup_logging
from src.utils import ROOT, load_config

logger = logging.getLogger("scripts.make_report_assets")

COLS = [("input", "Input"), ("pix2pix", "A Pix2Pix"), ("sequential", "BM3D+Telea"), ("dip", "DIP"),
        ("ours_local", "B local"), ("ours_full", "C full"), ("ours_nofuse", "D no-fusion")]


def _read(p):
    img = cv2.imread(str(p))
    return None if img is None else cv2.resize(img, (256, 256))


def figure(out, split, ids, ref_dir, dst, with_gt):
    cols = COLS + ([("gt", "Clean")] if with_gt else [])
    rows = []
    header = np.full((24, 256 * len(cols), 3), 255, np.uint8)
    for i, (_, name) in enumerate(cols):
        cv2.putText(header, name, (i * 256 + 6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for pid in ids:
        tiles = []
        for key, _ in cols:
            img = _read(ref_dir / f"{pid}.png") if key == "gt" else _read(out / key / split / f"{pid}.png")
            tiles.append(img if img is not None else np.zeros((256, 256, 3), np.uint8))
        rows.append(np.hstack(tiles))
    cv2.imwrite(str(dst), np.vstack([header] + rows))


def table(out, dst):
    with open(out / "results.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    names = {"input": "Input (degraded)", "pix2pix": "A: Pix2Pix", "sequential": "Sequential BM3D + Telea",
             "dip": "DIP", "ours_local": "B: latent, local branch only",
             "ours_full": "C: local + global, detector masks", "ours_full_gt": "C: local + global, ground-truth masks",
             "ours_nofuse": "D: no mask fusion, detector masks", "ours_nofuse_gt": "D: no mask fusion, ground-truth masks"}
    f3 = lambda v: "-" if v in ("", None) else f"{float(v):.3f}"
    f2 = lambda v: "-" if v in ("", None) else f"{float(v):.2f}"
    lines = ["| Method | PSNR | SSIM | LPIPS | FID | BRISQUE (stand-in real) |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {names.get(r['method'], r['method'])} | {f2(r['psnr'])} | {f3(r['ssim'])} | "
                     f"{f3(r['lpips'])} | {f2(r['fid'])} | {f2(r['brisque_real'])} |")
    log = (out / "vae1_train.log").read_text() if (out / "vae1_train.log").exists() else ""
    w = re.findall(r"epoch (\d+) done W\(Z_R,Z_X\)=([\d.]+)", log)
    if w:
        lines += ["", f"Latent gap W(Z_R, Z_X) during VAE1 training: epoch {w[0][0]} = {w[0][1]}, "
                      f"epoch {w[-1][0]} = {w[-1][1]} (measured on stand-in real photos)."]
    dst.write_text("\n".join(lines) + "\n")
    return "\n".join(lines)


def main():
    setup_logging("scripts_make_report_assets")
    log_startup(logger, "Report assets")
    cfg = load_config()
    out, ds = ROOT / cfg["paths"]["outputs"], ROOT / cfg["paths"]["datasets"]
    rep = out / "report"
    rep.mkdir(parents=True, exist_ok=True)
    syn_ids = ["0801", "0810", "0850", "0870"]
    figure(out, "synthetic", syn_ids, ds / "div2k_test" / "y", rep / "synthetic_comparison.png", True)
    real_ids = sorted(p.stem for p in (out / "pix2pix" / "real").glob("*.png"))[:4]
    figure(out, "real", real_ids, None, rep / "real_standin_comparison.png", False)
    logger.info("Results table:\n%s", table(out, rep / "results_table.md"))


if __name__ == "__main__":
    main()
