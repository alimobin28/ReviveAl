"""Extract the planned subsets from the raw zips in Dataset/ (zips are never modified).

- 5,000 PASCAL VOC 2012 train_val images (seeded), split 4,500 / 500
- 100 DIV2K validation images (all of DIV2K_valid_HR)
"""
import json
import logging
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.logging_config import log_startup, setup_logging
from src.utils import ROOT, load_config

logger = logging.getLogger("scripts.prepare_data")

VOC_ZIP = ROOT / "Dataset" / "archive (1).zip"
DIV_ZIP = ROOT / "Dataset" / "Dataset2.zip"
VOC_PREFIX = "VOC2012_train_val/VOC2012_train_val/JPEGImages/"
DIV_PREFIX = "DIV2K_valid_HR/DIV2K_valid_HR/"


def extract(zf, names, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    new = 0
    for n in names:
        out = dst / Path(n).name
        if not out.exists():
            out.write_bytes(zf.read(n))
            new += 1
    logger.info("Extracted %d new files (%d already present) into %s", new, len(names) - new, dst)


def main():
    setup_logging("scripts_prepare_data")
    log_startup(logger, "Data preparation")
    cfg = load_config()
    ds = ROOT / cfg["paths"]["datasets"]
    with zipfile.ZipFile(VOC_ZIP) as zf:
        names = sorted(n for n in zf.namelist() if n.startswith(VOC_PREFIX) and n.endswith(".jpg"))
        rng = random.Random(cfg["seed"])
        pick = sorted(rng.sample(names, cfg["data"]["voc_count"]))
        extract(zf, pick, ds / "voc")
    files = [Path(n).name for n in pick]
    rng.shuffle(files)
    nval = cfg["data"]["voc_val"]
    split = {"val": sorted(files[:nval]), "train": sorted(files[nval:])}
    (ds / "splits").mkdir(parents=True, exist_ok=True)
    (ds / "splits" / "voc_split.json").write_text(json.dumps(split, indent=1))
    with zipfile.ZipFile(DIV_ZIP) as zf:
        names = sorted(n for n in zf.namelist() if n.startswith(DIV_PREFIX) and n.endswith(".png"))
        extract(zf, names, ds / "div2k_valid")
    logger.info("voc train=%d val=%d div2k_valid=%d", len(split["train"]), len(split["val"]), len(names))


if __name__ == "__main__":
    main()
