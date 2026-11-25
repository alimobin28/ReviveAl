"""Extract the planned subsets from the raw zips in Dataset/ (zips are never modified).

- 5,000 PASCAL VOC 2012 train_val images (seeded), split 4,500 / 500
- 100 DIV2K validation images (all of DIV2K_valid_HR)
"""
import json
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import ROOT, load_config

VOC_ZIP = ROOT / "Dataset" / "archive (1).zip"
DIV_ZIP = ROOT / "Dataset" / "Dataset2.zip"
VOC_PREFIX = "VOC2012_train_val/VOC2012_train_val/JPEGImages/"
DIV_PREFIX = "DIV2K_valid_HR/DIV2K_valid_HR/"


def extract(zf, names, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        out = dst / Path(n).name
        if not out.exists():
            out.write_bytes(zf.read(n))


def main():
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
    print(f"voc train={len(split['train'])} val={len(split['val'])} div2k_valid={len(names)}")


if __name__ == "__main__":
    main()
