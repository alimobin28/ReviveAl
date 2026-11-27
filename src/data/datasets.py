"""Datasets following CONTRACT.md. Images are 3xHxW float in [-1,1], masks 1xHxW in {0,1}."""
import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.degrade.degrade import degrade
from src.utils import ROOT, load_config, to_tensor

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
logger = logging.getLogger(__name__)


def _read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        logger.error("Could not read image %s", path)
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _crop(img: np.ndarray, size: int, rng: np.random.Generator, random: bool) -> np.ndarray:
    h, w = img.shape[:2]
    if min(h, w) < size:  # upscale so a crop fits
        s = size / min(h, w)
        img = cv2.resize(img, (int(np.ceil(w * s)), int(np.ceil(h * s))), interpolation=cv2.INTER_CUBIC)
        h, w = img.shape[:2]
    if random:
        t, l = int(rng.integers(0, h - size + 1)), int(rng.integers(0, w - size + 1))
    else:
        t, l = (h - size) // 2, (w - size) // 2
    return img[t:t + size, l:l + size]


def _mask_tensor(m: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(m.astype(np.float32))[None]


class PairedDataset(Dataset):
    """Clean VOC images corrupted on the fly. train: random crop/flip, fresh randomness
    each call. val: center crop and a corruption seeded by (seed, index), so it is fixed."""

    def __init__(self, split: str, cfg: dict = None, modes=None, size: int = None):
        cfg = cfg or load_config()
        ds = ROOT / cfg["paths"]["datasets"]
        try:
            names = json.loads((ds / "splits" / "voc_split.json").read_text())[split]
        except (OSError, KeyError, ValueError):
            logger.exception("Cannot load split %r from %s (run scripts/prepare_data.py)", split, ds / "splits")
            raise
        self.files = [ds / "voc" / n for n in names]
        self.train = split == "train"
        self.size = size or cfg["image_size"]
        self.seed = cfg["seed"]
        self.modes = modes
        logger.info("PairedDataset split=%s images=%d crop=%d modes=%s", split, len(self.files), self.size, modes or "random mix")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        rng = np.random.default_rng() if self.train else np.random.default_rng([self.seed, i])
        y = _crop(_read_rgb(self.files[i]), self.size, rng, random=self.train)
        if self.train and rng.random() < 0.5:
            y = y[:, ::-1].copy()
        x, m = degrade(y, rng, self.modes)
        return {"x": to_tensor(x), "y": to_tensor(y), "mask": _mask_tensor(m)}


class RealDataset(Dataset):
    """Unlabeled real old photos (domain R). Needs real photos in datasets/real/<subdir>."""

    def __init__(self, subdir: str = "train_r", cfg: dict = None, train: bool = True, size: int = None):
        cfg = cfg or load_config()
        d = ROOT / cfg["paths"].get("real", "datasets/real") / subdir
        self.files = sorted(p for p in d.glob("*") if p.suffix.lower() in IMG_EXT) if d.exists() else []
        if not self.files:
            logger.error("No real photos found in %s", d)
            raise FileNotFoundError(f"no real photos in {d}: add them (see datasets/real/README.md)")
        self.train = train
        self.size = size or cfg["image_size"]
        logger.info("RealDataset subdir=%s images=%d crop=%d train=%s", subdir, len(self.files), self.size, train)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        rng = np.random.default_rng()
        r = _crop(_read_rgb(self.files[i]), self.size, rng, random=self.train)
        if self.train and rng.random() < 0.5:
            r = r[:, ::-1].copy()
        return {"r": to_tensor(r)}


class FixedTestSet(Dataset):
    """Stored synthetic test set: <root>/{x,y,mask}/<id>.png, identical for every method."""

    def __init__(self, name: str = "div2k_test", cfg: dict = None):
        cfg = cfg or load_config()
        self.root = ROOT / cfg["paths"]["datasets"] / name
        self.ids = sorted(p.stem for p in (self.root / "x").glob("*.png"))
        if not self.ids:
            logger.error("Test set %s is empty or missing", self.root)
            raise FileNotFoundError(f"empty test set {self.root}: run scripts/make_test_set.py")
        logger.info("FixedTestSet %s images=%d", name, len(self.ids))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        n = self.ids[i]
        m = cv2.imread(str(self.root / "mask" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 127
        return {"x": to_tensor(_read_rgb(self.root / "x" / f"{n}.png")),
                "y": to_tensor(_read_rgb(self.root / "y" / f"{n}.png")),
                "mask": _mask_tensor(m), "id": n}
