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


# This helper reads one image from disk.
# It uses OpenCV to load it as a color image.
# If the file cannot be read, it logs an error and raises `FileNotFoundError`.
# Otherwise, it changes the colors from BGR to RGB and returns the image.
def _read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        logger.error("Could not read image %s", path)
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# This helper cuts a square piece out of an image.
# If the image is too small, it first enlarges it with bicubic resizing.
# For a random crop, it picks the position using the given random generator.
# Otherwise, it takes the crop from the center of the image.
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


# This helper converts a mask into the shape the models use.
# It takes a two dimensional NumPy mask.
# It changes the values into floating point numbers in a PyTorch tensor.
# It adds one channel dimension at the front and returns it.
def _mask_tensor(m: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(m.astype(np.float32))[None]


class PairedDataset(Dataset):
    # This method prepares the dataset of clean VOC images.
    # It reads the file names for the requested split from a JSON file.
    # If that fails, it logs a hint to run the data preparation script and raises the error.
    # It also stores the crop size, seed, damage types and training flag.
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

    # This method tells how many images the dataset contains.
    # It counts the stored list of image files.
    # The data loader uses this number to know the dataset size.
    # It does not open or read any image.
    def __len__(self):
        return len(self.files)

    # This method creates one pair of clean and damaged images.
    # In training, it uses a random crop, random damage and sometimes a horizontal flip.
    # In validation, it uses a center crop and seeded damage, so the result stays the same.
    # It returns the damaged image, clean image and damage mask as tensors.
    def __getitem__(self, i):
        rng = np.random.default_rng() if self.train else np.random.default_rng([self.seed, i])
        y = _crop(_read_rgb(self.files[i]), self.size, rng, random=self.train)
        if self.train and rng.random() < 0.5:
            y = y[:, ::-1].copy()
        x, m = degrade(y, rng, self.modes)
        return {"x": to_tensor(x), "y": to_tensor(y), "mask": _mask_tensor(m)}


class RealDataset(Dataset):
    # This method prepares the dataset of real photos without clean answers.
    # It looks for supported image files in the chosen folder under the real photo path.
    # If it finds no images, it logs an error and raises `FileNotFoundError`.
    # It also stores the training flag and crop size.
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

    # This method tells how many real photos are available.
    # It counts the stored list of file paths.
    # PyTorch uses this value when it creates batches.
    # It does not load any photo.
    def __len__(self):
        return len(self.files)

    # This method loads and returns one real photo.
    # It takes a random crop in training and a center crop otherwise.
    # In training, it also flips the photo with a one in two chance.
    # It returns only the photo tensor, because no clean version exists.
    def __getitem__(self, i):
        rng = np.random.default_rng()
        r = _crop(_read_rgb(self.files[i]), self.size, rng, random=self.train)
        if self.train and rng.random() < 0.5:
            r = r[:, ::-1].copy()
        return {"r": to_tensor(r)}


class FixedTestSet(Dataset):
    # This method prepares a saved test set.
    # It builds the folder path from the test set name.
    # It collects and sorts the IDs of the damaged PNG images.
    # If there are none, it raises an error that suggests running the test set script.
    def __init__(self, name: str = "div2k_test", cfg: dict = None):
        cfg = cfg or load_config()
        self.root = ROOT / cfg["paths"]["datasets"] / name
        self.ids = sorted(p.stem for p in (self.root / "x").glob("*.png"))
        if not self.ids:
            logger.error("Test set %s is empty or missing", self.root)
            raise FileNotFoundError(f"empty test set {self.root}: run scripts/make_test_set.py")
        logger.info("FixedTestSet %s images=%d", name, len(self.ids))

    # This method gives the number of test images.
    # It counts the stored image IDs.
    # Other code can use it to loop over the whole test set.
    # The number stays fixed after the object is created.
    def __len__(self):
        return len(self.ids)

    # This method loads one saved test example.
    # It reads the damaged image, clean image and mask with the same ID.
    # It converts the mask into zeros and ones.
    # It returns all three as tensors together with the image ID.
    def __getitem__(self, i):
        n = self.ids[i]
        m = cv2.imread(str(self.root / "mask" / f"{n}.png"), cv2.IMREAD_GRAYSCALE) > 127
        return {"x": to_tensor(_read_rgb(self.root / "x" / f"{n}.png")),
                "y": to_tensor(_read_rgb(self.root / "y" / f"{n}.png")),
                "mask": _mask_tensor(m), "id": n}
