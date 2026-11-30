import logging
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)


# This function sets the random seeds.
# It takes one seed number.
# It applies it to Python, NumPy and PyTorch on both CPU and GPU.
# This improves repeatability, but does not guarantee identical results.
def seed_everything(seed: int) -> None:
    logger.info("Seeding random, numpy and torch with seed=%s", seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# This function reads the YAML config file.
# If the path is relative, it starts from the project root.
# It parses the file into a Python dictionary.
# If reading or parsing fails, it logs the error and raises it again.
def load_config(path="configs/base.yaml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    try:
        with open(p, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        logger.exception("Could not read config file %s", p)
        raise
    logger.debug("Loaded config %s (%d top-level keys)", p, len(cfg or {}))
    return cfg


# This function converts an image into a PyTorch tensor.
# It changes the layout from height, width and channels to channels first.
# It converts the values to floating point numbers.
# It changes the range from 0 to 255 into -1 to 1.
def to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_uint8).permute(2, 0, 1).float() / 127.5 - 1.0


# This function converts a model tensor back into a normal image.
# If a batch is given, it uses only the first image.
# It limits values to the range -1 to 1 and changes them to 0 to 255.
# It returns a NumPy image with height, width and color channels.
def to_image(t: torch.Tensor) -> np.ndarray:
    if t.dim() == 4:
        t = t[0]
    return ((t.detach().clamp(-1, 1).cpu() + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
