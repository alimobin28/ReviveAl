"""Shared helpers: seeding, config loading, tensor/image conversion."""
import logging
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    logger.info("Seeding random, numpy and torch with seed=%s", seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def to_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 RGB -> 3xHxW float in [-1, 1]."""
    return torch.from_numpy(img_uint8).permute(2, 0, 1).float() / 127.5 - 1.0


def to_image(t: torch.Tensor) -> np.ndarray:
    """3xHxW (or BxCxHxW first item) float in [-1, 1] -> HxWx3 uint8 RGB."""
    if t.dim() == 4:
        t = t[0]
    return ((t.detach().clamp(-1, 1).cpu() + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
