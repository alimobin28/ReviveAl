"""Training helpers shared by all training scripts."""
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils import ROOT, to_image

logger = logging.getLogger(__name__)


def lsgan_d(real_logits, fake_logits):
    return 0.5 * (((real_logits - 1) ** 2).mean() + (fake_logits ** 2).mean())


def lsgan_g(fake_logits):
    return 0.5 * ((fake_logits - 1) ** 2).mean()


def linear_decay(optimizer, total_epochs, decay_epochs):
    """lr constant for the first `total_epochs - decay_epochs` epochs, then linear to zero."""
    flat = max(total_epochs - decay_epochs, 0)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: 1.0 if e < flat else max(0.0, 1.0 - (e - flat) / max(decay_epochs, 1)))


def make_loader(ds, batch_size, shuffle=True, num_workers=0):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      drop_last=shuffle, persistent_workers=num_workers > 0)


def ckpt_path(name: str, cfg: dict) -> Path:
    p = ROOT / cfg["paths"]["checkpoints"]
    p.mkdir(parents=True, exist_ok=True)
    logger.debug("Checkpoint path for %s: %s", name, p / name)
    return p / name


def save_grid(path, tensors, n=4):
    """Save the first n samples of each tensor [B,3,H,W] as columns of one image."""
    rows = [np.hstack([to_image(t[i]) for t in tensors]) for i in range(min(n, tensors[0].shape[0]))]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)):
        logger.warning("Could not write sample grid %s", path)
    else:
        logger.debug("Saved sample grid %s", path)


class Timer:
    def __init__(self):
        self.t = time.time()

    def elapsed(self):
        return time.time() - self.t
