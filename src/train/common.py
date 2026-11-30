import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils import ROOT, to_image

logger = logging.getLogger(__name__)


# This function calculates the least squares GAN loss for the discriminator.
# It pushes scores for real inputs toward one.
# It pushes scores for fake inputs toward zero.
# It returns half the sum of the two mean squared errors.
def lsgan_d(real_logits, fake_logits):
    return 0.5 * (((real_logits - 1) ** 2).mean() + (fake_logits ** 2).mean())


# This function calculates the adversarial loss for the generator.
# It takes the discriminator scores for generated outputs.
# It measures how far those scores are from one.
# A lower loss means the generator fools the discriminator better.
def lsgan_g(fake_logits):
    return 0.5 * ((fake_logits - 1) ** 2).mean()


# This function creates a learning rate schedule.
# It keeps the learning rate the same for the first part of training.
# During the decay epochs, it lowers it in a straight line toward zero.
# It returns a PyTorch scheduler.
def linear_decay(optimizer, total_epochs, decay_epochs):
    flat = max(total_epochs - decay_epochs, 0)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda e: 1.0 if e < flat else max(0.0, 1.0 - (e - flat) / max(decay_epochs, 1)))


# This function creates a data loader.
# It sets the batch size, shuffling and number of workers.
# When shuffling, it drops the last incomplete batch.
# If workers are used, it keeps them alive between epochs.
def make_loader(ds, batch_size, shuffle=True, num_workers=0):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      drop_last=shuffle, persistent_workers=num_workers > 0)


# This function builds the path for a checkpoint file.
# It uses the checkpoint folder from the config.
# It creates that folder if it does not exist.
# It returns the folder joined with the given name, without adding an extension.
def ckpt_path(name: str, cfg: dict) -> Path:
    p = ROOT / cfg["paths"]["checkpoints"]
    p.mkdir(parents=True, exist_ok=True)
    logger.debug("Checkpoint path for %s: %s", name, p / name)
    return p / name


# This function saves sample images during training.
# It takes the first few images from each given tensor.
# It places the tensors side by side as columns, with one sample per row.
# It saves one image and logs a warning if writing fails.
def save_grid(path, tensors, n=4):
    rows = [np.hstack([to_image(t[i]) for t in tensors]) for i in range(min(n, tensors[0].shape[0]))]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)):
        logger.warning("Could not write sample grid %s", path)
    else:
        logger.debug("Saved sample grid %s", path)


class Timer:
    # This method starts a simple timer.
    # It reads the current time.
    # It stores it as the start time.
    # It does not return a value.
    def __init__(self):
        self.t = time.time()

    # This method tells how much time has passed.
    # It reads the current time.
    # It subtracts the stored start time.
    # It returns the result in seconds.
    def elapsed(self):
        return time.time() - self.t
