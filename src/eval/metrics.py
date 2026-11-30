import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import linalg
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

logger = logging.getLogger(__name__)


# This function measures how close two images are pixel by pixel.
# It uses the `scikit-image` library with a maximum pixel value of 255.
# The score is based on the mean squared error between the images.
# A higher score means the restored image is numerically closer to the clean one.
def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(gt, pred, data_range=255))


# This function measures how similar two images look in structure.
# It compares brightness, contrast and structure in small areas.
# It uses `scikit-image` and covers all three color channels.
# A higher score is better, and 1 means the images are identical.
def ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(structural_similarity(gt, pred, channel_axis=2, data_range=255))


# This helper reads an image from a file path.
# It loads the image with OpenCV, which uses BGR color order.
# It changes the colors into RGB order.
# Unlike `_read_rgb`, it has no custom error message for a bad file.
def read_rgb(path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


# This function gets average PSNR and SSIM for a folder of results.
# It matches each PNG with the reference image of the same name.
# If a reference is missing, it logs a warning, but reading it then causes an error.
# It returns both averages and the number of images compared.
def psnr_ssim_dirs(pred_dir, gt_dir) -> dict:
    ps, ss = [], []
    for p in sorted(Path(pred_dir).glob("*.png")):
        g = Path(gt_dir) / p.name
        if not g.exists():
            logger.warning("No reference image for %s in %s", p.name, gt_dir)
        a, b = read_rgb(p), read_rgb(g)
        ps.append(psnr(a, b))
        ss.append(ssim(a, b))
    if not ps:
        logger.warning("No images compared between %s and %s", pred_dir, gt_dir)
    logger.debug("psnr_ssim_dirs: %d images", len(ps))
    return {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "n": len(ps)}


# This function makes a short summary of latent representations.
# For each image, it calculates the mean of every channel.
# It also calculates the standard deviation of every channel.
# It joins these numbers into one NumPy row for each image.
def latent_features(mu: torch.Tensor) -> np.ndarray:
    return torch.cat([mu.mean((2, 3)), mu.std((2, 3))], 1).detach().cpu().double().numpy()


# This function measures the gap between two groups of features.
# It assumes each group follows a Gaussian distribution.
# It compares their means and covariances using the 2-Wasserstein formula.
# A lower value means the two groups are more alike.
def gaussian_w2(a: np.ndarray, b: np.ndarray) -> float:
    m1, m2 = a.mean(0), b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(c1 @ c2)
    if np.iscomplexobj(covmean):
        logger.debug("gaussian_w2: discarding the imaginary part of the matrix square root")
        covmean = covmean.real
    w2sq = ((m1 - m2) ** 2).sum() + np.trace(c1) + np.trace(c2) - 2 * np.trace(covmean)
    return float(np.sqrt(max(w2sq, 0.0)))


# This function checks how good the predicted damage masks are.
# It counts correct detections, false alarms and missed pixels across all masks.
# It uses these counts to find precision, recall, F1 and IoU.
# It returns all four, and uses zero when a division is not possible.
def seg_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    p, g = pred.astype(bool).ravel(), gt.astype(bool).ravel()
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou}
