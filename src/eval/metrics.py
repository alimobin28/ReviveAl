"""Metrics (step 9 extends this). Image arrays are HxWx3 uint8 RGB unless noted."""
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import linalg
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

logger = logging.getLogger(__name__)


def psnr(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(gt, pred, data_range=255))


def ssim(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(structural_similarity(gt, pred, channel_axis=2, data_range=255))


def read_rgb(path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def psnr_ssim_dirs(pred_dir, gt_dir) -> dict:
    """Mean PSNR and SSIM over files with the same stem in both directories."""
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


def latent_features(mu: torch.Tensor) -> np.ndarray:
    """[B,C,h,w] latent means -> [B,2C] per-image channel mean and std (compact descriptor)."""
    return torch.cat([mu.mean((2, 3)), mu.std((2, 3))], 1).detach().cpu().double().numpy()


def gaussian_w2(a: np.ndarray, b: np.ndarray) -> float:
    """2-Wasserstein distance between Gaussians fitted to feature sets a, b of shape [N,D]
    (closed form). Used as the latent-gap measure between Z_R and Z_X."""
    m1, m2 = a.mean(0), b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean = linalg.sqrtm(c1 @ c2)
    if np.iscomplexobj(covmean):
        logger.debug("gaussian_w2: discarding the imaginary part of the matrix square root")
        covmean = covmean.real
    w2sq = ((m1 - m2) ** 2).sum() + np.trace(c1) + np.trace(c2) - 2 * np.trace(covmean)
    return float(np.sqrt(max(w2sq, 0.0)))


def seg_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """Precision, recall, F1, IoU for binary masks (arrays of any shape, nonzero = defect), pooled over all pixels."""
    p, g = pred.astype(bool).ravel(), gt.astype(bool).ravel()
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou}
