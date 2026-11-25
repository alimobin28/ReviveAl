"""Full metric suite.

evaluate(pred_dir, gt_dir) -> {psnr, ssim, lpips, fid, n}   synthetic test (needs clean reference)
brisque_dir(pred_dir)      -> mean BRISQUE (lower is better)  real photos, no reference
No PSNR/SSIM on real photos: there is no ground truth.
"""
import logging
from pathlib import Path

import numpy as np
import torch

from src.eval.metrics import psnr, read_rgb, ssim

logger = logging.getLogger(__name__)

_LPIPS = None


def _lpips_model(dev):
    global _LPIPS
    if _LPIPS is None:
        logger.info("Loading LPIPS (alex) on %s", dev)
        import lpips
        _LPIPS = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    return _LPIPS


def _t(img):  # HxWx3 uint8 -> [1,3,H,W] in [-1,1]
    return torch.from_numpy(img).permute(2, 0, 1).float()[None] / 127.5 - 1


@torch.no_grad()
def lpips_dirs(pred_dir, gt_dir, dev="cuda") -> float:
    m, vals = _lpips_model(dev), []
    for p in sorted(Path(pred_dir).glob("*.png")):
        vals.append(m(_t(read_rgb(p)).to(dev), _t(read_rgb(Path(gt_dir) / p.name)).to(dev)).item())
    return float(np.mean(vals))


def _frechet(m1, s1, m2, s2, eps=1e-6):
    """Frechet distance between Gaussians. Own implementation: pytorch-fid's calls scipy sqrtm(disp=...),
    removed in current scipy."""
    from scipy import linalg
    diff = m1 - m2
    covmean = linalg.sqrtm(s1.dot(s2))
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        logger.warning("FID covariance product not finite; adding %.0e to the diagonal", eps)
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def fid_dirs(pred_dir, gt_dir, dev="cuda") -> float:
    """FID with the standard pytorch-fid Inception weights. Few images (100) make this noisy."""
    logger.info("Computing FID between %s and %s", Path(pred_dir).name, Path(gt_dir).name)
    from pytorch_fid.fid_score import compute_statistics_of_path
    from pytorch_fid.inception import InceptionV3
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    m1, s1 = compute_statistics_of_path(str(gt_dir), model, 50, 2048, dev, 0)
    m2, s2 = compute_statistics_of_path(str(pred_dir), model, 50, 2048, dev, 0)
    return _frechet(m1, s1, m2, s2)


@torch.no_grad()
def brisque_dir(pred_dir) -> float:
    logger.info("Computing BRISQUE for %s", pred_dir)
    import piq
    vals = []
    for p in sorted(Path(pred_dir).glob("*.png")):
        x = torch.from_numpy(read_rgb(p)).permute(2, 0, 1).float()[None] / 255.0
        vals.append(float(piq.brisque(x, data_range=1.0)))
    return float(np.mean(vals))


def evaluate(pred_dir, gt_dir, dev="cuda") -> dict:
    ps, ss = [], []
    files = sorted(Path(pred_dir).glob("*.png"))
    if not files:
        logger.warning("No PNG predictions found in %s", pred_dir)
    logger.info("Evaluating %d images from %s against %s", len(files), pred_dir, gt_dir)
    for p in files:
        a, b = read_rgb(p), read_rgb(Path(gt_dir) / p.name)
        ps.append(psnr(a, b))
        ss.append(ssim(a, b))
    return {"psnr": float(np.mean(ps)), "ssim": float(np.mean(ss)), "lpips": lpips_dirs(pred_dir, gt_dir, dev),
            "fid": fid_dirs(pred_dir, gt_dir, dev), "n": len(files)}
