import logging
from pathlib import Path

import numpy as np
import torch

from src.eval.metrics import psnr, read_rgb, ssim

logger = logging.getLogger(__name__)

_LPIPS = None


# This helper loads the LPIPS model that judges visual difference.
# It uses the AlexNet version of LPIPS on the requested device.
# It loads the model only the first time and stores it in a global variable.
# Later calls return the same stored model, which saves time.
def _lpips_model(dev):
    global _LPIPS
    if _LPIPS is None:
        logger.info("Loading LPIPS (alex) on %s", dev)
        import lpips
        _LPIPS = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    return _LPIPS


# This helper prepares one image for the LPIPS model.
# It turns the NumPy image into a PyTorch tensor.
# It puts the channels first and adds a batch dimension.
# It also changes pixel values from 0 to 255 into -1 to 1.
def _t(img):  # HxWx3 uint8 -> [1,3,H,W] in [-1,1]
    return torch.from_numpy(img).permute(2, 0, 1).float()[None] / 127.5 - 1


# This function measures the visual difference between two image folders.
# It matches restored and clean PNG images by file name.
# It calculates an LPIPS score for each pair.
# It returns the average, where a lower score is better.
@torch.no_grad()
def lpips_dirs(pred_dir, gt_dir, dev="cuda") -> float:
    m, vals = _lpips_model(dev), []
    for p in sorted(Path(pred_dir).glob("*.png")):
        vals.append(m(_t(read_rgb(p)).to(dev), _t(read_rgb(Path(gt_dir) / p.name)).to(dev)).item())
    return float(np.mean(vals))


# This function measures the distance between two groups of image features.
# Each group is described by its mean and covariance.
# It calculates the Frechet distance and adds a tiny value if the math gives invalid numbers.
# The project has its own version because the library version fails with newer SciPy.
def _frechet(m1, s1, m2, s2, eps=1e-6):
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


# This function calculates the FID score for two image folders.
# It uses an Inception network to get features from both sets of images.
# It then passes their statistics to `_frechet`.
# A lower score is better, but the score is noisy with only about 100 images.
def fid_dirs(pred_dir, gt_dir, dev="cuda") -> float:
    logger.info("Computing FID between %s and %s", Path(pred_dir).name, Path(gt_dir).name)
    from pytorch_fid.fid_score import compute_statistics_of_path
    from pytorch_fid.inception import InceptionV3
    model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    m1, s1 = compute_statistics_of_path(str(gt_dir), model, 50, 2048, dev, 0)
    m2, s2 = compute_statistics_of_path(str(pred_dir), model, 50, 2048, dev, 0)
    return _frechet(m1, s1, m2, s2)


# This function checks image quality without any clean reference image.
# It reads every PNG in the folder and scales it to values between 0 and 1.
# It calculates a BRISQUE score for each image using the `piq` library.
# It returns the average score, where lower is reported as better.
@torch.no_grad()
def brisque_dir(pred_dir) -> float:
    logger.info("Computing BRISQUE for %s", pred_dir)
    import piq
    vals = []
    for p in sorted(Path(pred_dir).glob("*.png")):
        x = torch.from_numpy(read_rgb(p)).permute(2, 0, 1).float()[None] / 255.0
        vals.append(float(piq.brisque(x, data_range=1.0)))
    return float(np.mean(vals))


# This is the main evaluation function for tests that have clean images.
# It calculates PSNR and SSIM for each pair and averages them.
# It also calls the LPIPS and FID functions.
# It returns these four scores and the image count, without BRISQUE.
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
