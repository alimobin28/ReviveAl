"""Synthetic old-photo degradation (paper section 4.1).

The repo ships no scratch or paper texture files, so both textures are generated
procedurally. The defect types follow the paper: scratch textures blended with
addition / lighten-only / screen at random opacity, feathered holes that reveal
paper texture, film grain and blur.

degrade(y, rng) -> (x, mask): y, x are HxWx3 uint8 RGB, mask is HxW uint8 in {0,1}
(1 = scratch or hole pixel). All randomness comes from the given numpy Generator,
so the same seed gives the same output.
"""
import logging
from typing import Iterable, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)
ALL_MODES = ("scratch", "hole", "grain", "blur")
# probability that each defect type is applied when modes is None
DEFAULT_PROB = {"scratch": 0.9, "hole": 0.5, "grain": 0.9, "blur": 0.7}


def _elastic(img: np.ndarray, rng: np.random.Generator, alpha=6.0, sigma=8.0) -> np.ndarray:
    h, w = img.shape[:2]
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha * 4
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), sigma) * alpha * 4
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + dx, gy + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def scratch_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Procedural scratch layer, float32 HxW in [0,1] (1 = bright scratch)."""
    canvas = np.zeros((h, w), np.uint8)
    size = max(h, w)
    for _ in range(int(rng.integers(3, 26))):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.1, 0.9) * size
        steps = max(int(length // 6), 2)
        pts = [(x, y)]
        for _ in range(steps):
            ang += rng.normal(0, 0.15)
            x += np.cos(ang) * length / steps
            y += np.sin(ang) * length / steps
            pts.append((x, y))
        cv2.polylines(canvas, [np.array(pts, np.int32).reshape(-1, 1, 2)], False,
                      int(rng.integers(150, 256)), int(rng.integers(1, 3)), cv2.LINE_AA)
    for _ in range(int(rng.integers(0, 30))):  # dust specks
        cv2.circle(canvas, (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                   int(rng.integers(1, 3)), int(rng.integers(150, 256)), -1, cv2.LINE_AA)
    tex = cv2.GaussianBlur(canvas, (0, 0), 0.6).astype(np.float32) / 255.0
    return np.clip(_elastic(tex, rng), 0, 1)


def paper_texture(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Procedural aged-paper texture, uint8 HxWx3 RGB."""
    base = np.array([rng.uniform(190, 235), rng.uniform(180, 225), rng.uniform(150, 200)], np.float32)
    n = np.zeros((h, w), np.float32)
    for scale, wt in ((4, 0.5), (16, 0.3), (64, 0.2)):
        small = rng.normal(0, 1, (max(h // scale, 2), max(w // scale, 2))).astype(np.float32)
        n += wt * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    fib = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(40, 120))):
        x, y = int(rng.uniform(0, w)), int(rng.uniform(0, h))
        a = rng.uniform(0, 2 * np.pi)
        l = rng.uniform(3, 15)
        cv2.line(fib, (x, y), (int(x + l * np.cos(a)), int(y + l * np.sin(a))), 255, 1, cv2.LINE_AA)
    n += 0.3 * cv2.GaussianBlur(fib, (0, 0), 0.7).astype(np.float32) / 255.0
    paper = base[None, None, :] * (1.0 + 0.08 * n[..., None])
    return np.clip(paper, 0, 255).astype(np.uint8)


def _blend_scratch(img: np.ndarray, tex: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    opacity = rng.uniform(0.4, 1.0)
    a = (tex * opacity)[..., None]  # HxWx1 in [0,1]
    f = img.astype(np.float32) / 255.0
    mode = rng.choice(["add", "lighten", "screen"])
    layer = np.broadcast_to(tex[..., None], f.shape)
    if mode == "add":
        out = np.clip(f + a, 0, 1)
    elif mode == "lighten":
        out = np.maximum(f, a * layer + (1 - a) * f)
    else:
        scr = 1 - (1 - f) * (1 - layer)
        out = (1 - a) * f + a * scr
    mask = (tex * opacity > 0.2).astype(np.uint8)
    return (out * 255).round().astype(np.uint8), mask


def _hole_alpha(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Union of 1-4 random-shaped blobs with feathered edges, float32 in [0,1]."""
    alpha = np.zeros((h, w), np.float32)
    size = min(h, w)
    for _ in range(int(rng.integers(1, 5))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r0 = rng.uniform(0.03, 0.15) * size
        k = int(rng.integers(8, 17))
        ang = np.sort(rng.uniform(0, 2 * np.pi, k))
        rad = r0 * rng.uniform(0.5, 1.5, k)
        poly = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
        blob = np.zeros((h, w), np.uint8)
        cv2.fillPoly(blob, [poly], 255)
        alpha = np.maximum(alpha, cv2.GaussianBlur(blob, (0, 0), rng.uniform(2, 6)).astype(np.float32) / 255.0)
    return alpha


def degrade(y: np.ndarray, rng: np.random.Generator,
            modes: Optional[Iterable[str]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Degrade a clean image. modes=None picks each defect with DEFAULT_PROB, otherwise
    exactly the listed defects (subset of ALL_MODES) are applied."""
    h, w = y.shape[:2]
    if modes is None:
        modes = {m for m in ALL_MODES if rng.random() < DEFAULT_PROB[m]}
    else:
        modes = set(modes)
        assert modes <= set(ALL_MODES), f"unknown modes {modes - set(ALL_MODES)}"
    x = y.copy()
    mask = np.zeros((h, w), np.uint8)
    if "scratch" in modes:
        x, m = _blend_scratch(x, scratch_texture(h, w, rng), rng)
        mask |= m
    if "hole" in modes:
        alpha = _hole_alpha(h, w, rng)
        paper = paper_texture(h, w, rng).astype(np.float32)
        x = ((1 - alpha[..., None]) * x.astype(np.float32) + alpha[..., None] * paper).round().astype(np.uint8)
        mask |= (alpha > 0.5).astype(np.uint8)
    if "grain" in modes:
        sigma = rng.uniform(4, 25)
        noise = rng.normal(0, sigma, (h, w, 1)).astype(np.float32)
        x = np.clip(x.astype(np.float32) + noise, 0, 255).round().astype(np.uint8)
    if "blur" in modes:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.5, 2.5))
    if logger.isEnabledFor(logging.DEBUG):  # hot path: only pay for the statistic when DEBUG is on
        logger.debug("degrade %dx%d modes=%s defect_pixels=%.2f%%", w, h, sorted(modes), 100.0 * mask.mean())
    return x, mask
