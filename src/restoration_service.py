import io
import json
import logging
import re
import threading
import time
import zipfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.train.common import ckpt_path
from src.utils import load_config

logger = logging.getLogger(__name__)

# Accepted by content, not by file name: anything Pillow can decode (JPEG incl. .jfif/.jpe/.mpo, PNG, WEBP, AVIF,
# BMP, TIFF, GIF (first frame), JPEG 2000, ICO, TGA, PPM, ...). HEIC/HEIF works if the optional pillow-heif is installed.
try:  # optional
    import pillow_heif
    pillow_heif.register_heif_opener()
    logger.debug("HEIC/HEIF support enabled (pillow-heif)")
except Exception as _heif_exc:
    logger.debug("HEIC/HEIF support not available: %s", type(_heif_exc).__name__)
MAX_FILE_MB = 25
MAX_PIXELS = 36_000_000
MIN_SIDE = 32
MAX_SIDE_AI = 512        # latent models: attention memory grows with the square of the image area
MAX_SIDE_CLASSICAL = 1600
MAX_BATCH_FILES = 20
HISTORY_LIMIT = 8
MAX_SETTINGS_BYTES = 64 * 1024
MAX_MASK_BYTES = 8 * 1024 * 1024

ENGINES: Dict[str, dict] = {
    "ours_full": {"label": "AI: latent model, local + global (C)", "needs": ["vae1", "vae2", "map_full"], "t": "map_full",
                  "uses_mask": True, "ai": True},
    "ours_local": {"label": "AI: latent model, local branch (B)", "needs": ["vae1", "vae2", "map_local"], "t": "map_local",
                   "uses_mask": False, "ai": True},
    "ours_nofuse": {"label": "AI: latent model, no mask fusion (D)", "needs": ["vae1", "vae2", "map_nofuse"],
                    "t": "map_nofuse", "uses_mask": True, "ai": True},
    "pix2pix": {"label": "AI: Pix2Pix (A)", "needs": ["pix2pix"], "uses_mask": False, "ai": True},
    "classical": {"label": "Classical: OpenCV scratch/dust removal", "needs": [], "uses_mask": True, "ai": False},
    "enhance_only": {"label": "Enhancement only (no inpainting)", "needs": [], "uses_mask": False, "ai": False},
}


class ImageValidationError(ValueError):
    pass


class RestorationError(RuntimeError):
    pass


@dataclass
class RestoreOptions:
    engine: str = "ours_full"
    remove_damage: bool = True
    damage_source: str = "auto"        # "auto" (AI detector if available, else OpenCV) | "classical"
    detector_threshold: float = 0.3    # AI detector threshold
    sensitivity: float = 0.5           # OpenCV detector sensitivity 0..1
    denoise: float = 0.3               # 0..1
    white_balance: bool = True
    contrast: float = 0.2              # 0..1 (CLAHE strength)
    brightness: int = 0                # -50..50
    saturation: float = 1.0            # 0.5..2.0
    sharpen: float = 0.15              # 0..1
    strength: float = 1.0              # 0..1, blend of processed result with the original
    max_side: int = 512
    upscale_back: bool = False         # resize the result to the original uploaded size


@dataclass
class RestoreResult:
    original: np.ndarray               # the (possibly downscaled) image that was processed
    restored: np.ndarray
    mask: Optional[np.ndarray]
    steps: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    seconds: float = 0.0


# ---------------------------------------------------------------- validation / io
# This helper converts any Pillow image mode into a normal RGB array.
# It puts transparent images on a white background.
# It rescales 16 bit and floating point images to the range 0 to 255.
# Other modes are converted directly into RGB.
def _to_rgb_uint8(im: Image.Image) -> np.ndarray:
    if im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        return np.asarray(bg, dtype=np.uint8).copy()
    if im.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        a = np.asarray(im).astype(np.float64)
        lo, hi = float(a.min()), float(a.max())
        a = (a - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(a)
        return np.repeat(a.astype(np.uint8)[..., None], 3, axis=2)
    return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


# This function checks and decodes an uploaded image.
# It passes the work to `_decode_upload`.
# If the upload is rejected, it logs a warning and raises the error again.
# If it succeeds, it logs only format and size details and returns the image with them.
def validate_upload(name: str, data: bytes) -> Tuple[np.ndarray, dict]:
    try:
        arr, info = _decode_upload(name, data)
    except ImageValidationError as exc:
        logger.warning("Upload rejected (%d bytes): %s", len(data or b""), exc)
        raise
    logger.info("Upload accepted: format=%s size=%dx%d bytes=%d", info["format"], info["width"], info["height"], info["bytes"])
    return arr, info


# This function does the actual checking and decoding of an upload.
# It rejects empty files, very large files and images that are too big or too small.
# It tries Pillow first, fixes the photo orientation and takes the first frame of animations.
# If Pillow fails, it tries OpenCV, and raises a clear error if that also fails.
def _decode_upload(name: str, data: bytes) -> Tuple[np.ndarray, dict]:
    if not data:
        raise ImageValidationError("The file is empty.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise ImageValidationError(f"The file is larger than {MAX_FILE_MB} MB.")
    fmt = None
    try:
        im = Image.open(io.BytesIO(data))
        fmt, (w, h) = im.format, im.size
        if w * h > MAX_PIXELS:
            raise ImageValidationError(f"The image is too large ({w}x{h}). Maximum is {MAX_PIXELS // 1_000_000} megapixels.")
        if min(w, h) < MIN_SIDE:
            raise ImageValidationError(f"The image is too small ({w}x{h}). Minimum side is {MIN_SIDE} px.")
        logger.debug("Decoding %s image %dx%d mode=%s", fmt, w, h, im.mode)
        im.seek(0)                       # animated GIF / WEBP / APNG: first frame
        im.load()
        arr = _to_rgb_uint8(ImageOps.exif_transpose(im))
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError, ValueError, EOFError):
        logger.debug("Pillow could not decode the upload; trying OpenCV", exc_info=True)
        # last resort: OpenCV decodes some files Pillow rejects
        dec = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if dec is None:
            ext = Path(name or "").suffix.lower()
            hint = " HEIC/HEIF needs `pip install pillow-heif`." if ext in (".heic", ".heif") else ""
            raise ImageValidationError("This is not an image file I can read, or it is corrupted." + hint) from None
        arr, fmt = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB), "OpenCV"
        if min(arr.shape[:2]) < MIN_SIDE:
            raise ImageValidationError(f"The image is too small ({arr.shape[1]}x{arr.shape[0]}). Minimum side is {MIN_SIDE} px.")
    return arr, {"format": fmt, "width": arr.shape[1], "height": arr.shape[0], "bytes": len(data)}


# This function shrinks an image if it is too large.
# It compares the longest side with the allowed maximum.
# It keeps the aspect ratio while resizing.
# It returns the image and a flag that says whether it was resized.
def fit_image(img: np.ndarray, max_side: int) -> Tuple[np.ndarray, bool]:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img, False
    logger.debug("Downscaling %dx%d to long side %d", w, h, max_side)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA), True


# This function turns an image into bytes for download.
# It writes the image into memory instead of a file on disk.
# It can save as lossless PNG.
# For other format values, it saves a JPEG with the chosen quality.
def encode_image(img: np.ndarray, fmt: str = "PNG", quality: int = 95) -> bytes:
    buf = io.BytesIO()
    im = Image.fromarray(img)
    if fmt.upper() == "PNG":
        im.save(buf, "PNG", compress_level=6)
    else:
        im.save(buf, "JPEG", quality=int(quality), subsampling=0, optimize=True)
    return buf.getvalue()


# ---------------------------------------------------------------- classical image operations
# This function finds damage with classic OpenCV methods.
# It looks for thin bright and dark marks using top hat and black hat filters.
# It chooses a threshold based on the sensitivity setting, and tightens it if over 8 percent is selected.
# It makes the final mask slightly bigger and returns it.
def classical_damage_mask(img: np.ndarray, sensitivity: float = 0.5) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    resp = np.zeros(gray.shape, np.uint8)
    for k in (5, 9):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        resp = np.maximum(resp, cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, ker))
        resp = np.maximum(resp, cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker))
    pct = 99.8 - 1.8 * float(np.clip(sensitivity, 0, 1))
    thr = max(12.0, float(np.percentile(resp, pct)))
    mask = (resp > thr).astype(np.uint8)
    if mask.mean() > 0.08:
        mask = (resp > float(np.percentile(resp, 92))).astype(np.uint8)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8))


# This function fills damaged areas using Telea inpainting.
# If the mask is empty, it returns the original image.
# Otherwise, it gives the image and mask to OpenCV.
# OpenCV fills the marked pixels using nearby pixels.
def inpaint(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return img
    return cv2.inpaint(img, (mask * 255).astype(np.uint8), 3, cv2.INPAINT_TELEA)


# This function removes noise from a color image.
# If the amount is zero or less, it does nothing.
# It turns the amount into a filter strength.
# It then uses OpenCV non local means denoising.
def denoise(img: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    h = float(np.clip(amount, 0, 1)) * 10.0
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)


# This function corrects an overall color tint such as sepia or yellowing.
# It calculates the average of each color channel.
# It scales each channel to bring the averages closer, with limits on the scaling.
# It keeps the pixel values valid and returns the new image.
def gray_world_balance(img: np.ndarray) -> np.ndarray:
    means = img.reshape(-1, 3).mean(0)
    gain = np.clip(means.mean() / np.maximum(means, 1.0), 0.6, 1.6)
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


# This function improves the local contrast of an image.
# If the amount is zero, it returns the image unchanged.
# It converts the image to LAB color space and applies CLAHE only to lightness.
# It then changes the image back to RGB.
def enhance_contrast(img: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.0 + 3.0 * float(np.clip(amount, 0, 1)), tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# This function makes an image brighter or darker.
# If the value is zero, it returns the same image.
# Otherwise, it adds the value to the pixels using OpenCV.
# OpenCV keeps the result within the valid pixel range.
def adjust_brightness(img: np.ndarray, beta: int) -> np.ndarray:
    return img if beta == 0 else cv2.convertScaleAbs(img, alpha=1.0, beta=int(beta))


# This function changes how strong the colors are.
# If the factor is very close to one, it does nothing.
# It converts the image to HSV and multiplies the saturation channel.
# It limits the values and converts the image back to RGB.
def adjust_saturation(img: np.ndarray, factor: float) -> np.ndarray:
    if abs(factor - 1.0) < 1e-3:
        return img
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


# This function makes image details look sharper.
# If the amount is zero, it does nothing.
# It makes a blurred copy of the image.
# It uses the difference from that copy to strengthen edges, which is called unsharp masking.
def sharpen(img: np.ndarray, amount: float) -> np.ndarray:
    if amount <= 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.addWeighted(img, 1 + 1.5 * amount, blur, -1.5 * amount, 0)


# ---------------------------------------------------------------- service
class RestorationService:
    # This method prepares the restoration service.
    # It loads the config and chooses the GPU or CPU.
    # It creates empty places to cache the models.
    # It also creates a lock to protect model loading, without loading any model yet.
    def __init__(self, device: Optional[str] = None):
        import torch
        self.cfg = load_config()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("RestorationService ready on %s", self.device)
        self._latent: Dict[str, tuple] = {}
        self._pix2pix = None
        self._detector = None
        self._vaes = None
        self._lock = threading.RLock()  # one service is shared by all browser sessions

    # -- availability
    # This method checks which restoration engines can be used.
    # For each engine, it looks for the checkpoint files it needs.
    # It records which files are missing.
    # It returns each engine's label, availability and mask support.
    def engine_status(self) -> Dict[str, dict]:
        out = {}
        for key, spec in ENGINES.items():
            missing = [f"{n}.pth" for n in spec["needs"] if not ckpt_path(n, self.cfg).with_suffix(".pth").exists()]
            out[key] = {"label": spec["label"], "available": not missing, "missing": missing,
                        "ai": spec["ai"], "uses_mask": spec["uses_mask"]}
        return out

    # This method checks whether the learned scratch detector can be used.
    # It builds the expected checkpoint path.
    # It looks for the file `scratch_unet.pth`.
    # It returns true if the file exists and false otherwise.
    def detector_available(self) -> bool:
        return ckpt_path("scratch_unet", self.cfg).with_suffix(".pth").exists()

    # -- lazy model loading
    # This method loads the scratch detector only when needed.
    # It uses the lock while checking the cache.
    # On first use, it creates the model, loads the weights and sets evaluation mode.
    # It returns the cached detector on later calls.
    def _load_detector(self):
        with self._lock:
            if self._detector is None:
                import torch
                from src.models.unet_scratch import ScratchUNet
                net = ScratchUNet().to(self.device).eval()
                net.load_state_dict(torch.load(ckpt_path("scratch_unet", self.cfg).with_suffix(".pth"),
                                               map_location=self.device)["net"])
                self._detector = net
                logger.info("Scratch detector loaded on %s", self.device)
        return self._detector

    # This method loads the models for a chosen latent engine.
    # The first time, it loads both autoencoders and the mapping network.
    # For other engines, it reuses the autoencoders and loads only the new mapping network.
    # It caches the result under the mapping network name and returns it.
    def _load_latent(self, t_name: str):
        with self._lock:
            if t_name not in self._latent:
                if self._vaes is None:
                    from src.infer import load_pipeline
                    e, t, g = load_pipeline(self.cfg, t_name, dev=self.device)
                    self._vaes = (e, g)
                else:  # reuse the VAEs, read only the mapping network
                    import torch
                    from src.models.mapping import MappingNetwork
                    ck = torch.load(ckpt_path(t_name, self.cfg).with_suffix(".pth"), map_location=self.device)
                    t = MappingNetwork(self.cfg["latent_channels"], use_global=ck["use_global"], fusion=ck["fusion"])
                    t.load_state_dict(ck["T"])
                    t = t.to(self.device).eval()
                    logger.info("Mapping network %s loaded (VAEs reused)", t_name)
                self._latent[t_name] = (self._vaes[0], t, self._vaes[1])
            return self._latent[t_name]

    # This method loads the Pix2Pix generator only when needed.
    # It protects loading with the shared lock.
    # It loads the saved weights and sets evaluation mode.
    # It stores the model and returns the same copy later.
    def _load_pix2pix(self):
        with self._lock:
            if self._pix2pix is None:
                import torch
                from src.models.pix2pix import UNetGenerator
                g = UNetGenerator().to(self.device).eval()
                g.load_state_dict(torch.load(ckpt_path("pix2pix", self.cfg).with_suffix(".pth"),
                                             map_location=self.device)["G"])
                self._pix2pix = g
                logger.info("Pix2Pix generator loaded on %s", self.device)
        return self._pix2pix

    # -- steps
    # This method chooses how to find damage in an image.
    # In automatic mode, it uses the learned detector if its file exists.
    # Otherwise, it uses the OpenCV method.
    # It returns the mask and the name of the method used.
    def damage_mask(self, img: np.ndarray, opts: RestoreOptions) -> Tuple[np.ndarray, str]:
        if opts.damage_source == "auto" and self.detector_available():
            from src.detect import detect
            return detect(img, self._load_detector(), dev=self.device, thr=opts.detector_threshold), "AI scratch detector"
        return classical_damage_mask(img, opts.sensitivity), "OpenCV morphological detector"

    # This method runs the chosen restoration model.
    # For latent engines, it pads the image, passes a mask if supported and crops the result.
    # For Pix2Pix, it calls the tiled restore function.
    # For any other engine, it returns the image unchanged.
    def _run_engine(self, img, opts, mask):
        spec = ENGINES[opts.engine]
        if spec.get("t"):
            from src.infer import pad_to_multiple, restore
            e, t, g = self._load_latent(spec["t"])
            padded, (h, w) = pad_to_multiple(img, 4)
            m = None
            if mask is not None and spec["uses_mask"]:
                m = np.pad(mask, ((0, padded.shape[0] - h), (0, padded.shape[1] - w)))
            return restore(padded, e, t, g, m, dev=self.device)[:h, :w]
        if opts.engine == "pix2pix":
            from src.baselines.infer_pix2pix import restore
            return restore(img, self._load_pix2pix(), dev=self.device)
        return img

    # -- main entry
    # This is the main method that restores one photo.
    # It resizes the image, finds damage if needed and runs the chosen engine or classic inpainting.
    # It then applies denoising, color and detail changes, blending and optional upscaling.
    # It returns the result with notes and timing, and turns failures into clear restoration errors.
    def restore(self, img: np.ndarray, opts: RestoreOptions,
                progress: Optional[Callable[[float, str], None]] = None,
                original_size: Optional[Tuple[int, int]] = None,
                mask_override: Optional[np.ndarray] = None) -> RestoreResult:
        cb = progress or (lambda f, m: None)
        if opts.engine not in ENGINES:
            logger.error("Unknown restoration engine requested: %r", opts.engine)
            raise RestorationError(f"Unknown restoration engine '{opts.engine}'.")
        status = self.engine_status()[opts.engine]
        if not status["available"]:
            logger.error("Engine %s unavailable, missing checkpoints: %s", opts.engine, status["missing"])
            raise RestorationError("Model files missing: " + ", ".join(status["missing"]) + " (expected in checkpoints/).")
        t0 = time.time()
        steps, notes = [], []
        logger.info("Restore started: engine=%s image=%dx%d remove_damage=%s denoise=%.2f strength=%.2f max_side=%d",
                    opts.engine, img.shape[1], img.shape[0], opts.remove_damage, opts.denoise, opts.strength, opts.max_side)
        try:
            spec = ENGINES[opts.engine]
            work, resized = working_image(img, opts)
            if resized:
                notes.append(f"Resized from {img.shape[1]}x{img.shape[0]} to {work.shape[1]}x{work.shape[0]} for processing.")
            base = work.copy()
            cb(0.05, "Image prepared")

            mask = None
            if opts.remove_damage and opts.engine != "enhance_only":
                cb(0.15, "Detecting scratches, cracks and dust")
                if mask_override is not None:
                    if mask_override.shape != work.shape[:2]:
                        raise RestorationError("The edited mask does not match the photo. Reset the mask and try again.")
                    mask, how = (mask_override > 0).astype(np.uint8), "edited by you"
                else:
                    mask, how = self.damage_mask(work, opts)
                steps.append(f"Damage mask ({how}): {100 * mask.mean():.1f}% of pixels")

            out = work
            cb(0.35, "Restoring")
            if spec["ai"]:
                if opts.remove_damage and mask is not None and not spec["uses_mask"]:
                    out = inpaint(out, mask)
                    steps.append("Inpainted detected damage before the model (this engine takes no mask)")
                out = self._run_engine(out, opts, mask)
                steps.append(spec["label"])
                if spec["uses_mask"] and mask is None:
                    notes.append("No mask was given: the global branch was not used (local branch only).")
            elif opts.engine == "classical":
                if mask is not None:
                    out = inpaint(out, mask)
                    steps.append("Inpainted damage (OpenCV Telea)")
                else:
                    notes.append("Damage removal is off, so the classical engine changed nothing.")
            cb(0.65, "Removing noise")
            if opts.denoise > 0:
                out = denoise(out, opts.denoise)
                steps.append(f"Denoise {opts.denoise:.2f}")
            cb(0.8, "Enhancing colour and detail")
            if opts.white_balance:
                out = gray_world_balance(out)
                steps.append("Colour cast correction (gray-world)")
            out = enhance_contrast(out, opts.contrast)
            out = adjust_brightness(out, opts.brightness)
            out = adjust_saturation(out, opts.saturation)
            out = sharpen(out, opts.sharpen)
            if opts.contrast > 0 or opts.brightness or abs(opts.saturation - 1) > 1e-3 or opts.sharpen > 0:
                steps.append("Contrast / brightness / saturation / sharpen adjustments")
            if opts.strength < 1.0:
                out = cv2.addWeighted(out, opts.strength, base, 1 - opts.strength, 0)
                steps.append(f"Blended {int(opts.strength * 100)}% restored with the original")
            if opts.upscale_back and original_size is not None and (out.shape[1], out.shape[0]) != original_size:
                out = cv2.resize(out, original_size, interpolation=cv2.INTER_CUBIC)
                base = cv2.resize(base, original_size, interpolation=cv2.INTER_CUBIC)
                notes.append("Result enlarged back to the original size (bicubic); it carries no extra detail.")
            cb(1.0, "Done")
            logger.info("Restore finished in %.2fs: %s", time.time() - t0, "; ".join(steps) or "no steps")
            return RestoreResult(base, np.ascontiguousarray(out), mask, steps, notes, time.time() - t0)
        except RestorationError:
            logger.error("Restore failed with a handled error (engine=%s)", opts.engine)
            raise
        except Exception as exc:  # report GPU memory problems in plain words, everything else with its type
            logger.exception("Restore crashed (engine=%s, image=%dx%d)", opts.engine, img.shape[1], img.shape[0])
            if "out of memory" in str(exc).lower():
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    logger.debug("torch.cuda.empty_cache() failed after out-of-memory", exc_info=True)
                raise RestorationError("Out of memory. Lower the working size and try again.") from exc
            raise RestorationError(f"Restoration failed ({type(exc).__name__}): {exc}") from exc

    # -- several engines / several files
    # This method runs several engines on the same photo.
    # It gives all engines the same working size.
    # It also shares one damage mask when damage removal is on.
    # If one engine has a restoration error, it records it and continues with the others.
    def compare(self, img: np.ndarray, engines: List[str], opts: RestoreOptions, mask: Optional[np.ndarray] = None,
                progress: Optional[Callable[[float, str], None]] = None) -> Dict[str, dict]:
        if not engines:
            return {}
        shared = replace(opts, max_side=shared_max_side(engines, opts), upscale_back=False)
        if mask is None and shared.remove_damage:
            work, _ = working_image(img, replace(shared, engine=engines[0]))
            mask, _how = self.damage_mask(work, shared)
        out: Dict[str, dict] = {}
        for i, engine in enumerate(engines):
            if progress:
                progress(i / len(engines), f"Running {ENGINES.get(engine, {}).get('label', engine)}")
            try:
                out[engine] = {"result": self.restore(img, replace(shared, engine=engine), mask_override=mask)}
            except RestorationError as exc:
                out[engine] = {"error": str(exc)}
        if progress:
            progress(1.0, "Done")
        return out

    # This method restores many files in one run.
    # It limits the batch size and creates safe unique output names.
    # It restores each file and records bad files as skipped without stopping.
    # It returns a ZIP of successful results, if there are any, and a report for every file.
    def restore_batch(self, files: List[Tuple[str, bytes]], opts: RestoreOptions, fmt: str = "PNG", quality: int = 95,
                      progress: Optional[Callable[[float, str], None]] = None) -> Tuple[Optional[bytes], List[dict]]:
        if len(files) > MAX_BATCH_FILES:
            raise RestorationError(f"At most {MAX_BATCH_FILES} files per batch.")
        names = unique_names([n for n, _ in files], fmt)
        report, entries = [], []
        for i, ((name, data), out_name) in enumerate(zip(files, names)):
            if progress:
                progress(i / max(len(files), 1), f"File {i + 1} of {len(files)}")
            row = {"file": name, "status": "restored", "detail": "", "output": out_name}
            try:
                img, _ = validate_upload(name, data)
                res = self.restore(img, opts, original_size=(img.shape[1], img.shape[0]))
                entries.append((out_name, encode_image(res.restored, fmt, quality)))
                row["detail"] = f"{res.seconds:.1f} s"
            except (ImageValidationError, RestorationError) as exc:
                row.update(status="skipped", detail=str(exc), output="")
            except Exception as exc:  # one broken file must never end the batch
                logger.exception("Batch item %d failed unexpectedly", i + 1)
                row.update(status="skipped", detail=f"Unexpected problem ({type(exc).__name__})", output="")
            report.append(row)
        if progress:
            progress(1.0, "Done")
        logger.info("Batch finished: %d restored, %d skipped", len(entries), len(files) - len(entries))
        return (make_zip(entries) if entries else None), report


# ---------------------------------------------------------------- geometry and masks
# This function rotates, flips and crops an image.
# It first rotates in steps of 90 degrees and then flips if requested.
# It checks that the crop percentages are valid and the cropped area is large enough.
# It returns the final cropped image.
def transform_image(img: np.ndarray, quarter_turns: int = 0, flip_h: bool = False, flip_v: bool = False,
                    keep_x: Tuple[int, int] = (0, 100), keep_y: Tuple[int, int] = (0, 100)) -> np.ndarray:
    k = int(quarter_turns) % 4
    out = np.rot90(img, -k) if k else img
    if flip_h:
        out = out[:, ::-1]
    if flip_v:
        out = out[::-1]
    h, w = out.shape[:2]
    for lo, hi in (keep_x, keep_y):
        if not 0 <= lo < hi <= 100:
            raise ImageValidationError("The crop range is invalid.")
    x0, x1 = round(w * keep_x[0] / 100), round(w * keep_x[1] / 100)
    y0, y1 = round(h * keep_y[0] / 100), round(h * keep_y[1] / 100)
    if min(x1 - x0, y1 - y0) < MIN_SIDE:
        raise ImageValidationError(f"The cropped area is smaller than {MIN_SIDE} px. Widen the crop.")
    return np.ascontiguousarray(out[y0:y1, x0:x1])


# This function creates the image size that an engine will actually use.
# It checks whether the chosen engine uses a learned model.
# It picks the matching size limit and also respects the user's setting.
# It calls `fit_image` and returns its result.
def working_image(img: np.ndarray, opts: RestoreOptions) -> Tuple[np.ndarray, bool]:
    cap = MAX_SIDE_AI if ENGINES[opts.engine]["ai"] else MAX_SIDE_CLASSICAL
    return fit_image(img, min(opts.max_side, cap))


# This function finds one size limit that works for several engines.
# It looks at the limit of each chosen engine.
# It also looks at the user's maximum size.
# It returns the smallest value.
def shared_max_side(engines: List[str], opts: RestoreOptions) -> int:
    caps = [MAX_SIDE_AI if ENGINES[e]["ai"] else MAX_SIDE_CLASSICAL for e in engines]
    return min([opts.max_side] + caps)


# This function safely reads a mask edited by the user.
# It checks that the data is not empty or too large.
# It requires a PNG with the same size as the image.
# It converts it into zeros and ones, where bright pixels mean damage.
def decode_mask(data: bytes, shape: Tuple[int, int]) -> np.ndarray:
    if not data or len(data) > MAX_MASK_BYTES:
        raise ImageValidationError("The edited mask is empty or too large.")
    try:
        im = Image.open(io.BytesIO(data))
        if im.format != "PNG" or (im.height, im.width) != tuple(shape):
            raise ImageValidationError("The edited mask does not match the photo. Reset the mask and try again.")
        arr = np.asarray(im.convert("L"))
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise ImageValidationError("The edited mask could not be read.") from None
    return (arr > 127).astype(np.uint8)


# This function shows the damage mask on top of the photo.
# It makes a copy of the image.
# It paints the masked pixels red.
# It returns the copy, so the original does not change.
def mask_overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy()
    out[mask > 0] = (255, 40, 40)
    return out


# ---------------------------------------------------------------- files, settings, history
# This function creates a safe base file name.
# It removes folder paths and the file extension.
# It replaces unsupported characters with underscores and limits the length.
# If nothing useful remains, it returns `photo`.
def safe_stem(name: str) -> str:
    stem = Path(str(name).replace("\\", "/").split("/")[-1]).stem
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:60]
    return stem or "photo"


# This function creates different output names for many files.
# It builds each safe name with the ending `_restored`.
# If a name repeats, ignoring letter case, it adds a number.
# It returns the names in the same order as the input.
def unique_names(names: List[str], fmt: str) -> List[str]:
    ext = "png" if fmt.upper() == "PNG" else "jpg"
    used, out = set(), []
    for n in names:
        base = f"{safe_stem(n)}_restored"
        cand, i = f"{base}.{ext}", 2
        while cand.lower() in used:
            cand, i = f"{base}_{i}.{ext}", i + 1
        used.add(cand.lower())
        out.append(cand)
    return out


# This function puts several files into one ZIP archive.
# It builds the archive in memory.
# It adds each name and its byte data.
# It stores them without compression, because images are already compressed.
def make_zip(entries: List[Tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:  # images are already compressed
        for name, data in entries:
            zf.writestr(name, data)
    return buf.getvalue()


# name -> (type, allowed choices or (min, max))
SETTINGS_SCHEMA = {
    "engine": (str, tuple(ENGINES)), "remove_damage": (bool, None), "damage_source": (str, ("auto", "classical")),
    "detector_threshold": (float, (0.05, 0.95)), "sensitivity": (float, (0.0, 1.0)), "denoise": (float, (0.0, 1.0)),
    "white_balance": (bool, None), "contrast": (float, (0.0, 1.0)), "brightness": (int, (-50, 50)),
    "saturation": (float, (0.5, 2.0)), "sharpen": (float, (0.0, 1.0)), "strength": (float, (0.0, 1.0)),
    "max_side": (int, (256, 1600)), "upscale_back": (bool, None),
}


# This function saves restoration settings as JSON text.
# It converts the options object into a dictionary.
# It adds the application name and format version.
# It returns neatly formatted text that can be downloaded.
def export_settings(opts: RestoreOptions) -> str:
    return json.dumps({"app": "photorevive", "version": 1, "settings": asdict(opts)}, indent=2)


# This function safely loads a settings file.
# It checks the file size, JSON format, application name and version.
# It checks every setting name, type and allowed range.
# It returns a new options object, or rejects the file with a clear error.
def import_settings(data: bytes) -> RestoreOptions:
    # This small helper rejects an invalid settings file.
    # It receives the reason as a message.
    # It logs a warning with that reason.
    # It raises `ImageValidationError` for the caller.
    def bad(msg):
        logger.warning("Settings import rejected: %s", msg)
        raise ImageValidationError(f"Settings file rejected: {msg}")

    if len(data) > MAX_SETTINGS_BYTES:
        bad("the file is too large.")
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        bad("it is not valid JSON.")
    if not isinstance(doc, dict) or doc.get("app") != "photorevive" or doc.get("version") != 1 \
            or not isinstance(doc.get("settings"), dict):
        bad("it is not a PhotoRevive version 1 settings file.")
    values = {}
    for key, val in doc["settings"].items():
        if key not in SETTINGS_SCHEMA:
            bad("it contains an unknown setting.")
        kind, rule = SETTINGS_SCHEMA[key]
        if kind is bool:
            ok = isinstance(val, bool)
        elif kind is str:
            ok = isinstance(val, str) and val in rule
        else:  # bool is a subclass of int, so exclude it explicitly
            number = isinstance(val, int) or (kind is float and isinstance(val, float))
            ok = number and not isinstance(val, bool) and rule[0] <= val <= rule[1]
        if not ok:
            bad(f"invalid value for '{key}'.")
        values[key] = float(val) if kind is float else val
    if "max_side" in values and (values["max_side"] - 256) % 64:
        bad("'max_side' must be 256 plus a multiple of 64.")
    return RestoreOptions(**values)


# This function adds a new entry to the history list.
# It puts the new entry first.
# It keeps older entries only up to the limit.
# It returns a new list without changing the old one.
def add_history(history: List[dict], entry: dict, limit: int = HISTORY_LIMIT) -> List[dict]:
    return [entry] + history[: max(limit - 1, 0)]


# This function creates a small preview image.
# It shrinks the image so its longest side fits the given size.
# It uses `fit_image` for resizing.
# It returns a copy of the result.
def thumbnail(img: np.ndarray, side: int = 160) -> np.ndarray:
    return fit_image(img, side)[0].copy()


# This function suggests what to do after an error.
# It changes the error message to lowercase.
# It searches for known phrases such as out of memory or missing model files.
# It returns matching advice, or general advice if nothing matches.
def error_advice(message: str) -> str:
    m = message.lower()
    for needle, advice in (
            ("out of memory", "Lower the working size, crop the photo, or close other programs using the GPU."),
            ("model files missing", "Copy the listed .pth files into checkpoints/, or choose the OpenCV or enhancement-only engine."),
            ("too large", "Resize or crop the image in another program, or save it as JPEG, then upload it again."),
            ("too small", "Use a larger scan or widen the crop."),
            ("mask", "Press 'Discard mask edits' and edit the mask again."),
            ("heic", "Convert the photo to JPEG, or install pillow-heif."),
            ("not an image", "Open the file in a photo viewer and save it again as PNG or JPEG."),
            ("corrupt", "Open the file in a photo viewer and save it again as PNG or JPEG."),
            ("settings file", "Export a fresh settings file from this app and edit only the values.")):
        if needle in m:
            return advice
    return "Try another engine or a smaller working size. Details are in logs/app.errors.log."
