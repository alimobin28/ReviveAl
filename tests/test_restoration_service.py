import io

import numpy as np
import pytest
from PIL import Image

from src.restoration_service import (ImageValidationError, RestorationError, RestorationService, RestoreOptions,
                                     classical_damage_mask, encode_image, fit_image, gray_world_balance,
                                     validate_upload)
from src.train.common import ckpt_path
from src.utils import load_config

CFG = load_config()


# ---- validation
def _enc(fmt, mode="RGB", w=64, h=48, **kw):
    arr = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).convert(mode).save(buf, fmt, **kw)
    return buf.getvalue()


@pytest.mark.parametrize("name,fmt,kw", [
    ("a.png", "PNG", {}), ("b.JPG", "JPEG", {}), ("c.jfif", "JPEG", {}), ("d.jpe", "JPEG", {}),
    ("e.webp", "WEBP", {}), ("f.bmp", "BMP", {}), ("g.tif", "TIFF", {}), ("h.gif", "GIF", {}),
    ("i.avif", "AVIF", {}), ("j.jp2", "JPEG2000", {}), ("k.tga", "TGA", {}), ("l.ppm", "PPM", {}),
    ("no_extension", "PNG", {}), ("wrong.txt", "PNG", {}), ("png_named.jpg", "PNG", {}),
])
def test_accepts_many_formats_by_content(name, fmt, kw):
    img, info = validate_upload(name, _enc(fmt, **kw))
    assert img.shape == (48, 64, 3) and img.dtype == np.uint8 and info["width"] == 64


@pytest.mark.parametrize("mode,fmt", [("RGBA", "PNG"), ("LA", "PNG"), ("L", "PNG"), ("P", "PNG"), ("1", "PNG"),
                                      ("CMYK", "JPEG"), ("CMYK", "TIFF"), ("I;16", "PNG"), ("L", "BMP")])
def test_any_colour_mode_becomes_rgb(mode, fmt):
    img, _ = validate_upload("x." + fmt.lower(), _enc(fmt, mode=mode))
    assert img.shape == (48, 64, 3) and img.dtype == np.uint8


def test_16bit_is_scaled_not_clipped():
    arr = np.tile(np.linspace(0, 65535, 64, dtype=np.uint16), (48, 1))
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    img, _ = validate_upload("x.png", buf.getvalue())
    assert img[:, 0].max() < 10 and img[:, -1].min() > 245


def test_animated_gif_uses_first_frame():
    frames = [Image.new("RGB", (64, 48), c) for c in ((255, 0, 0), (0, 0, 255))]
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:])
    img, _ = validate_upload("a.gif", buf.getvalue())
    assert img[..., 0].mean() > 200 and img[..., 2].mean() < 60


def test_exif_orientation_is_applied():
    im = Image.fromarray(np.zeros((40, 80, 3), np.uint8))
    exif = Image.Exif()
    exif[274] = 6  # rotate 90 degrees
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    img, _ = validate_upload("a.jpg", buf.getvalue())
    assert img.shape[:2] == (80, 40)


@pytest.mark.parametrize("name,data,msg", [
    ("a.png", b"", "empty"),
    ("a.png", b"not an image at all", "not an image"),
    ("a.pdf", b"%PDF-1.4 fake", "not an image"),
    ("a.png", _enc("PNG", w=8, h=8), "too small"),
    ("a.heic", b"\x00\x00\x00\x18ftypheic" + b"\x00" * 40, "pillow-heif"),
])
def test_rejects_bad_uploads(name, data, msg):
    with pytest.raises(ImageValidationError, match=msg):
        validate_upload(name, data)


def test_truncated_file_rejected():
    with pytest.raises(ImageValidationError):
        validate_upload("a.png", _enc("PNG", w=200, h=200)[:300])


def test_too_large_file_rejected(monkeypatch):
    import src.restoration_service as rs
    monkeypatch.setattr(rs, "MAX_FILE_MB", 0)
    with pytest.raises(ImageValidationError, match="larger"):
        rs.validate_upload("a.png", _enc("PNG"))


# ---- image operations
def test_fit_image_keeps_aspect():
    img = np.zeros((300, 600, 3), np.uint8)
    out, resized = fit_image(img, 150)
    assert resized and out.shape == (75, 150, 3)
    same, resized = fit_image(img, 1000)
    assert not resized and same is img


def test_gray_world_removes_cast():
    img = np.zeros((20, 20, 3), np.uint8)
    img[...] = (200, 150, 100)  # strong cast
    out = gray_world_balance(img)
    m = out.reshape(-1, 3).mean(0)
    assert np.ptp(m) < np.ptp(img.reshape(-1, 3).mean(0))


def test_classical_mask_finds_a_scratch_and_is_capped():
    img = np.full((128, 128, 3), 90, np.uint8)
    img[:, 60] = 250  # thin bright scratch
    mask = classical_damage_mask(img, 0.9)
    assert mask[:, 59:62].mean() > 0.5
    noisy = np.random.default_rng(1).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    assert classical_damage_mask(noisy, 1.0).mean() <= 0.25


def test_encode_roundtrip():
    img = np.random.default_rng(2).integers(0, 256, (32, 40, 3), dtype=np.uint8)
    assert (np.asarray(Image.open(io.BytesIO(encode_image(img, "PNG")))) == img).all()
    jpg = np.asarray(Image.open(io.BytesIO(encode_image(img, "JPEG", 95))))
    assert jpg.shape == img.shape


# ---- pipeline
@pytest.fixture(scope="module")
def svc():
    return RestorationService(device="cpu")


def _photo(h=96, w=128):
    rng = np.random.default_rng(3)
    base = np.linspace(40, 200, w, dtype=np.float32)[None, :, None].repeat(h, 0).repeat(3, 2)
    img = np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8)
    img[:, 40] = 255
    return img


@pytest.mark.parametrize("engine", ["classical", "enhance_only"])
def test_non_ai_engines_keep_size(svc, engine):
    img = _photo()
    res = svc.restore(img, RestoreOptions(engine=engine))
    assert res.restored.shape == img.shape and res.restored.dtype == np.uint8
    assert res.steps


def test_strength_zero_returns_original(svc):
    img = _photo()
    res = svc.restore(img, RestoreOptions(engine="classical", strength=0.0))
    assert np.abs(res.restored.astype(int) - res.original.astype(int)).max() <= 1


def test_large_image_is_downscaled_and_can_be_enlarged_back(svc):
    img = np.zeros((300, 400, 3), np.uint8) + 100
    res = svc.restore(img, RestoreOptions(engine="enhance_only", max_side=200, remove_damage=False))
    assert max(res.restored.shape[:2]) == 200 and any("Resized" in n for n in res.notes)
    res = svc.restore(img, RestoreOptions(engine="enhance_only", max_side=200, remove_damage=False, upscale_back=True),
                      original_size=(400, 300))
    assert res.restored.shape == (300, 400, 3)


def test_unknown_engine_and_missing_models_raise(svc):
    with pytest.raises(RestorationError):
        svc.restore(_photo(), RestoreOptions(engine="nope"))
    status = svc.engine_status()
    missing = [k for k, v in status.items() if not v["available"]]
    for k in missing:
        with pytest.raises(RestorationError, match="missing"):
            svc.restore(_photo(), RestoreOptions(engine=k))


@pytest.mark.skipif(not all(ckpt_path(n, CFG).with_suffix(".pth").exists() for n in ("vae1", "vae2", "map_full", "map_local", "pix2pix", "scratch_unet")),
                    reason="trained checkpoints not present")
@pytest.mark.parametrize("engine", ["ours_full", "ours_local", "ours_nofuse", "pix2pix"])
def test_ai_engines_odd_size(engine):
    import torch
    svc_ai = RestorationService(device="cuda" if torch.cuda.is_available() else "cpu")
    img = np.random.default_rng(4).integers(0, 256, (203, 301, 3), dtype=np.uint8)
    res = svc_ai.restore(img, RestoreOptions(engine=engine))
    assert res.restored.shape == (203, 301, 3)


# ---- logging behaviour
def test_rejected_upload_is_logged_without_the_file_name(caplog):
    import logging
    caplog.set_level(logging.INFO, logger="src.restoration_service")
    with pytest.raises(ImageValidationError):
        validate_upload("private_family_photo.png", b"junk bytes")
    assert any(r.levelname == "WARNING" and "Upload rejected" in r.getMessage() for r in caplog.records)
    assert "private_family_photo" not in caplog.text


def test_accepted_upload_and_restore_are_logged(svc, caplog):
    import logging
    caplog.set_level(logging.INFO, logger="src.restoration_service")
    validate_upload("holiday.png", _enc("PNG"))
    svc.restore(_photo(), RestoreOptions(engine="enhance_only"))
    text = caplog.text
    assert "Upload accepted: format=PNG size=64x48" in text and "holiday" not in text
    assert "Restore started: engine=enhance_only" in text and "Restore finished" in text


def test_failed_restore_logs_error_and_keeps_exception(svc, caplog):
    import logging
    caplog.set_level(logging.ERROR, logger="src.restoration_service")
    with pytest.raises(RestorationError):
        svc.restore(_photo(), RestoreOptions(engine="nope"))
    assert any(r.levelname == "ERROR" and "Unknown restoration engine" in r.getMessage() for r in caplog.records)
