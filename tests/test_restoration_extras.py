"""Tests for the web app's non-UI logic: crop/rotate, edited masks, compare, batch, files, settings, history."""
import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

import src.restoration_service as rs
from src.restoration_service import (ENGINES, HISTORY_LIMIT, ImageValidationError, RestorationError, RestorationService,
                                     RestoreOptions, add_history, decode_mask, error_advice, export_settings,
                                     import_settings, make_zip, safe_stem, shared_max_side, thumbnail, transform_image,
                                     unique_names, working_image)
from src.train.common import ckpt_path
from src.utils import load_config


@pytest.fixture(scope="module")
def svc():
    return RestorationService(device="cpu")


def photo(h=80, w=120, seed=0):
    img = np.random.default_rng(seed).integers(60, 180, (h, w, 3), dtype=np.uint8)
    img[:, w // 3] = 255
    return img


def png(img):
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


# ---- geometry
def test_rotate_clockwise_and_flip():
    img = np.zeros((40, 60, 3), np.uint8)
    img[0, 0] = 255  # top-left marker
    r = transform_image(img, 1)
    assert r.shape == (60, 40, 3) and r[0, -1, 0] == 255  # clockwise: top-left goes to top-right
    assert transform_image(img, 0, flip_h=True)[0, -1, 0] == 255
    assert transform_image(img, 0, flip_v=True)[-1, 0, 0] == 255
    assert np.array_equal(transform_image(img, 4), img)


def test_crop_percent_and_limits():
    img = photo(100, 200)
    out = transform_image(img, keep_x=(25, 75), keep_y=(0, 50))
    assert out.shape == (50, 100, 3) and np.array_equal(out, img[:50, 50:150])
    for bad in ((50, 50), (80, 20), (-1, 50), (0, 101)):
        with pytest.raises(ImageValidationError):
            transform_image(img, keep_x=bad)
    with pytest.raises(ImageValidationError, match="smaller"):
        transform_image(img, keep_x=(0, 5))


def test_working_size_caps():
    img = np.zeros((1000, 2000, 3), np.uint8)
    ai, resized = working_image(img, RestoreOptions(engine="pix2pix", max_side=1600))
    assert resized and max(ai.shape[:2]) == 512
    assert max(working_image(img, RestoreOptions(engine="classical", max_side=1600))[0].shape[:2]) == 1600
    assert shared_max_side(["classical", "ours_full"], RestoreOptions(max_side=1600)) == 512
    assert shared_max_side(["classical", "enhance_only"], RestoreOptions(max_side=1024)) == 1024


# ---- masks
def test_decode_mask_validates_everything():
    m = np.zeros((30, 40), np.uint8)
    m[5:10] = 255
    out = decode_mask(png(m), (30, 40))
    assert out.dtype == np.uint8 and set(np.unique(out)) == {0, 1} and out[7, 3] == 1 and out[20, 3] == 0
    jpg = io.BytesIO()
    Image.fromarray(m).save(jpg, "JPEG")
    for data, shape in ((png(m), (31, 40)), (jpg.getvalue(), (30, 40)), (b"junk", (30, 40)), (b"", (30, 40))):
        with pytest.raises(ImageValidationError):
            decode_mask(data, shape)


def test_edited_mask_is_the_one_used(svc):
    img = photo()
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[10:30, 60:90] = 1
    res = svc.restore(img, RestoreOptions(engine="classical", denoise=0, white_balance=False, contrast=0, sharpen=0),
                      mask_override=mask)
    assert np.array_equal(res.mask, mask) and any("edited by you" in s for s in res.steps)
    changed = (res.restored != img).any(axis=2)
    assert changed[mask == 1].any() and not changed[mask == 0].any()  # only the marked pixels were touched


def test_wrong_size_mask_is_refused(svc):
    with pytest.raises(RestorationError, match="does not match"):
        svc.restore(photo(), RestoreOptions(engine="classical"), mask_override=np.zeros((10, 10), np.uint8))


def test_empty_edited_mask_changes_nothing(svc):
    img = photo()
    res = svc.restore(img, RestoreOptions(engine="classical", denoise=0, white_balance=False, contrast=0, sharpen=0),
                      mask_override=np.zeros(img.shape[:2], np.uint8))
    assert np.array_equal(res.restored, img)


# ---- compare
def test_compare_shares_size_and_mask(svc):
    img = photo(300, 400)
    out = svc.compare(img, ["classical", "enhance_only"], RestoreOptions(max_side=256, denoise=0))
    shapes = {o["result"].restored.shape for o in out.values()}
    assert list(out) == ["classical", "enhance_only"] and shapes == {(192, 256, 3)}


def test_compare_keeps_going_after_one_failure(svc):
    out = svc.compare(photo(), ["nope", "enhance_only"] if "nope" in ENGINES else ["classical", "enhance_only"],
                      RestoreOptions())
    assert all("result" in o for o in out.values())
    real = svc.restore

    def flaky(img, opts, *a, **k):
        if opts.engine == "classical":
            raise RestorationError("boom")
        return real(img, opts, *a, **k)

    svc.restore = flaky
    try:
        out = svc.compare(photo(), ["classical", "enhance_only"], RestoreOptions())
    finally:
        del svc.restore
    assert out["classical"] == {"error": "boom"} and "result" in out["enhance_only"]


# ---- batch and files
def test_safe_and_unique_names():
    assert safe_stem("../../etc/pass wd?.png") == "pass_wd"
    assert safe_stem("..\\..\\x.jpg") == "x"
    assert safe_stem("???.png") == "photo"
    assert len(safe_stem("a" * 300 + ".png")) == 60
    names = unique_names(["a.png", "A.jpg", "dir/a.bmp", "b.png"], "JPEG")
    assert names == ["a_restored.jpg", "A_restored_2.jpg", "a_restored_3.jpg", "b_restored.jpg"]
    assert len({n.lower() for n in names}) == 4


def test_batch_skips_bad_files_and_zips_the_rest(svc):
    files = [("same.png", png(photo())), ("broken.jpg", b"junk"), ("same.png", png(photo(seed=1))), ("empty.png", b"")]
    archive, report = svc.restore_batch(files, RestoreOptions(engine="enhance_only"))
    assert [r["status"] for r in report] == ["restored", "skipped", "restored", "skipped"]
    assert all(r["detail"] for r in report)
    names = zipfile.ZipFile(io.BytesIO(archive)).namelist()
    assert names == ["same_restored.png", "same_restored_2.png"]


def test_batch_with_nothing_usable_and_limit(svc):
    archive, report = svc.restore_batch([("x.png", b"junk")], RestoreOptions(engine="enhance_only"))
    assert archive is None and report[0]["status"] == "skipped"
    with pytest.raises(RestorationError, match="At most"):
        svc.restore_batch([("a.png", b"1")] * (rs.MAX_BATCH_FILES + 1), RestoreOptions())


def test_batch_survives_unexpected_errors(svc, monkeypatch):
    calls = []

    def explode(*a, **k):
        calls.append(1)
        raise MemoryError()

    monkeypatch.setattr(svc, "restore", explode)
    archive, report = svc.restore_batch([("a.png", png(photo())), ("b.png", png(photo()))], RestoreOptions())
    assert archive is None and len(calls) == 2 and "MemoryError" in report[1]["detail"]


def test_make_zip_roundtrip():
    z = zipfile.ZipFile(io.BytesIO(make_zip([("a.txt", b"1"), ("b.txt", b"2")])))
    assert z.read("b.txt") == b"2"


# ---- settings
def test_settings_roundtrip():
    opts = RestoreOptions(engine="pix2pix", brightness=-7, strength=0.55, max_side=768, remove_damage=False)
    assert import_settings(export_settings(opts).encode()) == opts


def _doc(**settings):
    return json.dumps({"app": "photorevive", "version": 1, "settings": settings}).encode()


def test_partial_settings_use_defaults():
    assert import_settings(_doc(denoise=1)).denoise == 1.0


@pytest.mark.parametrize("data", [
    b"not json", b"\xff\xfe", b"[]", b"{}", json.dumps({"app": "other", "version": 1, "settings": {}}).encode(),
    json.dumps({"app": "photorevive", "version": 2, "settings": {}}).encode(),
    _doc(unknown=1), _doc(engine="rm -rf"), _doc(engine=3), _doc(remove_damage=1), _doc(remove_damage="yes"),
    _doc(brightness=True), _doc(brightness=51), _doc(brightness=1.5), _doc(denoise=-0.1), _doc(denoise="0.5"),
    _doc(strength=None), _doc(max_side=500), _doc(max_side=4000), _doc(saturation=float("nan")),
    _doc(damage_source="cloud"), b" " * (rs.MAX_SETTINGS_BYTES + 1), b"[" * 20000,
], ids=lambda d: f"payload-{len(d)}-bytes")
def test_bad_settings_are_rejected(data):
    with pytest.raises(ImageValidationError, match="rejected"):
        import_settings(data)


# ---- history, errors
def test_history_is_newest_first_and_bounded():
    h = []
    for i in range(HISTORY_LIMIT + 5):
        h = add_history(h, {"id": i})
    assert len(h) == HISTORY_LIMIT and h[0]["id"] == HISTORY_LIMIT + 4
    assert thumbnail(photo(400, 800)).shape == (80, 160, 3)


@pytest.mark.parametrize("message,word", [("Out of memory.", "working size"), ("Model files missing: x", "checkpoints"),
                                          ("The image is too large", "Resize"), ("not an image file", "PNG"),
                                          ("something odd", "log")])
def test_error_advice(message, word):
    assert word.lower() in error_advice(message).lower()


def test_mask_data_url_is_checked():
    from app.components import data_url, url_bytes
    url = data_url(np.zeros((8, 8), np.uint8), ".png")
    assert url_bytes(url)[:4] == b"\x89PNG"
    for bad in ("data:text/html;base64,AAAA", "http://x/y.png", None, "data:image/png;base64,@@@",
                "data:image/png;base64," + "A" * 13_000_000):
        with pytest.raises(ValueError):
            url_bytes(bad)


CFG = load_config()


@pytest.mark.skipif(not all(ckpt_path(n, CFG).with_suffix(".pth").exists()
                            for n in ("vae1", "vae2", "map_full", "map_local")), reason="checkpoints not present")
def test_vaes_are_loaded_once_and_outputs_match_the_plain_loader():
    from src.infer import load_pipeline
    s = RestorationService(device="cpu")
    first, second = s._load_latent("map_full"), s._load_latent("map_local")
    assert first[0] is second[0] and first[2] is second[2] and first[1] is not second[1]
    ref = load_pipeline(s.cfg, "map_local", dev="cpu")[1].state_dict()
    assert all((second[1].state_dict()[k] == v).all() for k, v in ref.items())
