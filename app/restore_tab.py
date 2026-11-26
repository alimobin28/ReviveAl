"""The "Old Photo Restoration" tab: single photo, engine comparison, batch and session history."""
import hashlib
import logging
import time
from dataclasses import asdict, replace

import streamlit as st

from app.common import ROOT, collect_options, download_row, get_service, guarded, show_error, signature, usable_engines
from app.components import comparison_viewer, mask_editor, url_bytes
from src.restoration_service import (ENGINES, HISTORY_LIMIT, MAX_BATCH_FILES, MAX_FILE_MB, MAX_SIDE_AI,
                                     ImageValidationError, RestorationError, add_history, decode_mask, mask_overlay,
                                     shared_max_side, thumbnail, transform_image, validate_upload, working_image)

logger = logging.getLogger("app.frontend")
MODES = ["Single photo", "Compare engines", "Batch", "History"]


def list_samples():
    out = {}
    for label, folder, pat in (("Stand-in old photo (synthetic)", ROOT / "datasets" / "real_standin" / "test", "*.jpg"),
                               ("Synthetic damage test image", ROOT / "datasets" / "div2k_test" / "x", "*.png")):
        if folder.exists():
            for p in sorted(folder.glob(pat))[:12]:
                out[f"{label}: {p.stem}"] = p
    return out


def _decode(name: str, data: bytes, source: str):
    """Decode once per photo. The picture is kept in this browser session only, not in a server-wide cache."""
    key = hashlib.md5(data).hexdigest()
    cached = st.session_state.get("decoded")
    if not cached or cached["key"] != key:
        img, info = validate_upload(name, data)
        cached = st.session_state["decoded"] = dict(key=key, img=img, info=info)
        logger.info("User action: input selected via %s (%s, %dx%d)", source, info["format"], info["width"], info["height"])
    return cached


def photo_input():
    c1, c2 = st.columns([3, 2])
    up = c1.file_uploader("Upload a photo (JPG, JFIF, PNG, WEBP, BMP, TIFF, GIF, AVIF ...)", key="photo",
                          help=f"Up to {MAX_FILE_MB} MB. Recognised by content, not by name. Animations use the first frame.")
    samples = list_samples()
    sample = c2.selectbox("Or try a sample", ["None"] + list(samples), disabled=not samples, key="sample",
                          help="Samples are synthetic. They imitate old photos and are not real ones.")
    try:
        if up is not None:
            name, cached = up.name, _decode(up.name, up.getvalue(), "upload")
        elif sample != "None":
            name = samples[sample].name
            cached = _decode(name, samples[sample].read_bytes(), "sample")
        else:
            st.info("Upload a photo or pick a sample to begin.")
            return None
    except ImageValidationError as exc:
        show_error(str(exc))
        return None
    return dict(name=name, key=cached["key"], original=cached["img"], info=cached["info"])


def _clear_crop():
    st.session_state.update(rot=0, flip_h=False, flip_v=False, keep_x=(0, 100), keep_y=(0, 100))


def _reset_crop():
    _clear_crop()
    logger.info("User action: crop and rotation reset")


def crop_section(inp: dict) -> bool:
    """Adds inp["img"] (transformed photo) and inp["geometry"]. Returns False if the crop is unusable."""
    s = st.session_state
    if s.get("crop_for") != inp["key"]:  # a new photo starts uncropped
        _clear_crop()
        s["crop_for"] = inp["key"]
    with st.expander("Crop and rotate"):
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.radio("Rotate clockwise", [0, 90, 180, 270], key="rot", horizontal=True, format_func=lambda v: f"{v}°")
        c2.checkbox("Flip left-right", key="flip_h")
        c3.checkbox("Flip top-bottom", key="flip_v")
        st.slider("Keep horizontal range (% of width)", 0, 100, key="keep_x")
        st.slider("Keep vertical range (% of height)", 0, 100, key="keep_y")
        st.button("Reset crop and rotation", on_click=_reset_crop)
        inp["geometry"] = [s["rot"], s["flip_h"], s["flip_v"], list(s["keep_x"]), list(s["keep_y"])]
        try:
            inp["img"] = transform_image(inp["original"], s["rot"] // 90, s["flip_h"], s["flip_v"],
                                         tuple(s["keep_x"]), tuple(s["keep_y"]))
        except ImageValidationError as exc:
            show_error(str(exc), "Widen the crop ranges.")
            return False
        if inp["geometry"] != [0, False, False, [0, 100], [0, 100]]:
            st.image(inp["img"], caption="Photo that will be restored", width=320)
    return True


def resolution_note(img, opts, ai: bool):
    work, resized = working_image(img, opts)
    text = (f"Photo: {img.shape[1]} x {img.shape[0]} px. "
            f"**Processing resolution: {work.shape[1]} x {work.shape[0]} px.**")
    if ai and max(img.shape[:2]) > MAX_SIDE_AI:
        st.warning(f"{text} AI engines process at most {MAX_SIDE_AI} px on the long side, so fine detail is reduced.")
    elif resized:
        st.info(f"{text} The photo is shrunk to the working size.")
    else:
        st.caption(text)


def _discard_mask():
    st.session_state["mask_rev"] = st.session_state.get("mask_rev", 0) + 1
    st.session_state.pop("mask_edit", None)
    logger.info("User action: mask edits discarded")


def mask_section(inp: dict, opts):
    """Returns the hand-edited mask for this photo and detector run, or None (= automatic mask)."""
    if not opts.remove_damage or opts.engine == "enhance_only":
        st.caption("Mask editing is off: damage removal is disabled or the engine does not use a mask.")
        return None
    if not st.toggle("Edit the damage mask by hand", key="edit_mask",
                     help="Add or erase the red damaged areas before restoring."):
        if "mask_edit" in st.session_state:
            st.caption("Your edited mask is kept but not used while editing is off.")
        return None
    svc = get_service()
    work, _ = working_image(inp["img"], opts)
    sig = signature(inp["key"], inp["geometry"], work.shape, opts.damage_source, opts.detector_threshold, opts.sensitivity)
    auto = st.session_state.get("auto_mask")
    if not auto or auto["sig"] != sig:
        try:
            with st.spinner("Detecting damage..."):
                mask, how = svc.damage_mask(work, opts)
        except Exception as exc:
            logger.exception("Damage detection for the editor failed")
            show_error(f"Damage detection failed ({type(exc).__name__}: {exc}).")
            return None
        auto = st.session_state["auto_mask"] = dict(sig=sig, mask=mask, how=how)
    edit = st.session_state.get("mask_edit")
    if edit and edit["sig"] != sig:
        st.warning("The photo, size or detector settings changed, so the earlier mask edits no longer apply.")
        edit = None
    key = f"mask_{sig}_{st.session_state.get('mask_rev', 0)}"
    st.caption(f"Detected with the {auto['how']}. Paint, then press **Apply mask**. "
               "Painting needs a mouse, pen or finger; keys B, E, [ ] and Ctrl+Z work once the editor has focus.")
    url = mask_editor(work, auto["mask"], edit["mask"] if edit else auto["mask"], f"{sig}:{key}", key)
    if url:
        try:
            edit = st.session_state["mask_edit"] = dict(sig=sig, mask=decode_mask(url_bytes(url), work.shape[:2]))
        except (ImageValidationError, ValueError) as exc:
            logger.warning("Edited mask rejected: %s", exc)
            show_error(str(exc), "Press 'Discard mask edits' and edit again.")
    if edit:
        st.success(f"Your mask will be used ({100 * edit['mask'].mean():.1f}% of pixels marked).")
        st.button("Discard mask edits", on_click=_discard_mask)
        return edit["mask"]
    return None


def _remember(entry: dict):
    st.session_state["history_seq"] = st.session_state.get("history_seq", 0) + 1
    entry.update(id=st.session_state["history_seq"], when=time.strftime("%H:%M:%S"),
                 thumb=thumbnail(entry["result"].restored))
    st.session_state["history"] = add_history(st.session_state.get("history", []), entry)


def show_result(entry: dict, key: str):
    res = entry["result"]
    st.caption(f"{ENGINES[entry['options']['engine']]['label']} | {res.seconds:.1f} s | "
               f"{res.restored.shape[1]} x {res.restored.shape[0]} px")
    for note in res.notes:
        st.info(note)
    views = st.tabs(["Slider and zoom", "Side by side", "Restored only", "Damage mask"])
    with views[0]:
        comparison_viewer(res.original, res.restored, key=f"{key}_viewer")
    with views[1]:
        a, b = st.columns(2)
        a.image(res.original, caption="Before", width="stretch")
        b.image(res.restored, caption="After", width="stretch")
    with views[2]:
        st.image(res.restored, width="stretch")
    with views[3]:
        if res.mask is None:
            st.write("No damage mask was used for these settings.")
        else:
            before = res.original
            if before.shape[:2] != res.mask.shape:  # the result was enlarged after processing
                before = thumbnail(before, max(res.mask.shape))
            if before.shape[:2] == res.mask.shape:
                st.image(mask_overlay(before, res.mask),
                         caption=f"Damage in red ({100 * res.mask.mean():.1f}% of pixels)", width="stretch")
            else:
                st.image(res.mask * 255, caption="Damage mask (white)", width="stretch")
    download_row(res.restored, entry["name"], key)
    with st.expander("What was done"):
        for step in res.steps:
            st.write("- " + step)


def single_mode(inp: dict):
    svc = get_service()
    opts = collect_options()
    resolution_note(inp["img"], opts, ENGINES[opts.engine]["ai"])
    with st.expander("Damage mask editor", expanded=st.session_state["edit_mask"]):
        mask = mask_section(inp, opts)
    sig = signature(inp["key"], inp["geometry"], asdict(opts),
                    None if mask is None else hashlib.md5(mask.tobytes()).hexdigest())
    if st.button("Restore photo", type="primary", width="stretch"):
        logger.info("User action: restore requested (edited_mask=%s)", mask is not None)
        bar = st.progress(0.0, text="Starting")
        try:
            h, w = inp["img"].shape[:2]
            res = svc.restore(inp["img"], opts, progress=lambda f, m: bar.progress(f, text=m), original_size=(w, h),
                              mask_override=mask)
            entry = dict(name=inp["name"], result=res, options=asdict(opts), sig=sig, photo=inp["key"])
            _remember(entry)
            st.session_state["current"] = entry
        except RestorationError as exc:
            st.session_state.pop("current", None)
            show_error(f"Restoration did not work. {exc}")
        except Exception as exc:
            st.session_state.pop("current", None)
            logger.exception("Unexpected error during restoration")
            show_error(f"Unexpected problem ({type(exc).__name__}).")
        finally:
            bar.empty()
    current = st.session_state.get("current")
    if current and current["photo"] == inp["key"]:
        if current["sig"] != sig:
            st.warning("The settings, crop or mask changed after this result was made. Press **Restore photo** to update it.")
        show_result(current, "single")
    else:
        h, w = inp["img"].shape[:2]
        st.image(inp["img"], caption="Original (not restored yet)", width=int(min(900, max(280, 620 * w / h))))


def compare_mode(inp: dict):
    svc = get_service()
    usable = usable_engines()
    st.session_state.setdefault("cmp_engines", [e for e in ("pix2pix", "ours_full", "classical") if e in usable])
    engines = st.multiselect("Engines to compare", usable, key="cmp_engines", format_func=lambda k: ENGINES[k]["label"])
    st.session_state.pop("cmp_notice", None)
    if len(engines) < 2:
        st.info("Select at least two engines.")
        return
    opts = collect_options()
    opts = replace(opts, max_side=shared_max_side(engines, opts), upscale_back=False,
                   engine=next((e for e in engines if e != "enhance_only"), engines[0]))
    st.caption("All engines get the same photo, the same processing size, the same damage mask and the same "
               "colour settings from the sidebar.")
    resolution_note(inp["img"], opts, any(ENGINES[e]["ai"] for e in engines))
    with st.expander("Shared damage mask editor", expanded=st.session_state["edit_mask"]):
        mask = mask_section(inp, opts)
    sig = signature(inp["key"], inp["geometry"], asdict(opts), sorted(engines),
                    None if mask is None else hashlib.md5(mask.tobytes()).hexdigest())
    if st.button("Compare engines", type="primary", width="stretch"):
        logger.info("User action: compare requested (%s)", ", ".join(engines))
        bar = st.progress(0.0, text="Starting")
        try:
            outcomes = svc.compare(inp["img"], engines, opts, mask=mask, progress=lambda f, m: bar.progress(f, text=m))
            st.session_state["comparison"] = dict(sig=sig, photo=inp["key"], name=inp["name"], outcomes=outcomes,
                                                  options=asdict(opts))
        except Exception as exc:
            logger.exception("Comparison failed")
            show_error(f"Comparison did not work ({type(exc).__name__}: {exc}).")
        finally:
            bar.empty()
    data = st.session_state.get("comparison")
    if not data or data["photo"] != inp["key"]:
        return
    if data["sig"] != sig:
        st.warning("Settings, engines, crop or mask changed after this comparison. Run it again to update.")
    items = list(data["outcomes"].items())
    for row in range(0, len(items), 3):
        for col, (engine, out) in zip(st.columns(3), items[row:row + 3]):
            with col:
                if "result" in out:
                    st.image(out["result"].restored, caption=f"{ENGINES[engine]['label']} | {out['result'].seconds:.2f} s",
                             width="stretch")
                else:
                    show_error(f"{ENGINES[engine]['label']}: {out['error']}")
    done = [e for e, out in items if "result" in out]
    if done:
        st.caption("Times include loading a model the first time it is used.")
        chosen = st.selectbox("Result to inspect in the comparison viewer", done,
                              format_func=lambda k: ENGINES[k]["label"], key="cmp_chosen")
        res = data["outcomes"][chosen]["result"]
        comparison_viewer(res.original, res.restored, key="cmp_viewer")
        download_row(res.restored, data["name"], "compare")


def batch_mode():
    svc = get_service()
    opts = collect_options()
    st.caption(f"Up to {MAX_BATCH_FILES} photos, {MAX_FILE_MB} MB each. Every photo uses the sidebar settings and the "
               "automatic damage mask. Crop and hand-edited masks apply to single photos only.")
    files = st.file_uploader("Upload several photos", accept_multiple_files=True, key="batch_files")
    fmt = st.radio("Output format", ["PNG", "JPEG"], key="batch_format", horizontal=True)
    if len(files or []) > MAX_BATCH_FILES:
        show_error(f"{len(files)} files selected; the limit is {MAX_BATCH_FILES}.", "Remove some files.")
        return
    if st.button("Restore all", type="primary", width="stretch", disabled=not files):
        logger.info("User action: batch requested (%d files)", len(files))
        bar = st.progress(0.0, text="Starting")
        try:
            archive, report = svc.restore_batch([(f.name, f.getvalue()) for f in files], opts, fmt=fmt,
                                                progress=lambda f, m: bar.progress(f, text=m))
            st.session_state["batch"] = dict(zip=archive, report=report)
        except RestorationError as exc:
            show_error(str(exc))
        finally:
            bar.empty()
    batch = st.session_state.get("batch")
    if batch:
        ok = sum(r["status"] == "restored" for r in batch["report"])
        st.success(f"{ok} restored, {len(batch['report']) - ok} skipped.")
        st.dataframe(batch["report"], width="stretch", hide_index=True)
        if batch["zip"]:
            st.download_button("Download all as ZIP", batch["zip"], file_name="photorevive_batch.zip",
                               mime="application/zip", type="primary", width="stretch",
                               on_click=lambda: logger.info("User action: batch ZIP downloaded"))


def _open_history(entry_id: int):
    st.session_state["history_open"] = entry_id
    logger.info("User action: history entry opened")


def _clear_history():
    for k in ("history", "history_open", "current", "comparison", "batch", "decoded", "auto_mask", "mask_edit"):
        st.session_state.pop(k, None)
    logger.info("User action: session images cleared")


def history_mode():
    history = st.session_state.get("history", [])
    st.caption(f"The last {HISTORY_LIMIT} single-photo results, kept only in this browser session's memory. "
               "They disappear when the page is reloaded.")
    st.button("Clear history and stored images", on_click=_clear_history)
    if not history:
        st.info("No results yet.")
        return
    for row in range(0, len(history), 4):
        for col, entry in zip(st.columns(4), history[row:row + 4]):
            with col:
                st.image(entry["thumb"], caption=f"#{entry['id']} at {entry['when']}")
                st.caption(ENGINES[entry["options"]["engine"]]["label"])
                st.button("Open", key=f"open_{entry['id']}", on_click=_open_history, args=(entry["id"],), width="stretch")
    opened = next((e for e in history if e["id"] == st.session_state.get("history_open")), None)
    if opened:
        st.markdown(f"#### Result #{opened['id']}")
        with st.expander("Settings used"):
            st.json(opened["options"])
        show_result(opened, f"history_{opened['id']}")


def render():
    mode = st.radio("Mode", MODES, key="mode", horizontal=True, label_visibility="collapsed")
    if mode == "Batch":
        guarded(batch_mode, "batch restoration")
    elif mode == "History":
        guarded(history_mode, "history")
    else:
        def body():
            inp = photo_input()
            if inp and crop_section(inp):
                (single_mode if mode == "Single photo" else compare_mode)(inp)
        guarded(body, "photo restoration")
