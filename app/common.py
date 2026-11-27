"""Shared UI state: cached service, settings sidebar, presets, error display, downloads."""
import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path

import streamlit as st

from src.restoration_service import (ENGINES, MAX_SETTINGS_BYTES, MAX_SIDE_AI, ImageValidationError, RestorationService,
                                     RestoreOptions, encode_image, error_advice, export_settings, import_settings,
                                     safe_stem)

logger = logging.getLogger("app.frontend")
ROOT = Path(__file__).resolve().parent.parent
DEFAULTS = RestoreOptions()

# widget key -> RestoreOptions field
FIELDS = {"engine": "engine", "remove_damage": "remove_damage", "damage_source": "damage_source",
          "det_thr": "detector_threshold", "sens": "sensitivity", "denoise": "denoise", "wb": "white_balance",
          "contrast": "contrast", "brightness": "brightness", "saturation": "saturation", "sharpen": "sharpen",
          "strength": "strength", "max_side": "max_side", "upscale_back": "upscale_back"}

PRESETS = {
    "Auto: scratches, fading and colour (AI)": (
        "Latent model with scratch removal and mild colour correction. May recolour and smooth faces.",
        dict(engine="ours_full", remove_damage=True, damage_source="auto", denoise=0.3, wb=True, contrast=0.2,
             brightness=0, saturation=1.0, sharpen=0.15, strength=1.0)),
    "Gentle clean-up (keeps more of the original)": (
        "Pix2Pix, blended 75% with your photo so more of the original detail stays.",
        dict(engine="pix2pix", remove_damage=True, damage_source="auto", denoise=0.2, wb=False, contrast=0.2,
             brightness=0, saturation=1.0, sharpen=0.2, strength=0.75)),
    "Scratch and dust removal only": (
        "No AI restoration: finds thin marks and fills them in. Colours are left alone.",
        dict(engine="classical", remove_damage=True, damage_source="auto", denoise=0.2, wb=False, contrast=0.0,
             brightness=0, saturation=1.0, sharpen=0.0, strength=1.0)),
    "Fade and colour restore (no inpainting)": (
        "Only colour cast, contrast, saturation and sharpening. Nothing is painted over.",
        dict(engine="enhance_only", remove_damage=False, damage_source="auto", denoise=0.2, wb=True, contrast=0.5,
             brightness=5, saturation=1.25, sharpen=0.4, strength=1.0)),
    "Custom": ("Your own settings.", None),
}
# widgets that are not drawn in every mode and must keep their value across modes
PERSIST = ("rot", "flip_h", "flip_v", "keep_x", "keep_y", "edit_mask", "cmp_engines", "mode")


@st.cache_resource(show_spinner="Starting restoration engine...")
def get_service() -> RestorationService:
    svc = RestorationService()
    for key, v in svc.engine_status().items():
        if not v["available"]:
            logger.warning("Engine %s unavailable, missing: %s", key, ", ".join(v["missing"]))
    return svc


def init_state():
    values = {k: getattr(DEFAULTS, f) for k, f in FIELDS.items()}
    values.update(preset=list(PRESETS)[0], dl_format="PNG", jpeg_quality=95, rot=0, flip_h=False, flip_v=False,
                  keep_x=(0, 100), keep_y=(0, 100), edit_mask=False, mode="Single photo")
    for k, v in values.items():
        st.session_state.setdefault(k, v)
    for k in PERSIST:  # re-assigning keeps Streamlit from dropping the state of a hidden widget
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]


def collect_options() -> RestoreOptions:
    return RestoreOptions(**{f: st.session_state[k] for k, f in FIELDS.items()})


def show_error(message: str, advice: str = None):
    st.error(f"{message}\n\n**What to try:** {advice or error_advice(message)}")


def guarded(draw, what: str):
    """Run a page section; any unexpected failure is logged and explained, never shown as a traceback."""
    try:
        draw()
    except Exception as exc:
        logger.exception("Unexpected error while drawing %s", what)
        show_error(f"Something went wrong in {what} ({type(exc).__name__}).",
                   "Reload the page. If it repeats, see logs/app.errors.log.")


def usable_engines() -> list:
    return [k for k, v in get_service().engine_status().items() if v["available"]]


def _fallback_if_unavailable():
    if st.session_state["engine"] not in usable_engines():
        st.session_state["engine"] = "classical" if st.session_state["remove_damage"] else "enhance_only"
        logger.warning("Requested engine unavailable; fell back to %s", st.session_state["engine"])


def _apply_preset():
    logger.info("User action: preset selected: %s", st.session_state["preset"])
    values = PRESETS[st.session_state["preset"]][1]
    if values:
        for k, v in values.items():
            st.session_state[k] = v
        _fallback_if_unavailable()


def _reset_settings():
    logger.info("User action: settings reset to defaults")
    st.session_state["preset"] = list(PRESETS)[0]
    _apply_preset()
    for k in ("det_thr", "sens", "max_side", "upscale_back"):
        st.session_state[k] = getattr(DEFAULTS, FIELDS[k])


def _mark_custom():
    st.session_state["preset"] = "Custom"


def _import_clicked():
    f = st.session_state.get("settings_file")
    if f is None:
        return
    try:
        opts = import_settings(f.getvalue()[:MAX_SETTINGS_BYTES + 1])
    except ImageValidationError as exc:
        st.session_state["import_message"] = ("error", str(exc))
        return
    for k, field in FIELDS.items():
        st.session_state[k] = asdict(opts)[field]
    st.session_state["preset"] = "Custom"
    wanted = st.session_state["engine"]
    _fallback_if_unavailable()
    note = "" if wanted == st.session_state["engine"] else " The saved engine is not available here, so another one is selected."
    st.session_state["import_message"] = ("success", "Settings applied." + note)
    logger.info("User action: settings imported")


def settings_sidebar():
    svc = get_service()
    status = svc.engine_status()
    usable = usable_engines()
    if st.session_state["engine"] not in usable:
        st.session_state["engine"] = usable[0]
    s = st.session_state
    with st.sidebar:
        st.markdown("### Restoration settings")
        st.selectbox("Preset", list(PRESETS), key="preset", on_change=_apply_preset,
                     help="A preset fills in the settings below. Changing any setting switches to Custom.")
        st.caption(PRESETS[s["preset"]][0])
        st.selectbox("Restoration engine", usable, key="engine", format_func=lambda k: status[k]["label"],
                     on_change=_mark_custom, help="Which method does the restoring. Pix2Pix scored best on our synthetic tests.")
        if ENGINES[s["engine"]]["ai"]:
            st.caption(f"AI engines process at most {MAX_SIDE_AI} px on the long side.")
        st.slider("Restoration strength", 0.0, 1.0, key="strength", step=0.05, on_change=_mark_custom,
                  help="How much of the restored picture replaces your photo. Lower keeps more of the original faces.")
        with st.expander("Damage removal"):
            st.checkbox("Remove scratches, dust and marks", key="remove_damage", on_change=_mark_custom,
                        help="Finds damaged pixels and fills them in.")
            off = not s["remove_damage"]
            st.selectbox("Damage detector", ["auto", "classical"], key="damage_source", disabled=off, on_change=_mark_custom,
                         format_func=lambda v: "Automatic (AI if available)" if v == "auto" else "OpenCV only",
                         help="The AI detector learned thin scratches and holes. OpenCV looks for thin bright or dark lines.")
            st.slider("AI detector threshold", 0.05, 0.95, key="det_thr", step=0.05, disabled=off,
                      help="Lower marks more as damage, with more false alarms. 0.3 was best on our synthetic test set.")
            st.slider("OpenCV sensitivity", 0.0, 1.0, key="sens", step=0.05, disabled=off,
                      help="Higher marks more thin lines. Used only by the OpenCV detector.")
            st.slider("Noise and grain removal", 0.0, 1.0, key="denoise", step=0.05, on_change=_mark_custom,
                      help="Smooths grain. High values also soften fine detail.")
        with st.expander("Colour and quality"):
            st.checkbox("Correct colour cast", key="wb", on_change=_mark_custom,
                        help="Reduces an overall yellow or sepia tint.")
            st.slider("Contrast recovery", 0.0, 1.0, key="contrast", step=0.05, on_change=_mark_custom,
                      help="Brings back local contrast in washed-out areas.")
            st.slider("Brightness", -50, 50, key="brightness", on_change=_mark_custom, help="Lighter or darker.")
            st.slider("Colour saturation", 0.5, 2.0, key="saturation", step=0.05, on_change=_mark_custom,
                      help="Above 1.0 strengthens faded colours.")
            st.slider("Sharpen", 0.0, 1.0, key="sharpen", step=0.05, on_change=_mark_custom,
                      help="Crisper edges. High values also sharpen grain.")
        with st.expander("Output"):
            st.slider("Working size (long side, px)", 256, 1600, key="max_side", step=64,
                      help="Larger photos are shrunk to this before processing.")
            st.checkbox("Enlarge result back to the input size", key="upscale_back",
                        help="Bicubic enlargement. It adds no real detail.")
        st.button("Reset settings", on_click=_reset_settings, width="stretch")
        with st.expander("Export or import settings"):
            st.download_button("Export settings (JSON)", export_settings(collect_options()),
                               file_name="photorevive_settings.json", mime="application/json", width="stretch",
                               on_click=lambda: logger.info("User action: settings exported"))
            st.file_uploader("Import a settings file", type=["json"], key="settings_file")
            st.button("Apply imported settings", on_click=_import_clicked,
                      disabled=s.get("settings_file") is None, width="stretch")
        message = s.pop("import_message", None)  # outside the expander: it closes on rerun and would hide this
        if message:
            getattr(st, message[0])(message[1])
        st.divider()
        st.write(f"Device: **{svc.device.upper()}**")
        if svc.device == "cpu":
            st.warning("No GPU found. AI engines work but are slower.")
        missing = {k: v for k, v in status.items() if not v["available"]}
        if missing:
            with st.expander("Unavailable engines"):
                for v in missing.values():
                    st.write(f"**{v['label']}**: missing {', '.join(v['missing'])} in `checkpoints/`")
        st.caption("Models were trained on synthetic damage only.")


def signature(*parts) -> str:
    return hashlib.md5(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def download_row(img, name: str, key: str):
    c1, c2, c3 = st.columns([1, 2, 2])
    fmt = c1.radio("Format", ["PNG", "JPEG"], key=f"{key}_format", horizontal=True)
    quality = c2.slider("JPEG quality", 70, 100, 95, key=f"{key}_quality", disabled=fmt != "JPEG")
    c3.download_button(f"Download {fmt}", data=encode_image(img, fmt, quality),
                       file_name=f"{safe_stem(name)}_restored.{'png' if fmt == 'PNG' else 'jpg'}",
                       mime="image/png" if fmt == "PNG" else "image/jpeg", width="stretch", type="primary",
                       key=f"{key}_button", on_click=lambda: logger.info("User action: download %s", fmt))
