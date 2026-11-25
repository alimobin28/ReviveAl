"""Old Photo Restoration: Streamlit frontend for the PhotoRevive project.

Run from the repository root:   streamlit run Streamlit_Frontend.py

All restoration logic lives in src/restoration_service.py (no UI code there) and uses the project's own
models from src/ where their checkpoints exist. This file only builds the interface. Other features can be
added as further tabs next to "Old Photo Restoration" in main() without touching this tab.
"""
import base64
import hashlib
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logging_config import log_startup, setup_logging  # noqa: E402
from src.restoration_service import (  # noqa: E402
    ENGINES, MAX_FILE_MB, ImageValidationError, RestoreOptions, RestorationError,
    RestorationService, encode_image, validate_upload)

st.set_page_config(page_title="PhotoRevive: Old Photo Restoration", layout="wide", page_icon=None)

logger = logging.getLogger("app.frontend")
DEFAULTS = RestoreOptions()

# Preset -> widget values. Keys match the widget keys used below.
PRESETS = {
    "Auto: scratches, fading and colour (AI)": dict(engine="ours_full", remove_damage=True, damage_source="auto", denoise=0.3,
                                                    wb=True, contrast=0.2, brightness=0, saturation=1.0, sharpen=0.15, strength=1.0),
    "Gentle clean-up (keeps more of the original)": dict(engine="pix2pix", remove_damage=True, damage_source="auto", denoise=0.2,
                                                         wb=False, contrast=0.2, brightness=0, saturation=1.0, sharpen=0.2, strength=0.75),
    "Scratch and dust removal only": dict(engine="classical", remove_damage=True, damage_source="auto", denoise=0.2,
                                          wb=False, contrast=0.0, brightness=0, saturation=1.0, sharpen=0.0, strength=1.0),
    "Fade and colour restore (no inpainting)": dict(engine="enhance_only", remove_damage=False, damage_source="auto", denoise=0.2,
                                                    wb=True, contrast=0.5, brightness=5, saturation=1.25, sharpen=0.4, strength=1.0),
    "Custom": None,
}

CSS = """
<style>
.pr-hero{padding:1.4rem 1.6rem;border-radius:16px;margin-bottom:1rem;
  background:linear-gradient(135deg,var(--primary-color,#ff4b4b) 0%,#6f42c1 100%);color:#fff}
.pr-hero h1{margin:0;font-size:1.9rem;color:#fff}
.pr-hero p{margin:.35rem 0 0;opacity:.92;font-size:1rem}
.pr-step{display:flex;align-items:center;gap:.6rem;margin:1.1rem 0 .4rem;font-weight:600;font-size:1.15rem}
.pr-step span{display:inline-flex;align-items:center;justify-content:center;width:1.7rem;height:1.7rem;border-radius:50%;
  background:var(--primary-color,#ff4b4b);color:#fff;font-size:.95rem}
.pr-card{padding:.7rem 1rem;border-radius:12px;background:var(--secondary-background-color,#f0f2f6);font-size:.92rem}
[data-testid="stImage"] img{border-radius:10px}
.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600}
</style>
"""


# ------------------------------------------------------------------ cached resources
@st.cache_resource(show_spinner=False)
def init_logging() -> bool:
    setup_logging("app")
    log_startup(logger, "Streamlit frontend")
    return True


@st.cache_resource(show_spinner="Starting restoration engine...")
def get_service() -> RestorationService:
    svc = RestorationService()
    for key, v in svc.engine_status().items():
        if not v["available"]:
            logger.warning("Engine %s unavailable, missing: %s", key, ", ".join(v["missing"]))
    return svc


@st.cache_data(show_spinner=False, max_entries=8)
def decode_upload(name: str, data: bytes):
    return validate_upload(name, data)


def list_samples():
    out = {}
    for label, folder, pat in (("Stand-in old photo (synthetic)", ROOT / "datasets" / "real_standin" / "test", "*.jpg"),
                               ("Synthetic damage test image", ROOT / "datasets" / "div2k_test" / "x", "*.png")):
        if folder.exists():
            for p in sorted(folder.glob(pat))[:12]:
                out[f"{label}: {p.stem}"] = p
    return out


# ------------------------------------------------------------------ state helpers
def init_state():
    d = DEFAULTS
    for k, v in dict(preset=list(PRESETS)[0], engine=d.engine, remove_damage=d.remove_damage, damage_source=d.damage_source,
                     det_thr=d.detector_threshold, sens=d.sensitivity, denoise=d.denoise, wb=d.white_balance,
                     contrast=d.contrast, brightness=d.brightness, saturation=d.saturation, sharpen=d.sharpen,
                     strength=d.strength, max_side=d.max_side, upscale_back=d.upscale_back,
                     dl_format="PNG", jpeg_quality=95).items():
        st.session_state.setdefault(k, v)


def apply_preset():
    logger.info("User action: preset selected: %s", st.session_state["preset"])
    vals = PRESETS.get(st.session_state["preset"])
    if vals:
        status = get_service().engine_status()
        for k, v in vals.items():
            st.session_state[k] = v
        if not status[st.session_state["engine"]]["available"]:
            st.session_state["engine"] = "classical" if st.session_state["remove_damage"] else "enhance_only"
            logger.warning("Preset engine unavailable; fell back to %s", st.session_state["engine"])


def reset_settings():
    logger.info("User action: settings reset to defaults")
    st.session_state["preset"] = list(PRESETS)[0]
    apply_preset()
    for k, v in dict(det_thr=DEFAULTS.detector_threshold, sens=DEFAULTS.sensitivity, max_side=DEFAULTS.max_side,
                     upscale_back=False, dl_format="PNG", jpeg_quality=95).items():
        st.session_state[k] = v


def mark_custom():
    st.session_state["preset"] = "Custom"


def step_header(n: int, text: str):
    st.markdown(f'<div class="pr-step"><span>{n}</span>{text}</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ comparison slider (plain HTML, no extra package)
def _jpeg_b64(img: np.ndarray, max_side: int = 1000, quality: int = 90) -> str:
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode()


def comparison_slider(before: np.ndarray, after: np.ndarray):
    h, w = before.shape[:2]
    height = int(min(max(900 * h / w + 8, 240), 820))
    html = """
<style>
 body{margin:0}
 .wrap{position:relative;width:100%;max-width:900px;margin:0 auto;overflow:hidden;border-radius:12px;line-height:0;user-select:none}
 .wrap img{width:100%;display:block}
 .top{position:absolute;top:0;left:0;height:100%}
 .line{position:absolute;top:0;bottom:0;width:3px;margin-left:-1.5px;background:#fff;box-shadow:0 0 6px rgba(0,0,0,.7);pointer-events:none}
 .knob{position:absolute;top:50%;width:34px;height:34px;margin:-17px 0 0 -17px;border-radius:50%;background:#fff;
       box-shadow:0 0 6px rgba(0,0,0,.6);pointer-events:none;font:700 14px sans-serif;line-height:34px;text-align:center;color:#333}
 .tag{position:absolute;top:10px;padding:3px 9px;background:rgba(0,0,0,.6);color:#fff;font:600 12px sans-serif;border-radius:6px}
 input{position:absolute;inset:0;width:100%;height:100%;opacity:0;cursor:ew-resize;margin:0}
</style>
<div class="wrap" id="w">
 <img src="data:image/jpeg;base64,__AFTER__">
 <img class="top" id="t" src="data:image/jpeg;base64,__BEFORE__">
 <div class="line" id="l"></div><div class="knob" id="k">&harr;</div>
 <div class="tag" style="left:10px">Before</div><div class="tag" style="right:10px">After</div>
 <input type="range" min="0" max="100" value="50" id="r" aria-label="Before and after comparison">
</div>
<script>
 const r=document.getElementById('r'),t=document.getElementById('t'),l=document.getElementById('l'),k=document.getElementById('k'),w=document.getElementById('w');
 function u(){const v=r.value;t.style.clipPath='inset(0 '+(100-v)+'% 0 0)';t.style.width=w.clientWidth+'px';l.style.left=v+'%';k.style.left=v+'%';}
 r.addEventListener('input',u);window.addEventListener('resize',u);u();
</script>"""
    components.html(html.replace("__AFTER__", _jpeg_b64(after)).replace("__BEFORE__", _jpeg_b64(before)),
                    height=height, scrolling=False)


# ------------------------------------------------------------------ tab
def input_section():
    step_header(1, "Upload your photograph")
    c1, c2 = st.columns([3, 2])
    with c1:
        up = st.file_uploader("Drop any photo here (JPG, JFIF, PNG, WEBP, BMP, TIFF, GIF, AVIF ...)",
                              help=f"Up to {MAX_FILE_MB} MB. The file is recognised by its content, not its name. "
                                   "Animated images use their first frame.")
    with c2:
        samples = list_samples()
        sample = st.selectbox("Or try a sample", ["None"] + list(samples), disabled=not samples,
                              help="Samples are synthetic: they imitate old photos, they are not real ones.")
    if up is not None:
        name, data = up.name, up.getvalue()
    elif sample != "None":
        name, data = samples[sample].name, samples[sample].read_bytes()
    else:
        st.info("Upload a photograph to begin.")
        return None
    try:
        img, info = decode_upload(name, data)
    except ImageValidationError as e:
        st.error(str(e))
        return None  # the service already logged the rejection
    key = hashlib.md5(data).hexdigest() + name
    if st.session_state.get("_last_input") != key:  # log a new input once, not on every rerun; no file name
        st.session_state["_last_input"] = key
        logger.info("User action: input selected via %s (%s, %dx%d)", "upload" if up is not None else "sample",
                    info["format"], info["width"], info["height"])
    st.image(img, caption=f"Original: {name}", width="stretch")
    st.caption(f"{info['format']}, {info['width']} x {info['height']} px, {info['bytes'] / 1024:.0f} KB")
    return dict(name=name, img=img, info=info, key=key)


def settings_section(svc: RestorationService):
    step_header(2, "Choose restoration settings")
    status = svc.engine_status()
    usable = [k for k, v in status.items() if v["available"]]
    missing = {k: v for k, v in status.items() if not v["available"]}
    if st.session_state["engine"] not in usable:
        st.session_state["engine"] = usable[0]
    if missing:
        with st.expander("Some AI models are not available on this machine"):
            for k, v in missing.items():
                st.write(f"**{v['label']}**: missing {', '.join(v['missing'])} in `checkpoints/`")
            st.caption("The classical and enhancement-only engines work without model files.")

    st.selectbox("Preset", list(PRESETS), key="preset", on_change=apply_preset,
                 help="A preset fills in the settings below. Changing any setting switches to Custom.")
    t_engine, t_damage, t_colour, t_out = st.tabs(["Engine", "Damage removal", "Colour and quality", "Output"])
    with t_engine:
        st.selectbox("Restoration engine", usable, key="engine", format_func=lambda k: status[k]["label"], on_change=mark_custom)
        if ENGINES[st.session_state["engine"]]["ai"]:
            st.caption("AI engines work at up to 512 px on the long side. They were trained on synthetic damage only.")
        st.slider("Restoration strength", 0.0, 1.0, key="strength", step=0.05, on_change=mark_custom,
                  help="Blends the result with the original. Lower values keep more of the original faces and texture.")
    with t_damage:
        st.checkbox("Remove scratches, cracks, dust spots and stains", key="remove_damage", on_change=mark_custom)
        off = not st.session_state["remove_damage"]
        st.selectbox("Damage detector", ["auto", "classical"], key="damage_source", disabled=off, on_change=mark_custom,
                     format_func=lambda v: "Automatic (AI detector if available, else OpenCV)" if v == "auto" else "OpenCV only")
        c1, c2 = st.columns(2)
        c1.slider("AI detector threshold", 0.05, 0.95, key="det_thr", step=0.05, disabled=off,
                  help="Lower finds more damage but also more false alarms. 0.3 was best on our synthetic test set.")
        c2.slider("OpenCV sensitivity", 0.0, 1.0, key="sens", step=0.05, disabled=off,
                  help="Used when the OpenCV detector runs. Higher marks more thin bright or dark lines.")
        st.slider("Noise and grain removal", 0.0, 1.0, key="denoise", step=0.05, on_change=mark_custom)
    with t_colour:
        c1, c2 = st.columns(2)
        c1.checkbox("Correct colour cast (sepia, yellowing)", key="wb", on_change=mark_custom)
        c1.slider("Contrast recovery", 0.0, 1.0, key="contrast", step=0.05, on_change=mark_custom)
        c2.slider("Brightness", -50, 50, key="brightness", on_change=mark_custom)
        c2.slider("Colour saturation (fading)", 0.5, 2.0, key="saturation", step=0.05, on_change=mark_custom)
        st.slider("Sharpen details", 0.0, 1.0, key="sharpen", step=0.05, on_change=mark_custom)
    with t_out:
        c1, c2 = st.columns(2)
        c1.slider("Working size (long side, px)", 256, 1600, key="max_side", step=64,
                  help="AI engines are capped at 512 px. Larger images are shrunk before processing.")
        c2.checkbox("Enlarge the result back to the original size", key="upscale_back",
                    help="Bicubic enlargement. It adds no real detail.")
    st.button("Reset settings", on_click=reset_settings)


def collect_options() -> RestoreOptions:
    s = st.session_state
    return RestoreOptions(engine=s["engine"], remove_damage=s["remove_damage"], damage_source=s["damage_source"],
                          detector_threshold=s["det_thr"], sensitivity=s["sens"], denoise=s["denoise"],
                          white_balance=s["wb"], contrast=s["contrast"], brightness=s["brightness"],
                          saturation=s["saturation"], sharpen=s["sharpen"], strength=s["strength"],
                          max_side=s["max_side"], upscale_back=s["upscale_back"])


def run_restoration(svc: RestorationService, inp: dict):
    step_header(3, "Restore")
    c1, c2 = st.columns([1, 3])
    go = c1.button("Restore photo", type="primary", width="stretch")
    if "result" in st.session_state and c2.button("Clear result"):
        logger.info("User action: result cleared")
        del st.session_state["result"]
        st.rerun()
    if not go:
        return
    logger.info("User action: restore requested")
    bar = st.progress(0.0, text="Starting")
    try:
        h, w = inp["img"].shape[:2]
        res = svc.restore(inp["img"], collect_options(), progress=lambda f, m: bar.progress(f, text=m), original_size=(w, h))
        st.session_state["result"] = dict(key=inp["key"], res=res, name=inp["name"], engine=st.session_state["engine"])
    except RestorationError as e:
        st.session_state.pop("result", None)
        logger.warning("Restoration failed and the user was told: %s", e)
        st.error(f"Restoration did not work. {e}")
    except Exception as e:  # last resort: never show a raw traceback to the user
        st.session_state.pop("result", None)
        logger.exception("Unexpected error during restoration")
        st.error(f"Unexpected problem ({type(e).__name__}). Try another image or different settings.")
    finally:
        bar.empty()


def results_section(inp: dict):
    r = st.session_state.get("result")
    if not r or r["key"] != inp["key"]:
        return
    res = r["res"]
    step_header(4, "Before and after")
    st.caption(f"Finished in {res.seconds:.1f} s")
    for n in res.notes:
        st.info(n)
    tab_slider, tab_side, tab_only, tab_mask = st.tabs(["Slider", "Side by side", "Restored only", "Damage mask"])
    with tab_slider:
        comparison_slider(res.original, res.restored)
        st.caption("Drag across the image to compare.")
    with tab_side:
        a, b = st.columns(2)
        a.image(res.original, caption="Before", width="stretch")
        b.image(res.restored, caption="After", width="stretch")
    with tab_only:
        st.image(res.restored, width="stretch")
    with tab_mask:
        if res.mask is None:
            st.write("No damage mask was computed for these settings.")
        else:
            overlay = res.original.copy()
            overlay[res.mask > 0] = (255, 40, 40)
            st.image(overlay, caption=f"Detected damage in red ({100 * res.mask.mean():.1f}% of pixels)", width="stretch")

    st.markdown("**Download**")
    c1, c2, c3 = st.columns([1, 2, 2])
    fmt = c1.radio("Format", ["PNG", "JPEG"], key="dl_format", horizontal=True)
    quality = c2.slider("JPEG quality", 70, 100, key="jpeg_quality", disabled=fmt != "JPEG")
    stem = Path(r["name"]).stem + "_restored"
    c3.download_button(f"Download {fmt}", data=encode_image(res.restored, fmt, quality), file_name=f"{stem}.{fmt.lower().replace('jpeg', 'jpg')}",
                       mime="image/png" if fmt == "PNG" else "image/jpeg", width="stretch",
                       on_click=lambda: logger.info("User action: download %s (quality=%s)", fmt, quality if fmt == "JPEG" else "lossless"))
    with st.expander("What was done"):
        for s in res.steps:
            st.write("- " + s)


def limitations_section():
    with st.expander("Limitations and what better restoration would need"):
        st.markdown(
            "- **No real old photos were used to train or test the AI models.** They learned from synthetic damage "
            "(scratches, holes, grain, blur). Results on genuine photographs are unverified; see `docs/REPORT.md`.\n"
            "- On our synthetic test set the Pix2Pix engine scored higher than the latent engines (PSNR 24.1 vs about 20 dB). "
            "The latent engines were more effective at removing sepia and fading on synthetic stand-in photos.\n"
            "- AI engines work at up to 512 px and can shift colours or smooth fine texture. Faces and identities are not "
            "specifically protected: lower **Restoration strength** to keep more of the original.\n"
            "- The OpenCV detector is a heuristic. Textured areas, hair or fabric can be marked as damage and smoothed. "
            "Large missing areas and heavy stains are only filled in plausibly, not reconstructed.\n"
            "- Stronger restoration would need a face-restoration model (for example GFPGAN or CodeFormer), a "
            "super-resolution model (for example Real-ESRGAN), and training or fine-tuning on real scanned photos "
            "with annotated damage. None of these are included, to avoid new dependencies.")


def restoration_tab():
    init_state()
    svc = get_service()
    st.markdown("Remove scratches, dust and noise, bring back faded colour, and compare the result with your original.")
    inp = input_section()
    if inp is None:
        limitations_section()
        return
    settings_section(svc)
    run_restoration(svc, inp)
    results_section(inp)
    limitations_section()


def sidebar(svc: RestorationService):
    with st.sidebar:
        st.markdown("### PhotoRevive")
        st.caption("Latent-space triplet domain translation, after Wan et al., CVPR 2020.")
        st.write(f"Device: **{svc.device.upper()}**")
        if svc.device == "cpu":
            st.warning("No GPU found. AI engines will be slow.")
        st.markdown("**Engines**")
        for k, v in svc.engine_status().items():
            st.write(("Available: " if v["available"] else "Missing files: ") + v["label"])
        st.caption("Models are trained on synthetic damage; real old photos were not available.")


def main():
    init_logging()
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="pr-hero"><h1>Old Photo Restoration</h1>'
                '<p>Upload a damaged or faded photograph, choose how to restore it, and compare before and after.</p></div>',
                unsafe_allow_html=True)
    sidebar(get_service())
    (tab,) = st.tabs(["Old Photo Restoration"])  # add further feature tabs here
    with tab:
        restoration_tab()


main()
