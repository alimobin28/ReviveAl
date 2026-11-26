"""Two browser components built on st.components.v2 (no extra package): comparison viewer and mask editor.

The JavaScript lives in app/static/. Only data produced by this app (our own images) is passed to it.
"""
import base64
import logging
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

logger = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent / "static"

_BUTTON_CSS = """
button, select { font: inherit; color: var(--st-text-color); background: var(--st-secondary-background-color);
  border: 1px solid var(--st-border-color, #8884); border-radius: 8px; padding: 4px 12px; cursor: pointer; }
button:hover { border-color: var(--st-primary-color); }
button:focus-visible, input:focus-visible, select:focus-visible, .stage:focus-visible {
  outline: 3px solid var(--st-primary-color); outline-offset: 2px; }
.bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 8px; color: var(--st-text-color); }
.hint { font-size: .82rem; opacity: .75; }
"""

VIEWER_HTML = """
<div class="pr-view">
  <div class="bar">
    <button type="button" data-act="out" aria-label="Zoom out">&minus;</button>
    <span class="zoom-label" aria-live="polite">100%</span>
    <button type="button" data-act="in" aria-label="Zoom in">+</button>
    <button type="button" data-act="fit">Reset view</button>
    <span class="hint">Drag to compare. When zoomed, drag to pan. Ctrl + wheel or pinch zooms.</span>
  </div>
  <div class="stage" tabindex="0" role="group"
       aria-label="Before and after images. Keys: plus and minus zoom, arrows pan, zero resets.">
    <div class="pane"><img class="after" alt="Restored photo" draggable="false"></div>
    <div class="pane before"><img class="before-img" alt="Photo before restoration" draggable="false"></div>
    <div class="line"></div><div class="knob" aria-hidden="true">&harr;</div>
    <span class="tag left">Before</span><span class="tag right">After</span>
  </div>
  <label class="pos-label">Comparison position <input class="pos" type="range" min="0" max="100" value="50"></label>
</div>
"""

VIEWER_CSS = _BUTTON_CSS + """
.stage { position: relative; margin: 0 auto; overflow: hidden; border-radius: 12px; cursor: ew-resize; user-select: none;
  background: var(--st-secondary-background-color); }
.stage.zoomed { cursor: grab; }
.pane { position: absolute; inset: 0; overflow: hidden; }
.pane img { position: absolute; inset: 0; width: 100%; height: 100%; transform-origin: 0 0; pointer-events: none; }
.line { position: absolute; top: 0; bottom: 0; width: 3px; margin-left: -1.5px; background: #fff;
  box-shadow: 0 0 6px #000a; pointer-events: none; }
.knob { position: absolute; top: 50%; width: 34px; height: 34px; margin: -17px 0 0 -17px; border-radius: 50%;
  background: #fff; color: #222; font: 700 14px sans-serif; line-height: 34px; text-align: center;
  box-shadow: 0 0 6px #0009; pointer-events: none; }
.tag { position: absolute; top: 10px; padding: 3px 9px; background: #000a; color: #fff; font: 600 12px sans-serif;
  border-radius: 6px; pointer-events: none; }
.tag.left { left: 10px; } .tag.right { right: 10px; }
.pos-label { display: flex; gap: 10px; align-items: center; margin-top: 8px; color: var(--st-text-color); font-size: .85rem; }
.pos-label input { flex: 1; accent-color: var(--st-primary-color); }
"""

EDITOR_HTML = """
<div class="pr-edit" tabindex="-1">
  <div class="bar" role="toolbar" aria-label="Mask editing tools">
    <button type="button" data-act="add" aria-pressed="true">Add damage (B)</button>
    <button type="button" data-act="erase" aria-pressed="false">Erase (E)</button>
    <label>Brush <input class="size" type="range" min="2" max="80" value="14"> <span class="size-out">14 px</span></label>
    <label>Zoom <select class="zoom"><option value="1">100%</option><option value="2">200%</option>
      <option value="3">300%</option></select></label>
    <button type="button" data-act="undo">Undo (Ctrl+Z)</button>
    <button type="button" data-act="reset">Reset to detected</button>
    <button type="button" data-act="clear">Clear all</button>
    <button type="button" data-act="apply" class="apply">Apply mask</button>
  </div>
  <div class="scroller"><canvas aria-label="Photo with the damage mask in red. Paint with mouse, pen or finger."></canvas></div>
  <div class="status hint" aria-live="polite"></div>
</div>
"""

EDITOR_CSS = _BUTTON_CSS + """
button[aria-pressed="true"] { background: var(--st-primary-color); color: #fff; }
button.apply { border-color: var(--st-primary-color); font-weight: 700; }
.bar label { display: inline-flex; gap: 6px; align-items: center; font-size: .9rem; }
input[type=range] { accent-color: var(--st-primary-color); }
.scroller { max-height: 70vh; overflow: auto; border-radius: 12px; background: var(--st-secondary-background-color); }
canvas { display: block; margin: 0 auto; height: auto; touch-action: none; cursor: crosshair; }
"""


def _script(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


_viewer = st.components.v2.component("photorevive_viewer", html=VIEWER_HTML, css=VIEWER_CSS, js=_script("compare_viewer.js"))
_editor = st.components.v2.component("photorevive_mask_editor", html=EDITOR_HTML, css=EDITOR_CSS, js=_script("mask_editor.js"))


def data_url(img: np.ndarray, ext: str = ".jpg", quality: int = 92) -> str:
    """RGB or single-channel uint8 array -> data URL."""
    arr = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, arr, params)
    if not ok:
        raise ValueError("Could not encode the preview image")
    mime = "image/jpeg" if ext == ".jpg" else "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.tobytes()).decode()}"


def url_bytes(url: str) -> bytes:
    """Bytes of a PNG data URL coming back from the browser. Untrusted: reject anything else."""
    prefix = "data:image/png;base64,"
    if not isinstance(url, str) or not url.startswith(prefix) or len(url) > 12_000_000:
        raise ValueError("unexpected mask data")
    return base64.b64decode(url[len(prefix):], validate=True)


def comparison_viewer(before: np.ndarray, after: np.ndarray, key: str):
    h, w = before.shape[:2]
    if after.shape[:2] != (h, w):
        after = cv2.resize(after, (w, h), interpolation=cv2.INTER_AREA)
    _viewer(data={"before": data_url(before), "after": data_url(after), "width": w, "height": h}, key=key)


def mask_editor(image: np.ndarray, auto_mask: np.ndarray, current: np.ndarray, sig: str, key: str):
    """Returns the PNG data URL last applied in the browser, or None."""
    h, w = image.shape[:2]
    result = _editor(data={"sig": sig, "image": data_url(image), "mask": data_url(current * 255, ".png"),
                           "auto": data_url(auto_mask * 255, ".png"), "width": w, "height": h},
                     key=key, on_mask_change=lambda: None)
    return result.get("mask")
