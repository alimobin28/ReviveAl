"""PhotoRevive web app: entry point.

Run from the repository root:   streamlit run Streamlit_Frontend.py

UI code lives in app/, restoration logic in src/restoration_service.py. Theme and server settings are in
.streamlit/config.toml.
"""
import logging
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logging_config import log_startup, setup_logging  # noqa: E402

st.set_page_config(page_title="PhotoRevive: Old Photo Restoration", layout="wide")
logger = logging.getLogger("app.frontend")


@st.cache_resource(show_spinner=False)
def init_logging() -> bool:
    setup_logging("app")
    log_startup(logger, "Streamlit frontend")
    return True


init_logging()

from app import common, info_tabs, restore_tab  # noqa: E402  (after logging is configured)

CSS = """
<style>
.block-container{padding-top:3.2rem;max-width:1300px}
.pr-head{display:flex;flex-wrap:wrap;align-items:baseline;gap:.2rem .9rem;padding:.7rem 1.1rem;border-radius:12px;
  margin-bottom:.4rem;background:linear-gradient(110deg,#8c2f39,#4b3a78);color:#fff}
.pr-head h1{margin:0;padding:0;font-size:1.35rem;color:#fff}
.pr-head p{margin:0;font-size:.92rem;color:#fff}
.stButton>button,.stDownloadButton>button{font-weight:600}
</style>
"""


def run_app():
    common.init_state()
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="pr-head"><h1>PhotoRevive</h1>'
                '<p>Restore damaged and faded photographs, then compare before and after.</p></div>',
                unsafe_allow_html=True)
    common.guarded(common.settings_sidebar, "the settings sidebar")
    restore, results, about = st.tabs(["Old Photo Restoration", "Results", "About and Limitations"])
    with restore:
        restore_tab.render()
    with results:
        common.guarded(info_tabs.results_tab, "the results tab")
    with about:
        common.guarded(info_tabs.about_tab, "the about tab")


try:
    run_app()
except Exception:  # last resort; Streamlit's own control-flow exceptions are not subclasses of Exception
    logger.exception("The app failed to draw")
    st.error("The app hit an unexpected problem. Reload the page; details are in logs/app.errors.log.")
