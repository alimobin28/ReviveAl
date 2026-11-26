"""Read-only tabs: saved evaluation results, and about / limitations. Nothing is recomputed here."""
import logging

import pandas as pd
import streamlit as st

from app.common import ROOT

logger = logging.getLogger("app.frontend")
OUTPUTS = ROOT / "outputs"

METHODS = {"input": "Input (degraded)", "pix2pix": "A: Pix2Pix", "sequential": "BM3D + Telea", "dip": "Deep Image Prior",
           "ours_local": "B: latent, local", "ours_full": "C: latent, full (detector masks)",
           "ours_full_gt": "C: latent, full (true masks)", "ours_nofuse": "D: no mask fusion (detector masks)",
           "ours_nofuse_gt": "D: no mask fusion (true masks)"}
TABLES = (("Standard synthetic test set (random mix of defects)", "results.csv"),
          ("All four defects on every image", "results_div2k_test_full.csv"))
FIGURES = (("synthetic_comparison.png", "Synthetic test images with a clean reference."),
           ("full_defects_comparison.png",
            "All four defects. Columns: input, Pix2Pix, BM3D + Telea, DIP, B, C, D, clean."),
           ("real_standin_comparison.png", "STAND-IN for real photos, synthetic. A pipeline check only."))


def results_tab():
    st.caption("Read from the saved files in outputs/. Nothing is computed on this page. 100 images per table; "
               "higher PSNR and SSIM are better, lower LPIPS and FID are better.")
    for title, filename in TABLES:
        st.subheader(title)
        path = OUTPUTS / filename
        if not path.exists():
            st.info(f"`outputs/{filename}` is not here yet. Create it with the evaluation scripts in the README.")
            continue
        try:
            df = pd.read_csv(path)
            df["method"] = df["method"].map(lambda m: METHODS.get(m, m))
            shown = df[[c for c in ("method", "psnr", "ssim", "lpips", "fid") if c in df.columns]]
            st.dataframe(shown.round({"psnr": 2, "ssim": 3, "lpips": 3, "fid": 1}), hide_index=True, width="stretch")
            metric = st.selectbox("Chart", [c for c in shown.columns if c != "method"], key=f"metric_{filename}",
                                  format_func=str.upper)
            st.bar_chart(shown.set_index("method")[metric], horizontal=True)
        except (OSError, ValueError, KeyError):
            logger.exception("Could not read results table %s", path.relative_to(ROOT))
            st.warning(f"`outputs/{filename}` exists but could not be read.")
    st.subheader("Figures")
    for filename, caption in FIGURES:
        path = OUTPUTS / "report" / filename
        if path.exists():
            st.image(str(path), caption=caption, width="stretch")
        else:
            st.info(f"`outputs/report/{filename}` is not here yet.")


def about_tab():
    st.subheader("About")
    st.markdown(
        "PhotoRevive restores old photos with latent-space translation, following Wan et al., *Bringing Old Photos "
        "Back to Life* (CVPR 2020). Two VAEs and a mapping network translate damaged photos to clean ones; a global "
        "branch with a partial nonlocal block uses a damage mask.\n\n"
        "Authors: Ali Mobin, Usman Ahmed, Asfand Ahmed. Full details: `docs/REPORT.md`.")
    st.subheader("Limitations")
    st.markdown(
        "- **The AI models were trained on synthetic damage only** (scratches, holes, grain, blur).\n"
        "- **Pix2Pix scores higher than the latent models on both synthetic test sets.** Standard set: PSNR 24.11 dB "
        "against 19.94 dB for the full latent model. All defects: 22.50 dB against 19.00 dB.\n"
        "- **One informal try on a damaged real photo was poor:** wide creases stayed, faces were smeared and lost "
        "detail, and there was a pink streak that may be a colour artifact.\n"
        "- **There is no face-specific restoration.** Faces and identities are not protected.\n"
        "- AI engines process at most 512 px on the long side.\n"
        "- Creases, folds and tears are not part of the training damage. Large missing areas are only filled "
        "plausibly, not reconstructed.\n"
        "- The OpenCV detector is a heuristic and can mark hair, fabric or texture as damage.\n"
        "- No real photo dataset or user study was available, so quality on real photos has not been measured.")
    st.subheader("Privacy")
    st.markdown(
        "Photos are processed on the machine running this app and are not sent to another service. Images are held in "
        "session memory; the app does not save them to disk. Logs record actions, formats and sizes, not file names "
        "or image content. Usage statistics collection by Streamlit is switched off in `.streamlit/config.toml`.")
