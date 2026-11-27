# PhotoRevive

Latent-space triplet domain translation for old photo restoration, following Wan et al., *Bringing Old Photos Back to Life* (CVPR 2020, [arXiv:2004.09484](https://arxiv.org/abs/2004.09484)).

**Authors:** Ali Mobin (23K-0622), Usman Ahmed (23K-0820), Asfand Ahmed (23K-0698)

> **Status: implemented, evaluated on synthetic data.** The full pipeline (degradation, Pix2Pix baseline, two VAEs, latent mapping with local and global branches, scratch detector, baselines, metrics, user-study tooling) is in `src/` and tested. Weights and datasets are not in the repository. **No real old photos were available**, so every "real photo" result uses a synthetic stand-in and only checks the pipeline. See [Results](#results) and [docs/REPORT.md](docs/REPORT.md). Progress: [todo.md](todo.md).

## Problem Statement

Scanned family photos and archival prints are scratched, grainy, blurred, and faded. Manual retouching is slow. Networks trained on synthetic degradations generalize poorly to real photos (the *domain gap*), because real damage cannot be rendered realistically. Real photos also mix:

- **Unstructured defects** (noise, blur, fading): repaired from local neighborhoods.
- **Structured defects** (scratches, blotches): need global context for inpainting.

## Proposed Solution

Implement the paper's architecture ourselves in PyTorch. The authors' pretrained model is an external reference only. The face-enhancement stage of the official release is out of scope.

## Methodology

Triplet domain translation across three domains: real photos **R**, synthetic degraded images **X**, and clean images **Y**.

```mermaid
flowchart LR
    r[Real photo r] --> E[Encoder E_R,X / VAE1]
    x[Synthetic x] --> E
    E --> ZX[Shared latent Z_X ≈ Z_R]
    ZX --> T[Mapping T]
    T --> ZY[Latent Z_Y]
    ZY --> G[Generator G_Y / VAE2]
    G --> y[Restored image]
```

- **VAE₁** encodes both real and synthetic images into one shared latent space, aligned by a latent adversarial discriminator.
- **VAE₂** encodes clean images.
- **Mapping network T**, trained on synthetic pairs only, translates Z_X → Z_Y. A real photo is restored as:

$$r_{R\to Y} = G_Y \circ T \circ E_R(r)$$

- **VAE loss:** KL divergence to N(0, I), an ℓ₁ reconstruction term (weight α), and an LSGAN term.
- **Mapping loss:** ℓ₁ latent loss + LSGAN + feature matching, with λ₁=60, λ₂=10, α=10.

### Local and Global Branches (stretch goal)

A local residual branch handles unstructured defects. A global branch with a mask-aware *partial nonlocal block* handles structured defects. A scratch-detection U-Net (focal loss) produces the defect mask `m`. The branches are fused:

$$F_{fuse} = (1-m)\odot\rho_{local}(F) + m\odot\rho_{global}(O)$$

## Datasets

| Purpose | Data |
|---|---|
| Training (synthetic pairs) | 5,000 PASCAL VOC 2012 images, 4,500/500 train/val, corrupted on the fly (fixed seed) |
| Synthetic test | 100 DIV2K validation images, corrupted once with fixed seeds |
| Real test | 50 public-domain photos (Library of Congress / Wikimedia Commons) with documented URLs and licenses |
| Scratch detector | 60 annotated real photos: 40 fine-tune, 20 evaluate |

Synthetic degradation: scratch and paper textures with random opacity, feathered holes, film grain, blur. Defect masks are stored as binary PNG.

## Implementation Plan

| Stage | Weeks | Content | Status |
|---|---|---|---|
| 1. Baseline (required) | 1–3 | Degradation pipeline + Pix2Pix-style baseline | Done |
| 2. Latent translation (required) | 4–6 | Train VAE₁, VAE₂, then T. Fallback: VAEs without latent discriminator if training is unstable by week 6 | Done, no fallback needed |
| 3. Scratch restoration (stretch) | 7–8 | U-Net detector, partial nonlocal block, mask-guided fusion | Done on synthetic data; real-photo fine-tune not done (no real photos) |
| 4. Evaluation (required) | 9–10 | Metrics, user study, report | Metrics and report done; user study tooling built, no participants yet |

## Evaluation

| Metric | Use |
|---|---|
| PSNR, SSIM | Synthetic DIV2K test only |
| LPIPS | Distance to clean reference, synthetic only |
| FID | Secondary, distribution realism |
| Wasserstein distance | Gap between Z_R and Z_X |
| BRISQUE | No-reference score on real photos |

No PSNR/SSIM on real photos (no ground truth). User study: 15 participants blindly rank outputs on 20 real photos (defect removal, detail preservation, naturalness). Scratch detector: precision, recall, F1, IoU.

**Baselines:** Pix2Pix, Deep Image Prior, sequential BM3D + EdgeConnect (where compute allows).
**Ablations:** (A) Pix2Pix; (B) VAE mapping without partial nonlocal block; (C) full local+global; (D) full without mask-guided fusion. C and D only if Stage 3 completes.

## Results

Synthetic test, 100 DIV2K images (256x256) with a clean reference. Full analysis, ablations and caveats: [docs/REPORT.md](docs/REPORT.md).

| Method | PSNR | SSIM | LPIPS | FID |
|---|---|---|---|---|
| Input (degraded) | 21.33 | 0.677 | 0.402 | 147.8 |
| A: Pix2Pix | **24.11** | **0.769** | **0.238** | **104.0** |
| Sequential BM3D + Telea | 23.29 | 0.696 | 0.372 | 153.6 |
| DIP | 20.04 | 0.589 | 0.522 | 205.2 |
| B: latent, local branch only | 19.47 | 0.619 | 0.322 | 179.3 |
| C: local + global (detector masks) | 19.94 | 0.628 | 0.314 | 177.0 |
| D: no mask fusion (detector masks) | 19.70 | 0.629 | 0.311 | 177.1 |

- Pix2Pix is best on every metric. The latent pipeline is capped by VAE2's reconstruction of clean images (22.4 dB) at our short training budget.
- The global branch helps: C is +0.5 dB over B. The latent gap between real-domain and synthetic-domain codes fell from 1.27 to 0.73.
- With all four defects on every image, Pix2Pix is still best (22.50 dB) and C leads the latent variants (19.00 dB with detector masks, B 18.10, D 18.45). Table: report section 4.7.
- One informal try on a real damaged photo was poor: creases stayed and faces were smeared (report section 4.8).
- On a synthetic stand-in for real photos the latent models remove sepia and fading that the other methods keep. This is suggestive only, because no real old photos were available.

## Limitations

- 256×256 crops, small batches, fewer epochs, 5,000-image subset, smaller real set and user study than the paper (limited GPU).
- CycleGAN and operation-wise attention baselines dropped.
- GAN/VAE training instability.
- BRISQUE indicates quality, not correct restoration. FID on 100 images is noisy.
- Known paper weakness on complex shading is documented, not addressed.

## Installation

Python 3.12 and a CUDA GPU. Install the CUDA build of PyTorch first, then the rest. Installing other packages can silently swap it for a CPU build, so check afterwards:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Datasets are not in the repository. Put the two archives in `Dataset/` (PASCAL VOC 2012 and DIV2K, as zips); the scripts below read them without modifying them.

## Usage

All commands run from the repository root. Details of each module: [CONTRACT.md](CONTRACT.md) and [GEN_AI_Implementation/](GEN_AI_Implementation/README.md).

```bash
# 1. data: 5,000 VOC images (4,500/500 split) and the 100 DIV2K validation images
python scripts/prepare_data.py
python scripts/make_test_set.py            # corrupts DIV2K once with fixed seeds -> datasets/div2k_test
python scripts/make_standin_real.py        # STAND-IN for real photos (see Limitations)

# 2. train (checkpoints go to checkpoints/, logs are printed)
python -m src.train.train_pix2pix --epochs 20 --decay-epochs 10
python -m src.train.train_vae --which vae2 --epochs 10 --decay-epochs 5
python -m src.train.train_vae --which vae1 --epochs 10 --decay-epochs 5     # add --no-latent-disc for the fallback
python -m src.train.train_scratch --epochs 6 --decay-epochs 3
sh scripts/run_mapping_seq.sh              # mapping T: variants B (local), C (full), D (no fusion)

# 3. restore and evaluate
python -m src.detect --in-dir datasets/real_standin/test --out-dir outputs/masks/real
python -m src.infer --in-dir datasets/div2k_test/x --out-dir outputs/ours_full/synthetic --t map_full --masks outputs/masks/synthetic_detected
python -m src.baselines.infer_pix2pix --in-dir datasets/div2k_test/x --out-dir outputs/pix2pix/synthetic
python -m src.baselines.run_baselines --method dip --in-dir datasets/div2k_test/x --out-dir outputs/dip/synthetic
python scripts/run_eval.py                 # writes outputs/results.csv
sh scripts/run_full_defects.sh             # heavier damage set -> outputs/results_div2k_test_full.csv
python scripts/make_report_assets.py       # figures and results table in outputs/report/

# 4. tests
python -m pytest tests -q
```

Web app (Streamlit): `streamlit run Streamlit_Frontend.py`. Settings are in the sidebar; the page has three tabs.

- **Old Photo Restoration**, four modes:
  - *Single photo*: upload almost any image (JPG, JFIF, PNG, WEBP, AVIF, BMP, TIFF, GIF and more; HEIC needs `pip install pillow-heif`), crop, rotate and flip, edit the damage mask with a brush (add, erase, undo, reset), restore, then compare with a slider that has synchronised zoom and pan, and download PNG or JPEG.
  - *Compare engines*: several engines on the same photo, processing size and damage mask, with the time of each.
  - *Batch*: up to 20 photos with the automatic mask; bad files are skipped and reported; one ZIP download.
  - *History*: the last 8 single-photo results of this browser session.
- **Results**: the saved evaluation tables, charts and figures from `outputs/`. Nothing is recomputed.
- **About and Limitations**.

Settings can be exported and imported as JSON (every value is validated). The AI engines process at most 512 px on the long side and need the weights in `checkpoints/`; engines without weights are not offered. `.streamlit/config.toml` sets the light and dark theme, turns off Streamlit usage statistics, hides tracebacks, limits uploads to 25 MB and binds the server to `localhost` (remove `server.address` to reach it from other devices). The UI is in `app/`, the logic in `src/restoration_service.py`. The comparison viewer and mask editor are small JavaScript components (`app/static/`) built on Streamlit's own component API, so there is no extra package.

User study: `python -m src.eval.user_study build --methods input pix2pix ours_full ...` writes blind, shuffled material and a private `key.json`; `python -m src.eval.user_study tabulate` summarises the filled-in `responses.csv`.

## Logging

Logging is configured in one place, `src/logging_config.py`. Entry points (scripts, training scripts, `src/infer.py`, `src/detect.py`, the baselines, the user-study tool and `Streamlit_Frontend.py`) call `setup_logging("<component>")` once; every other module only does `logger = logging.getLogger(__name__)`. There are no `print` calls left (a test enforces this).

- **Files** (git-ignored, folder `logs/`): `<component>.log` with everything at the chosen level and `<component>.errors.log` with WARNING and above. Each is rotated at 5 MB and 5 old files are kept. Training runs get their own file, for example `logs/train_vae1.log`, so runs that go side by side do not share a file.
- **Format**: `time | LEVEL | module.function:line | message`. The console shows the same lines.
- **Levels**: DEBUG (per-image details, shapes, model construction), INFO (start-up, data sizes, per-epoch progress, checkpoints, user actions in the app), WARNING (rejected uploads, missing weights, fallbacks), ERROR (handled failures, non-finite loss), CRITICAL (uncaught exceptions, logged with traceback and then re-raised unchanged).
- **Settings**: the `logging:` section of `configs/base.yaml`, or environment variables that override it: `PHOTOREVIVE_LOG_LEVEL`, `PHOTOREVIVE_LOG_CONSOLE_LEVEL`, `PHOTOREVIVE_LOG_DIR`, `PHOTOREVIVE_LOG_MAX_MB`, `PHOTOREVIVE_LOG_BACKUPS`, `PHOTOREVIVE_LOG_CONSOLE` (0 or 1). Example: `PHOTOREVIVE_LOG_LEVEL=DEBUG streamlit run Streamlit_Frontend.py`.
- **Privacy**: values after password / token / api key / secret / authorization, credentials in URLs, e-mail addresses and the home directory are masked in every line, including tracebacks. The app never logs uploaded file names or image content, only format and size.
- **Not applicable here**: the project has no API server, database or login, so there is nothing to log for those. The model definition files (`src/models/*`, `src/train/losses.py`) log only when a network is built, not inside forward passes.

## Project Structure

```
src/
  data/       datasets (paired, real, fixed test set)
  degrade/    synthetic old-photo degradation + defect masks
  models/     pix2pix.py, vae.py, mapping.py, pnl.py (partial nonlocal block), unet_scratch.py
  train/      training scripts and losses
  eval/       metrics, full evaluation, user study
  baselines/  DIP, BM3D + inpainting, Pix2Pix inference
  infer.py    restore images: r -> E_R,X -> T -> G_Y
  detect.py   scratch detector -> defect masks
scripts/      data preparation, test set, evaluation, report figures
app/          web app UI: sidebar, tabs, comparison viewer and mask editor (static/*.js)
tests/        pytest suite (328 tests)
configs/      base.yaml (seed, sizes, loss weights)
docs/         REPORT.md
GEN_AI_Implementation/   step-by-step plan, one README per step
```

## References

1. Z. Wan et al., "Bringing Old Photos Back to Life," CVPR 2020, pp. 2747–2757. arXiv:2004.09484.
2. Microsoft, official code: https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life
