# PhotoRevive

Restoring old, damaged photos with latent-space translation, based on Wan et al., *Bringing Old Photos Back to Life* (CVPR 2020, [arXiv:2004.09484](https://arxiv.org/abs/2004.09484)).

**Authors:** Ali Mobin (23K-0622), Usman Ahmed (23K-0820), Asfand Ahmed (23K-0698)

This README tells the story in **STAR** order: first the problem (**Situation** and **Task**), then our solution (**Action**), then what came out of it (**Result**).

> **In short:** we built the whole pipeline ourselves in PyTorch, plus a web app around it. It runs end to end, but our latent model does **not** beat the simpler Pix2Pix baseline, and we could only test it properly on synthetic damage. The details are below, including what did not work.

---

## S: Situation (the problem)

Most families have a box of old photos. They are scratched, grainy, blurry and faded. Fixing one by hand takes skill and a lot of time, so most of them are never fixed.

A neural network sounds like the obvious answer, but there is a catch. To train one, you need pairs: a damaged photo and the same photo undamaged. For real old photos, that clean version does not exist. So we create fake damage on clean images and train on that. Real damage looks different from fake damage, so a model that does well in training can struggle on a real photo. This is called the **domain gap**.

The damage also comes in two kinds, and they need different treatment:

| Kind of damage | Examples | What the model needs |
|---|---|---|
| Unstructured | noise, blur, fading | the nearby pixels are usually enough |
| Structured | scratches, holes, blotches | a view of the wider image to fill the gap sensibly |

## T: Task (what we set out to do)

1. Re-implement the paper's architecture from scratch. The authors' pretrained model is only an outside reference.
2. Compare it fairly against simpler methods.
3. Measure whether each part, such as the global branch and mask-guided fusion, really helps.
4. Make it usable by someone who does not want to touch the command line.

Out of scope: the face-enhancement stage of the official release.

---

## A: Action (our solution)

### 1. The core idea: meet in latent space

Instead of mapping damaged pixels straight to clean pixels, we first compress images into a compact "latent" form and do the translation there.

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

- **VAE1** reads both real and synthetic damaged images. A small latent discriminator pushes the two to look alike, which narrows the domain gap.
- **VAE2** learns what clean images look like.
- **Mapping network T** learns, from synthetic pairs only, how to go from a damaged latent to a clean one.

A real photo is then restored as `r_restored = G_Y(T(E_R(r)))`.

Losses follow the paper: VAE uses KL, ℓ1 (α=10) and LSGAN; the mapping uses latent ℓ1 (λ1=60), LSGAN and feature matching (λ2=10). The paper gives no KL weight, so 0.01 is our own choice.

### 2. Handling scratches: local and global branches

- A **local branch** cleans noise, blur and fading.
- A **global branch** with a **partial nonlocal block** fills damaged areas using information from undamaged areas.
- A **scratch detector** (U-Net with focal loss) produces the damage mask `m`.
- The two branches are combined as `F = (1 − m) · local + m · global`.

### 3. Data

| Purpose | Data |
|---|---|
| Training | 5,000 PASCAL VOC 2012 images (4,500 train / 500 validation), damaged on the fly with a fixed seed |
| Test | 100 DIV2K validation images, damaged once with fixed seeds |
| "Real" photos | **A synthetic stand-in** (700 for training, 50 for testing), because we had no real old photos |

The damage generator creates scratch and paper textures, soft-edged holes, film grain and blur, and saves a mask of the defects.

### 4. Things to compare against

Pix2Pix, Deep Image Prior, and BM3D denoising followed by OpenCV Telea inpainting. (The plan was EdgeConnect, but we had no pretrained weights and no budget to train it.)

We also compare our own variants: **A** Pix2Pix, **B** latent with the local branch only, **C** local + global, **D** local + global without mask-guided fusion.

### 5. A web app, logging and tests

The Streamlit app has three tabs:

- **Old Photo Restoration**
  - *Single photo:* upload, crop, rotate or flip, touch up the damage mask with a brush, restore, compare with a zoomable before/after slider, and download as PNG or JPEG.
  - *Compare engines:* run several engines on the same photo and mask, with timings.
  - *Batch:* up to 20 photos at once, downloaded as one ZIP.
  - *History:* your last 8 results in the current session.
- **Results:** the saved evaluation tables and figures.
- **About and Limitations.**

It accepts common image formats up to 25 MB (HEIC needs `pip install pillow-heif`). AI engines work at up to 512 px on the long side. Engines without weights are hidden. Settings can be saved and loaded as JSON.

Logging is set up in one place, `src/logging_config.py`. It writes rotating files to `logs/`, masks secrets, e-mail addresses and your home folder, and the app never logs uploaded file names or image content. You can change it in `configs/base.yaml` or with `PHOTOREVIVE_LOG_*` environment variables, for example `PHOTOREVIVE_LOG_LEVEL=DEBUG`.

The project has 328 tests.

---

## R: Result (what we got)

### Synthetic test (100 DIV2K images, 256×256)

Higher is better for PSNR and SSIM. Lower is better for LPIPS and FID.

| Method | PSNR | SSIM | LPIPS | FID |
|---|---|---|---|---|
| Damaged input | 21.33 | 0.677 | 0.402 | 147.8 |
| **A: Pix2Pix** | **24.11** | **0.769** | **0.238** | **104.0** |
| BM3D + Telea (true masks) | 23.29 | 0.696 | 0.372 | 153.6 |
| Deep Image Prior | 20.04 | 0.589 | 0.522 | 205.2 |
| B: latent, local only | 19.47 | 0.619 | 0.322 | 179.3 |
| C: local + global (detector masks) | 19.94 | 0.628 | 0.314 | 177.0 |
| D: no mask fusion (detector masks) | 19.70 | 0.629 | 0.311 | 177.1 |

**What this tells us**

- **Pix2Pix wins on every metric.** Our latent pipeline did not beat it with the training time we had.
- **We know the main bottleneck.** The first VAE2 could rebuild even *clean* images at only 22.37 dB, which limited every latent variant.
- **The global branch helps.** C beats B by about 0.5 dB, and by about 0.9 dB when every image has all four defects.
- **Latent alignment works.** The gap between the real-side and synthetic-side latents fell from 1.27 to 0.73 (measured on the stand-in photos).
- **The scratch detector is only fair.** At the default threshold of 0.3: precision 0.68, recall 0.70, F1 0.69, IoU 0.53. The threshold was picked on the test images, so this is slightly optimistic.

### Work in progress: a better VAE2

We trained VAE2 further with a lower KL weight (`vae2_v2`). Its clean-image rebuild improved from **22.37 dB / 0.789** to **24.37 dB / 0.868** (PSNR / SSIM). The mapping networks still need to be retrained and evaluated on it ([scripts/run_mapping_v2.sh](scripts/run_mapping_v2.sh)), so **the table above uses the original models**. Progress is tracked in [todo.md](todo.md).

### Where it falls short

- **Real photos:** we tried one damaged real photograph informally. The result was poor: creases stayed and faces got smeared. Creases and folds are not part of our synthetic damage, and there is no face-specific model.
- On the stand-in photos, the latent models removed sepia and fading that other methods kept. Treat this as a hint only, since those photos are synthetic.
- Training was much shorter than in the paper, with one run per model and a limited GPU.
- FID on 100 images is noisy.
- The 15-person user study has not been run. The tool for it is ready.
- The detector was never fine-tuned on real, annotated photos.

Full analysis: [docs/REPORT.md](docs/REPORT.md). Final report: [Revive_AI_Project_Report.pdf](Revive_AI_Project_Report.pdf).

---

## Getting Started

### Installation

You need Python 3.12 and a CUDA GPU. Install the CUDA build of PyTorch first. Other packages can silently replace it with a CPU build, so check afterwards.

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

Datasets and model weights are **not** in the repository. Put the PASCAL VOC 2012 and DIV2K zips in `Dataset/`. The scripts read them without changing them. Train the models (step 2 below) to create the weights in `checkpoints/`.

### Usage

Run everything from the repository root.

```bash
# 1. Prepare data
python scripts/prepare_data.py             # VOC 4,500/500 split + DIV2K validation
python scripts/make_test_set.py            # damage the test set once, with fixed seeds
python scripts/make_standin_real.py        # stand-in for real photos

# 2. Train
python -m src.train.train_pix2pix --epochs 20 --decay-epochs 10
python -m src.train.train_vae --which vae2 --epochs 10 --decay-epochs 5
python -m src.train.train_vae --which vae1 --epochs 10 --decay-epochs 5   # --no-latent-disc turns off the discriminator
python -m src.train.train_scratch --epochs 6 --decay-epochs 3
sh scripts/run_mapping_seq.sh              # mapping variants B, C, D

# Optional: improved VAE2, then mapping on top of it
python -m src.train.train_vae --which vae2 --init vae2 --name vae2_v2 --kl-weight 0.001 --epochs 10 --decay-epochs 5
python scripts/vae_roundtrip.py --vae1 vae1 --vae2 vae2_v2
sh scripts/run_mapping_v2.sh

# 3. Restore and evaluate
python -m src.detect --in-dir datasets/real_standin/test --out-dir outputs/masks/real
python -m src.infer --in-dir datasets/div2k_test/x --out-dir outputs/ours_full/synthetic --t map_full --masks outputs/masks/synthetic_detected
python -m src.baselines.infer_pix2pix --in-dir datasets/div2k_test/x --out-dir outputs/pix2pix/synthetic
python -m src.baselines.run_baselines --method dip --in-dir datasets/div2k_test/x --out-dir outputs/dip/synthetic
python scripts/run_eval.py                 # writes outputs/results.csv
sh scripts/run_full_defects.sh             # all four defects on every image
python scripts/make_report_assets.py       # figures and tables in outputs/report/

# 4. Test
python -m pytest tests -q
```

### Run the web app

```bash
streamlit run Streamlit_Frontend.py
```

By default the server only listens on `localhost`. To open it from another device, remove `server.address` in `.streamlit/config.toml`.

### User study

```bash
python -m src.eval.user_study build --methods input pix2pix ours_full   # blind, shuffled material + private key.json
python -m src.eval.user_study tabulate                                  # summarises the filled-in responses.csv
```

---

## Project Structure

```
Streamlit_Frontend.py      web app entry point
app/                       web app UI
  common.py                shared state and sidebar
  restore_tab.py           restoration tab
  info_tabs.py             results and about tabs
  components.py            bridge to the JavaScript widgets
  static/                  compare_viewer.js, mask_editor.js
src/
  data/                    datasets
  degrade/                 synthetic damage and defect masks
  models/                  pix2pix, vae, mapping, pnl (partial nonlocal block), unet_scratch
  train/                   training scripts and losses
  eval/                    metrics, evaluation, user study
  baselines/               DIP, BM3D + inpainting, Pix2Pix inference
  infer.py                 restore images (VAE1 -> T -> VAE2)
  detect.py                scratch detector -> masks
  restoration_service.py   restoration logic used by the web app
  logging_config.py        central logging
  utils.py                 shared helpers
scripts/                   data prep, test sets, training runs, evaluation, report figures
tests/                     pytest suite
configs/                   base.yaml, real_photos.csv
.streamlit/config.toml     theme and server settings
docs/REPORT.md             full implementation report
GEN_AI_Implementation/     step-by-step plan, one README per step
CONTRACT.md                shared interfaces between modules
todo.md                    progress tracker
Revive_AI_Project_Report.pdf, GenAi_Project_Proposal.pdf, Research_Paper.pdf
```

`Dataset/`, `datasets/`, `outputs/`, `checkpoints/` and `logs/` are git-ignored.

## References

1. Z. Wan et al., "Bringing Old Photos Back to Life," CVPR 2020, pp. 2747–2757. arXiv:2004.09484.
2. Microsoft, official code: https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life
