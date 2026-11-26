# PhotoRevive: Implementation Report

Latent-space triplet domain translation for old photo restoration, after Wan et al., *Bringing Old Photos Back to Life* (CVPR 2020).
Authors: Ali Mobin (23K-0622), Usman Ahmed (23K-0820), Asfand Ahmed (23K-0698).

## 1. Summary

We implemented the paper's architecture from scratch in PyTorch: a synthetic degradation pipeline, a Pix2Pix baseline, two VAEs with a latent adversarial discriminator, a latent mapping network with a local branch and a mask-guided global branch (partial nonlocal block), a scratch detector, two further baselines, a metric suite and user-study tooling. A Streamlit web app and project-wide logging were added on top. All parts run end to end and the 328 automated tests pass.

Main findings, all on a synthetic test set of 100 DIV2K images:

- The pixel-space Pix2Pix baseline is the best method on every metric. **Our latent pipeline does not beat it** at our training budget.
- The latent pipeline is capped by the quality of VAE2: it reconstructs *clean* test images at only 22.4 dB PSNR, below Pix2Pix's 24.1 dB on the degraded ones.
- Inside the latent family, the global branch with the partial nonlocal block helps (+0.5 to +0.7 dB over local only), which agrees with the direction of the paper's ablation.
- The latent alignment works: the Wasserstein distance between real-domain and synthetic-domain latents fell from 1.27 to 0.73 during VAE1 training.
- **No real photo dataset was available.** All measured "real photo" results use a synthetic stand-in. They test the pipeline and say nothing about real-photo quality. In one informal try on a damaged real photograph in the web app, the result was clearly poor (section 4.8).

## 2. What was built

| Component | Where | Notes |
|---|---|---|
| Degradation pipeline | `src/degrade/degrade.py` | Procedural scratch and paper textures (none were provided), scratch blending (add, lighten, screen), feathered holes showing paper, film grain, blur, binary defect mask |
| Datasets | `src/data/datasets.py`, `scripts/` | 5,000 VOC images (4,500 train / 500 val), 100 DIV2K validation images corrupted once with fixed seeds |
| Pix2Pix baseline (variant A) | `src/models/pix2pix.py` | U-Net generator, PatchGAN, LSGAN + 100 x l1 |
| VAE1 / VAE2 | `src/models/vae.py` | Same architecture; latent `[B,64,64,64]` for a 256x256 image (our choice, the paper does not give it) |
| Latent discriminator `D_R,X` | `src/models/vae.py`, `src/train/losses.py` | LSGAN on latents, encoder trained with flipped labels |
| Mapping network T | `src/models/mapping.py` | Residual blocks; optional global branch; fusion `(1-m) * local + m * global` |
| Partial nonlocal block | `src/models/pnl.py` | Eq. 7-9. A test checks it against an explicit loop version of the formula |
| Scratch detector | `src/models/unet_scratch.py`, `src/train/train_scratch.py` | U-Net, focal loss |
| Baselines | `src/baselines/` | Deep Image Prior; BM3D + OpenCV Telea inpainting |
| Metrics | `src/eval/` | PSNR, SSIM, LPIPS, FID, BRISQUE, latent Wasserstein, scratch precision/recall/F1/IoU |
| User study tooling | `src/eval/user_study.py` | Blind shuffled material, private key, tabulation |
| Web app | `Streamlit_Frontend.py`, `src/restoration_service.py` | Upload (most image formats), AI / OpenCV / enhancement-only engines, before/after comparison, PNG or JPEG download |
| Logging | `src/logging_config.py` | Central configuration, rotating files in `logs/`, redaction of secrets and the home path; uploaded file names are not logged |

Loss weights follow the paper: alpha = 10 (VAE l1), lambda1 = 60 (latent l1 in T), lambda2 = 10 (feature matching). The paper gives no KL weight; we used 0.01.

## 3. Setup and deviations

Training budget (limited GPU, one RTX 4000 Ada shared between jobs):

| Model | Epochs | Paper |
|---|---|---|
| Pix2Pix | 20 (10 + 10 decay) | 100 + decay |
| VAE2, VAE1 | 10 each (5 + 5 decay) | 100 + decay |
| Mapping T (B, C, D) | 5 each (3 + 2 decay), same budget | 100 + decay |
| Scratch detector | 6 (3 + 3 decay) | not stated |

Deviations from the proposal and the paper:

1. **No real photos.** The proposal needs 50 real test photos, about 60 annotated for the detector, and unlabeled real photos for VAE1. None were in the repository. A stand-in was built from DIV2K training images (`scripts/make_standin_real.py`): the same degradation plus sepia, color fading, vignette and different grain, 700 for VAE1 training and 50 held-out for testing. Every "real" number below (BRISQUE, latent gap) is measured on it.
2. **Detector not fine-tuned on real photos** (no annotated photos). It was trained on synthetic data only.
3. **Sequential baseline** is BM3D plus Telea inpainting, not BM3D plus EdgeConnect: there are no pretrained weights and no budget to train it.
4. **Test images are 256x256** (short side resized to 256, centre crop), the training crop size.
5. **Mapping epochs cut from 8 to 5** after running three jobs in parallel filled the GPU memory and slowed all of them. The three variants then ran one after another with identical budgets.
6. **No latent-discriminator ablation.** Only VAE1 with `D_R,X` was trained, so the paper's Table 3 style comparison (Pix2Pix, VAEs, two-stage, full) was not run. The fallback was not needed.
7. **Single training run per model**, no repeated seeds, so small differences below are not statistically established.
8. **User study not run.** The tooling exists and is tested; no participants were recruited.
9. Detector threshold 0.3 was chosen on the same 100 test images it is evaluated on, which is slightly optimistic.

## 4. Results

### 4.1 Synthetic test (100 DIV2K images, clean reference)

| Method | PSNR | SSIM | LPIPS | FID |
|---|---|---|---|---|
| Input (degraded) | 21.33 | 0.677 | 0.402 | 147.8 |
| **A: Pix2Pix** | **24.11** | **0.769** | **0.238** | **104.0** |
| Sequential BM3D + Telea (ground-truth masks) | 23.29 | 0.696 | 0.372 | 153.6 |
| DIP (blind, 400 iterations) | 20.04 | 0.589 | 0.522 | 205.2 |
| B: latent, local branch only | 19.47 | 0.619 | 0.322 | 179.3 |
| C: local + global, detector masks | 19.94 | 0.628 | 0.314 | 177.0 |
| C: local + global, ground-truth masks | 20.19 | 0.640 | 0.299 | 169.6 |
| D: no mask fusion, detector masks | 19.70 | 0.629 | 0.311 | 177.1 |
| D: no mask fusion, ground-truth masks | 19.68 | 0.629 | 0.310 | 177.0 |

FID on 100 images is noisy. The paper's Table 1 is a reference only: data, resolution and compute differ.

### 4.2 Ablation (A to D)

Numbers in this section refer to the standard test set (4.1); section 4.7 repeats the comparison with heavier damage.

- **A vs latent family:** Pix2Pix wins on all four metrics.
- **B to C (adding the global branch):** +0.47 dB (detector masks) and +0.72 dB (ground-truth masks) PSNR, LPIPS 0.322 to 0.314 / 0.299. The global branch helps.
- **C vs D (mask-guided fusion):** with ground-truth masks C is ahead (20.19 vs 19.68 dB). With detector masks the two are close (19.94 vs 19.70 dB, SSIM 0.628 vs 0.629, LPIPS 0.314 vs 0.311). Mask-guided fusion benefits from accurate masks, and our detector's masks are not accurate enough to show a clear gain. With one run each, this is not conclusive.
- All latent variants improve LPIPS over the input (0.31 to 0.32 vs 0.40) but are worse than the input on PSNR, SSIM and FID.

### 4.3 Why the latent pipeline falls short

| Measurement (100 test images) | PSNR | SSIM |
|---|---|---|
| VAE2 round trip on clean images `G_Y(E_Y(y))` | 22.37 | 0.789 |
| VAE1 round trip on degraded images | 23.88 | 0.829 |
| VAE1 encoder straight into VAE2 decoder, no T | 11.89 | 0.287 |
| Full pipeline, B | 19.47 | 0.619 |

The upper bound of any latent method here is VAE2's own reconstruction quality, 22.4 dB, which is below Pix2Pix. T adds about 7.6 dB over no mapping and reaches about 87% of that bound. The likely causes are the short VAE2 training (10 epochs against the paper's 100+) and the KL weight (0.01, our choice). Continuing VAE2 with a smaller KL weight and retraining T is the obvious next experiment (estimated 3 hours); it was not run.

### 4.4 Latent alignment

W(Z_R, Z_X) on held-out stand-in real and synthetic images during VAE1 training: epoch 0: 1.27, epoch 3: 0.98, epoch 6: 0.77, epoch 9: 0.73. The gap shrinks, as the paper reports. The Wasserstein distance here is the closed-form distance between Gaussians fitted to per-image channel mean and standard deviation of the latents, so it is not numerically comparable to the paper's Table 3.

### 4.5 Scratch detector (synthetic test, 100 images)

| Threshold | Precision | Recall | F1 | IoU |
|---|---|---|---|---|
| 0.5 | 0.92 | 0.49 | 0.64 | 0.47 |
| 0.3 (default) | 0.68 | 0.70 | 0.69 | 0.53 |

Recall is low at 0.5: thin scratches are missed. Real-photo evaluation (20 annotated photos) was not possible.

### 4.6 Stand-in "real" photos (50 images): pipeline check only

BRISQUE, lower is reported as better: input 44.5, Pix2Pix 23.7, sequential 55.8, DIP 61.4, B 2.98, C 4.25, D 4.13. **Do not read the latent models' scores as better restoration.** Their outputs are smooth and recoloured, and BRISQUE rewards smoothness; it measures quality statistics, not correct restoration.

Qualitative observation (figure `outputs/report/real_standin_comparison.png`, regenerated by `scripts/make_report_assets.py`): on the stand-in photos the latent models remove the sepia and fading, which the stand-in adds and the training degradation never included. Pix2Pix, DIP and BM3D leave the sepia cast. This matches the paper's argument that latent-space translation generalizes across the domain gap better than pixel-space translation. The latent outputs also show over-saturated colour, remaining pale blotches and some texture artifacts. Because the stand-in is synthetic, this is suggestive only.

### 4.7 Heavier damage: all four defects on every image

`datasets/div2k_test_full` holds the same 100 images with scratches, holes, grain and blur applied to **every** image (the standard set applies a random mix). Run with `sh scripts/run_full_defects.sh`.

| Method | PSNR | SSIM | LPIPS | FID |
|---|---|---|---|---|
| Input (degraded) | 18.74 | 0.624 | 0.501 | 179.4 |
| **A: Pix2Pix** | **22.50** | **0.714** | **0.316** | **128.8** |
| Sequential BM3D + Telea (ground-truth masks) | 20.89 | 0.605 | 0.480 | 196.2 |
| DIP (blind, 400 iterations) | 18.06 | 0.532 | 0.595 | 224.2 |
| B: latent, local branch only | 18.10 | 0.583 | 0.368 | 192.5 |
| C: local + global, detector masks | 19.00 | 0.594 | 0.360 | 187.2 |
| C: local + global, ground-truth masks | 19.25 | 0.606 | 0.349 | 183.4 |
| D: no mask fusion, detector masks | 18.45 | 0.592 | 0.357 | 187.7 |
| D: no mask fusion, ground-truth masks | 18.44 | 0.592 | 0.356 | 188.5 |

- Pix2Pix is still best on all four metrics.
- The global branch matters more here: C is +0.90 dB over B with detector masks and +1.15 dB with ground-truth masks (+0.47 and +0.72 dB on the standard set).
- Mask-guided fusion also matters more: C is ahead of D by 0.54 dB (detector masks) and 0.82 dB (ground-truth masks) in PSNR. LPIPS is close (0.360 vs 0.357 with detector masks).
- B and D fall below the degraded input in PSNR; C is slightly above it. All latent variants beat the input on LPIPS and are worse on SSIM and FID.
- In three inspected images (`outputs/report/full_defects_comparison.png`), C removes thin scratches better than B and D, while large holes leave visible blotches in the latent and Pix2Pix outputs.
- These are single training runs, and only two damage mixes were tested; single-defect sets were not evaluated.

### 4.8 One real photograph (informal, not a measurement)

One damaged real photograph (473x600, processed at 404x512) was run in the web app with the default preset (engine C). Wide horizontal creases were not removed, faces were smeared and lost detail, and there was a pink streak that may be a colour artifact (the original was not compared side by side for this). Likely reasons, not verified by experiment: creases and folds are not among the synthetic defects, the detector learned thin scratches and holes, VAE reconstruction is weak (section 4.3), and there is no face-specific component. Synthetic scores above should not be read as real-photo quality.

## 5. Limitations

- No real photo dataset: the central claim (generalization to real old photos) is unmeasured, and the one informal real-photo try was poor (4.8).
- Creases, folds and tears are not modelled by the synthetic degradation.
- The web app works at up to 512 px with the AI engines and has no face-specific restoration.
- Short training, one run per model, one GPU shared between jobs.
- VAE2 reconstruction quality limits the latent pipeline (section 4.3).
- Detector recall is modest and was tuned on the test images.
- GAN and VAE training can be unstable; we saw no collapse, but did not stress-test it.
- BRISQUE indicates quality, not correct restoration. FID on 100 images is noisy.
- The paper's known weakness on complex shading is not addressed.
- Synthetic degradation only approximates real damage.

## 6. Not done

Real-photo evaluation, detector fine-tuning on real photos, the user study with participants, EdgeConnect baseline, latent-discriminator ablation, repeated seeds, VAE2 improvement.

## 7. Reproduction

See the Usage section of the repository `README.md`. Training logs and sample grids were written to `outputs/`, weights to `checkpoints/` (both git-ignored). The main results table is regenerated by `python scripts/run_eval.py` and `python scripts/make_report_assets.py`; the heavier-damage table by `sh scripts/run_full_defects.sh` (written to `outputs/results_div2k_test_full.csv`). The web app starts with `streamlit run Streamlit_Frontend.py`; its logs go to `logs/app.log`.
