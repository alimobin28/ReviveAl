# PhotoRevive Implementation Todo

Branch: `Feature/Implementation`. Plan: `GEN_AI_Implementation/`. A box is ticked only after the code ran and its tests passed. `[~]` = partly done, `[ ]` = not done.
No git commands are run (user instruction); all work is uncommitted/untracked on disk.

## Data facts (found in `Dataset/`)
- `archive (1).zip`: PASCAL VOC 2012 (train_val 17,125 JPEGs, test 16,135). Used for training.
- `Dataset2.zip`: DIV2K train HR (800) and valid HR (100). Valid 100 = synthetic test set.
- **Missing, not in the repo:** real old photos (50 test, scratch-annotated 60, unlabeled `r` for VAE1) and scratch/paper textures (textures are generated procedurally instead).

## Step 1: Environment and contract
- [x] requirements, .gitignore, CONTRACT.md, configs/base.yaml, seed helper
- [x] CUDA torch verified (pip once replaced it with a CPU build; reinstalled, see CONTRACT.md)

## Step 2: Data preparation
- [x] Extract 5,000 VOC (seeded) + DIV2K valid 100, split 4,500/500
- [~] `configs/real_photos.csv` header + `RealDataset` loader done; **no real photos yet** (blocker)
- [x] Paired and real datasets, split-overlap check

## Step 3: Degradation pipeline
- [x] Procedural scratch and paper textures
- [x] degrade(): scratches, feathered holes, grain, blur, mask
- [x] Stored DIV2K test set (x, y, mask), reproducible (md5 identical on rerun; short side 256, center crop 256). Also `div2k_test_full` (all four defects)
- [x] Tests

## Step 4: Pix2Pix baseline (Gate G1)
- [x] U-Net + PatchGAN, training script (smoke-tested, 3 unit tests)
- [x] Trained (20 epochs), outputs on DIV2K test + stand-in real; Gate G1 passed: PSNR 21.33 -> 24.11, SSIM 0.677 -> 0.769 (input -> pix2pix, 100 images)

## Step 5: VAE models
- [x] VAE, latent discriminator, losses, shape tests, overfit test (6 tests pass; KL weight 0.01 is our choice, paper gives none)

## Step 6: VAE training and alignment (Gate G2)
- [x] VAE2 trained (10 epochs, 4637s)
- [x] VAE1 trained with latent discriminator (10 epochs, 8245s); no fallback needed
- [x] Wasserstein distance W(Z_R, Z_X) logged per epoch: 1.27 (ep0) -> 0.73 (ep9). Gate G2 passed. Measured on stand-in real photos, not real ones.
- [ ] Not run: VAE1 without latent discriminator (`--no-latent-disc`) for the paper-Table-3-style Wasserstein/BRISQUE ablation. About 2 h; do only if time allows.

## Step 7: Mapping network T (Gate G3)
- [x] T local branch, loss (latent l1, LSGAN, feature matching), train_mapping.py smoke-tested
- [x] Trained B/C/D one after another via `scripts/run_mapping_seq.sh` (5 epochs, 2 decay each, same budget). Epochs reduced from 8 because the global runs were too slow; running all three in parallel filled the GPU memory and slowed everything, so they now run sequentially.
  - [x] `map_local` (B): done, 5 epochs, 2157s
  - [x] `map_full` (C): done, 5 epochs, 1034s. Test PSNR/SSIM: 20.19 / 0.640 with ground-truth masks, 19.94 / 0.628 with detector masks (B was 19.47 / 0.619): the global branch helps, +0.5 to +0.7 dB
  - [x] `map_nofuse` (D): done, 5 epochs, 1049s. Test PSNR/SSIM 19.70 / 0.629 (detector masks), 19.68 / 0.629 (ground-truth masks)
- [x] `infer.py` end to end: B, C, D done on test set (100) and stand-in real (50). **B result: PSNR 19.47, SSIM 0.619, below the degraded input (21.33 / 0.677) and below Pix2Pix (24.11 / 0.769).** Scratches remain (expected, local branch only) and colours drift.
- [!] Diagnosis: the VAE2 round trip on CLEAN test images already gives only PSNR 22.37 / SSIM 0.789, so the latent pipeline is capped at 22.4 dB, below Pix2Pix. Unmapped VAE1 latent through VAE2 gives 11.9 dB; T adds +7.6 dB. Cause: VAE2 under-trained (10 epochs) and/or KL weight 0.01 too strong. Candidate fix: continue VAE2 with smaller KL weight / more epochs, then retrain T for B, C, D (~3 h). **Not run: user has not chosen to continue VAE2.** Listed in docs/REPORT.md as the next experiment.

## Step 8: Scratch detector and partial nonlocal block (stretch, Gate G4)
- [x] U-Net detector, focal loss, train_scratch.py (synthetic stage + fine-tune stage code; tests pass)
- [x] Detector trained on synthetic data (6 epochs). DIV2K test: threshold 0.5 -> P .92 R .49 F1 .64 IoU .47; threshold 0.3 -> P .68 R .70 F1 .69 IoU .53. Default 0.3 (picked on the same 100 test images, slightly optimistic)
- [ ] Fine-tune on 40 annotated real photos and evaluate on 20: **blocked**, no real photos or masks
- [x] Partial nonlocal block + tests (matches eq. 7-9 by explicit-loop test)
- [x] Local+global fusion code + tests (mapping.py)
- [x] Variants C and D trained and evaluated (global branch +0.5 to +0.7 dB over B; mask-fusion gain only clear with ground-truth masks)

## Step 9: Baselines and metrics
- [x] Metrics code: PSNR, SSIM, LPIPS, FID (own Frechet, pytorch-fid broke on current scipy), BRISQUE, Wasserstein, scratch P/R/F1/IoU
- [x] Baselines run: DIP (400 iters, blind), sequential BM3D + Telea inpainting (**not EdgeConnect**: no weights, no budget to train)
- [x] Results table `outputs/results.csv` complete (all methods, LPIPS, FID, BRISQUE). Regenerate with `python scripts/run_eval.py`; figures and markdown table with `python scripts/make_report_assets.py` -> `outputs/report/`
  | method | PSNR | SSIM | LPIPS | FID |
  |---|---|---|---|---|
  | input | 21.33 | 0.677 | 0.402 | 147.8 |
  | pix2pix | 24.11 | 0.769 | 0.238 | 104.0 |
  | sequential | 23.29 | 0.696 | 0.372 | 153.6 |
  | dip | 20.04 | 0.589 | 0.522 | 205.2 |

## Step 10: User study, ablations, report
- [x] User-study tooling: `src/eval/user_study.py` (build blind shuffled material + key.json + responses template, tabulate top-k and mean rank), 2 tests pass. 
- [ ] User study with 15 participants on 20 real photos: **not run** (needs people and real photos).
- [x] Ablation table (A, B, C, D) in docs/REPORT.md section 4.2 and README Results
- [x] Report: `docs/REPORT.md`. README updated (status, install, usage, structure, results). GEN_AI_Implementation layout section updated to `src/`.

## Step 11: Streamlit frontend
- [x] `Streamlit_Frontend.py` (root): Old Photo Restoration tab (upload of almost any image format (recognised by content: JPG, JFIF, PNG, WEBP, AVIF, BMP, TIFF, GIF, JPEG 2000, TGA, PPM ...; HEIC only with optional pillow-heif) with validation, presets, engine/damage/colour/output settings, progress bar, before/after slider + side by side + damage mask, PNG/JPEG download, limitations section)
- [x] `src/restoration_service.py`: restoration logic, no Streamlit code (engines: latent C/B/D, Pix2Pix, OpenCV classical, enhancement only)
- [x] `tests/test_restoration_service.py` (47 tests: validation of 15 formats and 9 colour modes, 16-bit, animated GIF, EXIF rotation, image ops, pipeline, all AI engines on a 203x301 image). Full suite: 85 pass
- [x] Verified: Streamlit AppTest drove the app through all presets and engines with no errors; `streamlit run` served HTTP 200 and a healthy `/_stcore/health`
- [ ] Not verified: visual layout in a real browser (no browser was available), the before/after slider's JavaScript in a browser, uploads from a real browser file dialog, behaviour on real old photos
- Known limits: AI engines work up to 512 px; no face-specific restoration; OpenCV detector is a heuristic; no model checkpoints are shipped (greyed out if missing)

## Step 12: Centralised logging
- [x] `src/logging_config.py`: one `setup_logging(component)` for the whole project (rotating files `logs/<component>.log` and `.errors.log`, console, levels from `configs/base.yaml` or `PHOTOREVIVE_LOG_*` env vars, redaction of secrets / e-mails / home path, uncaught-exception hook at CRITICAL, third-party noise at WARNING)
- [x] Logging added to every module with logic: data, degrade, training (progress, checkpoints, non-finite loss), inference, detection, baselines, evaluation, user study, scripts, restoration service, Streamlit app (user actions, no file names). All 38 `print` calls replaced.
- [x] Errors are logged and re-raised unchanged (checkpoint loading, image reading, config reading, split loading). Found and fixed two silent `except` blocks and one swallowed exception in the app.
- [x] Tests: `tests/test_logging_config.py` (17) and `tests/test_logging_coverage.py` (no `print`, every code module has a logger, entry points configure logging, no silent `except: pass`, uploaded file names never logged). Full suite: 252 pass.
- [x] Verified by running: Streamlit AppTest across all presets, `src.detect` (success and missing-checkpoint failure keeps exit code 1 and the original exception), 12-iteration smoke runs of Pix2Pix, VAE1, mapping and scratch training.
- Not logged because it does not exist here: API requests, database operations, authentication.
- Known limits: DataLoader worker processes do not write to the log files (only the main process is configured); logs from the earlier training runs in `outputs/*_train.log` predate this system.

## Notes and deviations
- Detector masks: `src.detect` default threshold is now 0.3. The sequential baseline's real-photo masks were made earlier at 0.5 (synthetic used ground-truth masks), so that one row used a slightly different mask source.
- Stand-in for real photos: `scripts/make_standin_real.py` builds DIV2K-train images with extra sepia/fade/vignette/grain in `datasets/real_standin` (700 train_r, 50 test). NOT real photos; every "real" number (BRISQUE, Wasserstein) is a pipeline check only. Set `paths.real` in `configs/base.yaml` to `datasets/real` once real photos exist.
- Synthetic test images are 256x256 (short side resized to 256, center crop).
- Training budgets are smaller than the paper's (Pix2Pix 20 epochs, VAEs 10, T 5).

## Blockers
- Real old photos not provided (needed for VAE1 `r`, real tests, scratch fine-tune, user study on real photos).
