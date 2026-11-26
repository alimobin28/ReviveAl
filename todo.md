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
- [~] Real browser: the user ran the app and uploaded a photo; the screenshot shows the settings, result and comparison view rendering. Not confirmed: slider dragging, download, other screen sizes.
- [x] Tried on one damaged real photo (informal): **poor result**, creases not removed, faces smeared. Recorded in docs/REPORT.md 4.8. Fix needs crease/fold degradation and retraining (not done).
- Known limits: AI engines work up to 512 px; no face-specific restoration; OpenCV detector is a heuristic; no model checkpoints are shipped (greyed out if missing)

## Step 12: Centralised logging
- [x] `src/logging_config.py`: one `setup_logging(component)` for the whole project (rotating files `logs/<component>.log` and `.errors.log`, console, levels from `configs/base.yaml` or `PHOTOREVIVE_LOG_*` env vars, redaction of secrets / e-mails / home path, uncaught-exception hook at CRITICAL, third-party noise at WARNING)
- [x] Logging added to every module with logic: data, degrade, training (progress, checkpoints, non-finite loss), inference, detection, baselines, evaluation, user study, scripts, restoration service, Streamlit app (user actions, no file names). All 38 `print` calls replaced.
- [x] Errors are logged and re-raised unchanged (checkpoint loading, image reading, config reading, split loading). Found and fixed two silent `except` blocks and one swallowed exception in the app.
- [x] Tests: `tests/test_logging_config.py` (17) and `tests/test_logging_coverage.py` (no `print`, every code module has a logger, entry points configure logging, no silent `except: pass`, uploaded file names never logged). Full suite: 252 pass.
- [x] Verified by running: Streamlit AppTest across all presets, `src.detect` (success and missing-checkpoint failure keeps exit code 1 and the original exception), 12-iteration smoke runs of Pix2Pix, VAE1, mapping and scratch training.
- Not logged because it does not exist here: API requests, database operations, authentication.
- Known limits: DataLoader worker processes do not write to the log files (only the main process is configured); logs from the earlier training runs in `outputs/*_train.log` predate this system.

## Step 13: Remaining-work pass
- [x] All 9 method variants evaluated on `div2k_test_full` (all four defects): `sh scripts/run_full_defects.sh` -> `outputs/results_div2k_test_full.csv`. Pix2Pix best (22.50 dB); C over B +0.90 dB (detector masks). Single-defect sets not evaluated.
- [x] Fixed `scripts/run_eval.py --test`: it compared the standard-set predictions against the other set's ground truth and overwrote `results.csv`. Main `results.csv` confirmed unchanged by the new run.
- [x] README and docs/REPORT.md updated: test count (252), web app, logging, heavier-damage results, real-photo failure

## Step 14: Paper-aligned work that needs no user input (in progress)

Paper check (2026-11-26, from the paper text): 14.1 "lr 0.0002 for the first 100 epochs, with linear decay"; 14.2 "we solely train the parameters of the latent mapping network T and fix the two VAEs"; 14.3 PSNR/SSIM/LPIPS/FID (Table 1) and BRISQUE (Table 3); 14.4 Table 3 rows Pix2Pix, VAEs, VAEs-TS, full model with Wasserstein and BRISQUE. Difference: in the paper's VAEs-TS row the VAEs are NOT fixed while the mapping is learned; our run without the latent discriminator keeps them fixed, so it approximates that row and the report must say so.

Scope: only work that follows the paper (Wan et al., CVPR 2020) and can be done with the data, code and GPU already here. Removed because the paper does not do it: crease/fold/tear damage, single-defect test sets, retraining the detector, Pix2Pix or VAE1 on new damage. Not included because they need you: real photos, annotated masks, user study, browser checks, any git command, and the official pretrained model (a download that the proposal keeps as an external reference only).

Rules for every phase: the stored test sets `datasets/div2k_test` and `datasets/div2k_test_full` are not changed, so the numbers already in docs stay reproducible. New models get new checkpoint names (`*_v2`) and replace the current ones only if the gate in 14.3 is passed. Each phase ends with `python -m pytest tests -q` green, its numbers written into this file, and logs in `logs/`. New scripts call `setup_logging` and use no `print` (enforced by `tests/test_logging_coverage.py`).

### 14.0 Safety copy (5 min)
- [x] Copy `checkpoints/*.pth` to `checkpoints/v1/` and `outputs/results*.csv` to `outputs/v1/`. Nothing is deleted at any later step.
- Done when: the 7 checkpoints and 2 CSV files exist in the `v1` folders with identical sizes.

### 14.1 Longer VAE2 training (~1.5 to 2 h)
Paper: VAEs trained for 100 epochs plus linear decay; we trained 10. VAE2 reconstructs clean images at only 22.37 dB, which caps every latent variant (REPORT 4.3). The paper gives no KL weight, so the value stays our choice.
- [x] `src/train/train_vae.py`: add `--init <checkpoint>` to continue from existing weights (load the `vae` state dict; optimizers start fresh).
- [x] `scripts/vae_roundtrip.py` (reproduces REPORT 4.3: vae2 clean 22.37 / 0.789, vae1 degraded 23.88 / 0.829, no T 11.88 / 0.287): the round-trip measurements from REPORT 4.3 as a reusable script (VAE2 on clean, VAE1 on degraded, VAE1 into VAE2 without T), so before and after are measured the same way.
- [x] Train `vae2_v2` (done, 5620 its, 1344 s): `--init vae2 --kl-weight 0.001 --epochs 10 --decay-epochs 5`.
- Gate G-VAE2: keep `vae2_v2` only if the clean round trip beats 22.37 dB PSNR and 0.789 SSIM; otherwise try one more run with `--kl-weight 0.0001`; if that also fails, keep `vae2` and record the result.
- Done when: round-trip table for `vae2` and `vae2_v2` written here and in REPORT.
- **G-VAE2 PASSED.** Clean round trip: vae2 22.37 / 0.789 -> vae2_v2 **24.37 / 0.868** (vae1 into vae2_v2 without T: 12.15 / 0.313).

### 14.2 Retrain mapping T on the better VAE2 (~1 to 1.5 h, one job at a time)
Paper: T is trained with both VAEs frozen, so a new VAE2 means a new T. Only runs if G-VAE2 passed.
- [~] (running via `scripts/run_mapping_v2.sh`) `map_local_v2`, `map_full_v2`, `map_nofuse_v2`: 5 epochs each (same budget as v1), `--vae1 vae1 --vae2 vae2_v2`, one after another (parallel runs filled GPU memory last time).
- Done when: 3 new checkpoints, logs in `logs/train_map_*_v2.log`, no non-finite-loss errors.

### 14.3 Evaluate v2 and decide (~1 h)
Paper metrics only: PSNR, SSIM, LPIPS, FID on synthetic data; BRISQUE on (stand-in) real photos.
- [ ] Run B, C, D with the `_v2` checkpoints (`src.infer --vae2 vae2_v2 --t map_*_v2`) on `div2k_test` and `div2k_test_full`, and on the stand-in photos for BRISQUE. Evaluate with `scripts/run_eval.py`.
- Gate G-v2: promote v2 (copy to the standard names used by the app) only if C_v2 beats C_v1 in PSNR on both `div2k_test` and `div2k_test_full`. Otherwise keep v1 in the app and report v2 as a negative result.
- Done when: v1 vs v2 table in REPORT with the gate decision written down.

### 14.4 Latent ablation, paper Table 3 style (~2.5 h)
Paper Table 3 compares Pix2Pix, VAEs, VAEs with two-stage training, and the full model (with latent discriminator), using the Wasserstein distance between Z_R and Z_X and BRISQUE.
- [ ] `vae1_nolat`: `train_vae --which vae1 --no-latent-disc --epochs 10 --decay-epochs 5` (same budget as `vae1`).
- [ ] Report W(Z_R, Z_X) per epoch for VAE1 with and without the latent discriminator (our versions of the rows "VAEs-TS" and "full model").
- [ ] Train `map_full_nolat` on `vae1_nolat` (5 epochs) and report BRISQUE on the stand-in photos next to `map_full`.
- Done when: the table is in REPORT, marked as not numerically comparable to the paper (different distance definition, stand-in instead of real photos).

### 14.5 Docs and app (~1 h)
- [ ] REPORT: VAE2 round trip, v1 vs v2, latent ablation; update Summary, Limitations and "Not done".
- [ ] README: new commands (`--init`, `vae_roundtrip.py`), results headline, test count.
- [ ] App: if v2 is promoted, the app picks it up through the standard checkpoint names; no UI change.
- [ ] This file: tick boxes with numbers.

### Expected total
About 6 to 8 h of mostly unattended GPU time plus about 2 h of coding and checks. Estimates come from earlier runs on this GPU when it was shared between jobs; not measured for single jobs.

### Risks
- A better VAE2 may still not reach Pix2Pix: the bound moves only if the round trip improves.
- Nothing here addresses the real-photo failure from REPORT 4.8 (creases, smeared faces); the paper handles that with real photos, which we do not have.
- One training run per model: differences under about 0.2 dB are not reliable.

## Step 15: Web app upgrade
- [x] UI split into `app/` (`common.py`, `restore_tab.py`, `info_tabs.py`, `components.py`, `static/*.js`); `Streamlit_Frontend.py` is a small entry point. New logic only in `src/restoration_service.py`. No model, training or evaluation code changed for this step.
- [x] Sidebar settings with help text, preset descriptions, reset, JSON export/import with strict validation; stale-result notice
- [x] Crop / rotate / flip; processing-resolution display and 512 px AI warning
- [x] Comparison viewer: starts in the middle, mouse / touch / keyboard, fits portrait and landscape, synchronised zoom and pan
- [x] Mask editor: add / erase, brush size, undo, reset to detected, clear, apply; the applied mask goes to the engines. No new dependency
- [x] Compare engines, batch with ZIP, session history (8), Results tab, About and Limitations tab
- [x] `.streamlit/config.toml`: light + dark theme, no usage statistics, no tracebacks, 25 MB uploads, localhost only
- [x] Each network loaded once (VAE pair shared by mapping variants; test checks outputs equal the plain loader)
- [x] Verified: 328 tests (GPU and GPU-hidden); AppTest over tabs, modes, all 6 engines and presets; missing-weights AppTest (only OpenCV and enhancement engines offered, restore works); Playwright + headless Edge on a CPU server: 41 end-to-end checks and 7 settings checks, no page errors, no requests to external hosts; screenshots of light, dark, 390 px wide viewed
- [x] Bugs found by that testing and fixed: dark mode was locked to light; the settings-import message was hidden inside a collapsed expander
- [ ] Not verified: real phone or tablet (touch was emulated, single tap only), pinch zoom, Ctrl+wheel zoom, Firefox and Safari, screen reader, measured colour contrast, real CUDA out-of-memory, a browser run with the app on GPU
- Known limits: painting the mask needs a pointer (keyboard can only switch tools, change brush size and undo); batch uses the automatic mask and no crop; history keeps single-photo results only and is lost on reload

## Notes and deviations
- Detector masks: `src.detect` default threshold is now 0.3. The sequential baseline's real-photo masks were made earlier at 0.5 (synthetic used ground-truth masks), so that one row used a slightly different mask source.
- Stand-in for real photos: `scripts/make_standin_real.py` builds DIV2K-train images with extra sepia/fade/vignette/grain in `datasets/real_standin` (700 train_r, 50 test). NOT real photos; every "real" number (BRISQUE, Wasserstein) is a pipeline check only. Set `paths.real` in `configs/base.yaml` to `datasets/real` once real photos exist.
- Synthetic test images are 256x256 (short side resized to 256, center crop).
- Training budgets are smaller than the paper's (Pix2Pix 20 epochs, VAEs 10, T 5).

## Blockers
- Real old photos not provided (needed for VAE1 `r`, real tests, scratch fine-tune, user study on real photos).
