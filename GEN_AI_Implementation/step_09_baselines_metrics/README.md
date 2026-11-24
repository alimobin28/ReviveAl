# Step 9: Baselines and Metrics

**Stage 4 · Week 9 · Required**

## Goal
Run every method on identical inputs and compute all metrics with one script.

## Baselines
| Method | How |
|---|---|
| Pix2Pix | trained in step 4 |
| Deep Image Prior (DIP) | per-image optimisation, fixed iteration budget, same for all images |
| BM3D + EdgeConnect | BM3D denoise, then EdgeConnect inpaint with the defect mask. Use pretrained EdgeConnect where compute is short |
| Ours | variants B, C, D from steps 7–8 |

CycleGAN and operation-wise attention are dropped (documented deviation).

Use the same test inputs for all methods: 100 stored DIV2K degraded images and 50 real photos. Output layout: `outputs/<method>/{synthetic,real}/<id>.png`.

## Metrics

| Metric | Data | Notes |
|---|---|---|
| PSNR, SSIM | DIV2K synthetic only | needs clean reference |
| LPIPS | DIV2K synthetic only | distance to clean reference |
| FID | secondary | only 100 images, noisy, say so |
| Wasserstein distance | latents `Z_R` vs `Z_X` | from VAE1, as in paper Table 3 |
| BRISQUE | real photos | no-reference, indicates quality not correctness |
| Precision, recall, F1, IoU | scratch detector, 20 held-out photos | from step 8 |

No PSNR/SSIM on real photos: no ground truth.

## Tasks
1. Write `baselines/` wrappers so every method exposes `restore(image_dir, out_dir)`.
2. Write `eval/evaluate.py`: `evaluate(pred_dir, gt_dir) -> dict`, plus a driver that loops over methods and writes one CSV table.
3. Spot check 5 outputs per method for format problems (size, color range) before trusting numbers.
4. Compare with the paper's Table 1 as reference only. Data, resolution and compute differ, so do not claim to match it.

## Outputs
- `outputs/<method>/…` for every method, `outputs/results.csv`.

## Done when
- [ ] Every method has outputs for all 100 + 50 images
- [ ] One command regenerates the full results table
- [ ] Table shows all required metrics for all completed variants
