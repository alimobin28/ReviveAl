# Step 4: Pix2Pix Baseline

**Stage 1 · Week 3 · Required · Gate G1**

## Goal
A complete input-to-output pipeline at image level. This is ablation variant **A** and the first baseline.

## Architecture
- Generator: U-Net, input `x`, output restored image.
- Discriminator: PatchGAN on `(x, output)` pairs.
- Loss: LSGAN (or standard GAN) + ℓ₁ reconstruction.

## Tasks
1. Implement `models/pix2pix.py` (U-Net generator, PatchGAN discriminator).
2. Write `train/train_pix2pix.py`: Adam β=(0.5, 0.999), lr 2e-4, linear decay, 256×256 crops, small batch.
3. Train on the on-the-fly synthetic data (4,500 train, 500 val). Log losses and save sample grids every N iterations.
4. Run inference on the stored DIV2K test set and on the 50 real photos. Save outputs under `outputs/pix2pix/{synthetic,real}/`.
5. Compute PSNR and SSIM on the DIV2K test set with a quick script (full metrics come in step 9).

## Outputs
- Trained checkpoint (git-ignored), output images, first PSNR/SSIM numbers.

## Done when (Gate G1)
- [ ] Degraded image in, restored image out, end to end
- [ ] PSNR/SSIM computed on the 100 DIV2K test images
- [ ] Losses decreasing, samples visibly cleaner than input

## Notes
- Expect it to do well on synthetic data and leave film noise or scratches on real photos. That gap is what the latent method targets.
- Reuse the GAN losses and discriminator code in step 7.
