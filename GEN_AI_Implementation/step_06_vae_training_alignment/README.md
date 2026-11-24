# Step 6: VAE Training and Latent Alignment

**Stage 2 · Weeks 4–5 · Required · Gate G2**

## Goal
Train VAE1 on `{r} ∪ {x}` with a latent adversarial discriminator so `Z_R ≈ Z_X`, and train VAE2 on `{y}`.

## Objectives
- VAE1 for `r`: `L_VAE1(r) = KL + α·ℓ₁ + L_GAN(r)` (and the same for `x`)
- Latent adversarial: `D_R,X` separates `E(x)` from `E(r)`, the encoder tries to fool it
- Total: `min_{E,G} max_D  L_VAE1(r) + L_VAE1(x) + L_VAE1,GAN latent(r, x)` (paper eq. 4)
- VAE2 for `y`: same loss without the latent discriminator

## Tasks
1. Write `train/train_vae1.py`: alternate batches of `r` and `x`; update `D_R,X` and the VAE1 encoder/generator.
2. Write `train/train_vae2.py` on clean `y`. VAE2 is independent of VAE1, so it can train in parallel on a second GPU or later.
3. Train both with Adam β=(0.5, 0.999), lr 2e-4 then linear decay. Fewer epochs than the paper because of limited GPU.
4. Log per run: KL, ℓ₁, LSGAN, discriminator loss, sample reconstructions.
5. Measure the latent gap: compute the Wasserstein distance between `Z_R` and `Z_X` on held-out batches (same metric as paper Table 3). Save the number.
6. Save checkpoints with the naming scheme from `CONTRACT.md`.

## Fallback (decided by week 6)
If adversarial VAE training is unstable (oscillating discriminator, exploding losses, blurry or collapsed reconstructions), train VAE1 **without** `D_R,X`. Record this as a deviation in the report.

## Outputs
- Checkpoints for VAE1 and VAE2, reconstruction samples, Wasserstein distance log.

## Done when (Gate G2)
- [ ] VAE1 reconstructs both `r` and `x` recognisably
- [ ] VAE2 reconstructs clean images sharply
- [ ] Wasserstein distance logged, ideally lower with `D_R,X` than without
- [ ] Decision made: keep or drop the latent discriminator

## Risks
- GAN/VAE instability: lower lr, balance discriminator steps, keep feature matching and staged training.
- Few real photos: VAE1 may overfit `r`; use augmentation and early stopping on a held-out set.
