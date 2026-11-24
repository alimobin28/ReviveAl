# Step 5: VAE Models (VAE1, VAE2)

**Stage 2 · Week 4 · Required**

## Goal
Implement the two variational autoencoders and the discriminators, and verify shapes before any real training.

## Components

| Part | Role |
|---|---|
| VAE1: `E_R,X`, `G_R,X` | shared encoder/generator for real `r` and synthetic `x` |
| VAE2: `E_Y`, `G_Y` | encoder/generator for clean `y` |
| `D_R,X` | latent discriminator, separates `Z_R` from `Z_X` (used in step 6) |
| `D_img` | image PatchGAN discriminator for the LSGAN term of each VAE |

## Tasks
1. Write `models/vae.py`:
   - `encode(img) -> (mu, logvar)`
   - `sample(mu, logvar) -> z` (reparameterization trick)
   - `decode(z) -> img`
2. Latent shape follows `CONTRACT.md` (proposed `[B,64,64,64]` for a 256×256 input).
3. Write the loss functions:
   - KL divergence to N(0, I)
   - ℓ₁ reconstruction, weight α = 10
   - LSGAN (generator and discriminator sides)
   - latent adversarial loss (eq. 3 of the paper)
4. Write the latent discriminator `D_R,X` (small conv net over latent maps).
5. Shape tests with random tensors: `[2,3,256,256]` in, latent shape out, `[2,3,256,256]` after decode.
6. Overfit test: train VAE2 on 8 images for a few hundred steps and confirm reconstruction error drops.

## Outputs
- `models/vae.py`, loss functions, unit tests for shapes.

## Done when
- [ ] Encode → sample → decode round trip has correct shapes
- [ ] Overfit test reconstructs the 8 images clearly
- [ ] KL and ℓ₁ terms log sensible values

## Notes
- VAE rather than plain autoencoder: the KL term gives a denser latent space, which narrows the real/synthetic gap (paper ablation).
- Keep encoder/generator definitions identical for VAE1 and VAE2 so only the data differs.
