# Step 7: Mapping Network T

**Stage 2 · Weeks 5–6 · Required · Gate G3**

## Goal
Learn `T: Z_X → Z_Y` on synthetic pairs only, with both VAEs frozen, then restore real photos with `G_Y ∘ T ∘ E_R`.

## Architecture
Start with the **local branch only**: a stack of residual blocks over the latent map. The global branch (step 8) plugs in later through the optional `mask` argument.

`T(z, mask=None) -> z_y`

## Loss (paper eq. 5, 6)
`L_T = λ₁·L_T,ℓ₁ + L_T,GAN + λ₂·L_FM` with λ₁ = 60, λ₂ = 10

| Term | Meaning |
|---|---|
| `L_T,ℓ₁` | ℓ₁ between `T(z_x)` and `z_y` (latent space) |
| `L_T,GAN` | LSGAN on the decoded image `G_Y(T(z_x))` vs. `y` |
| `L_FM` | feature matching: discriminator features and pretrained VGG features between `G_Y(T(z_x))` and `G_Y(z_y)` |

## Tasks
1. Write `models/mapping.py`: ResBlock stack, `mask` argument accepted but unused for now.
2. Write `train/train_mapping.py`:
   - load frozen VAE1 and VAE2 checkpoints
   - for each pair `(x, y)`: `z_x = E_R,X(x)`, `z_y = E_Y(y)`, `x_{X→Y} = G_Y(T(z_x))`
   - compute `L_T`, update only `T` and the mapping discriminator `D_T`
3. Write `infer.py`: `r -> E_R,X -> T -> G_Y -> restored`, save to `outputs/ours_local/{synthetic,real}/`.
4. Compare against Pix2Pix outputs (step 4) on the same real photos.
5. Compute PSNR/SSIM/LPIPS on the DIV2K test set.

## Outputs
- Trained `T`, restored outputs on synthetic and real data. This is ablation variant **B** (VAE mapping without the partial nonlocal block).

## Done when (Gate G3)
- [ ] A real photo is restored end to end
- [ ] Grain, blur and fading visibly reduced on real photos
- [ ] Scratches may remain: expected until step 8

## Risks
- Latent ℓ₁ alone gives blurry output: the GAN and feature matching terms fix this, check each is actually applied.
- Make sure VAE weights are frozen (`requires_grad_(False)`, `eval()`), otherwise this is a different method than the paper's.
