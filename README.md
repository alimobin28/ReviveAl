# PhotoRevive

Latent-space triplet domain translation for old photo restoration, following Wan et al., *Bringing Old Photos Back to Life* (CVPR 2020, [arXiv:2004.09484](https://arxiv.org/abs/2004.09484)).

**Authors:** Ali Mobin (23K-0622), Usman Ahmed (23K-0820), Asfand Ahmed (23K-0698)

> **Status: planning stage.** The repository currently contains only the project proposal and the reference paper. No code, models, or results exist yet. Everything below describes the *plan*.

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
| 1. Baseline (required) | 1–3 | Degradation pipeline + Pix2Pix-style baseline | Planned |
| 2. Latent translation (required) | 4–6 | Train VAE₁, VAE₂, then T. Fallback: VAEs without latent discriminator if training is unstable by week 6 | Planned |
| 3. Scratch restoration (stretch) | 7–8 | U-Net detector, partial nonlocal block, mask-guided fusion | Planned |
| 4. Evaluation (required) | 9–10 | Metrics, user study, report | Planned |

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

## Limitations

- 256×256 crops, small batches, fewer epochs, 5,000-image subset, smaller real set and user study than the paper (limited GPU).
- CycleGAN and operation-wise attention baselines dropped.
- GAN/VAE training instability.
- BRISQUE indicates quality, not correct restoration. FID on 100 images is noisy.
- Known paper weakness on complex shading is documented, not addressed.

## Installation / Usage / Project Structure

Not available yet: no code exists in the repository. These sections will be added once Stage 1 is implemented.

## References

1. Z. Wan et al., "Bringing Old Photos Back to Life," CVPR 2020, pp. 2747–2757. arXiv:2004.09484.
2. Microsoft, official code: https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life
