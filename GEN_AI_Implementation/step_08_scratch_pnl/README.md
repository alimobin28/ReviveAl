# Step 8: Scratch Detector and Partial Nonlocal Block

**Stage 3 · Weeks 7–8 · Stretch goal · Gate G4**

## Gate
Start only if steps 1–7 are stable. Otherwise skip this step and report the project without it.

## Goal
Handle structured defects (scratches, holes) with a global branch, fused with the local branch by a defect mask.

## 8a. Scratch detector (U-Net)
1. Write `models/unet_scratch.py`: U-Net, input image, output defect probability map.
2. Train on synthetic data first, using the masks from the degradation pipeline. Loss: **focal loss** (positives are rare).
3. Fine-tune on the 40 annotated real photos. Hold out the other 20 for evaluation.
4. Report precision, recall, F1 and IoU on the 20 held-out photos. Also try ROC/AUC for comparison with the paper's figure.

## 8b. Partial nonlocal block
Let `F ∈ R^{C×HW}` be the latent feature map and `m ∈ {0,1}^{HW}` the mask downscaled to latent size (1 = defect).

- Affinity: `s_ij = (1 − m_j)·f_ij / Σ_k (1 − m_k)·f_ik`, where `f_ij = exp(θ(F_i)ᵀ φ(F_j))`
- Output: `O_i = Σ_j s_ij · μ(F_j)`
- θ, φ, μ are 1×1 convolutions.

Defect positions `j` contribute nothing, so holes are filled from intact context only.

Tasks:
1. Write `models/pnl.py` implementing the above.
2. Unit tests: with `m = 0` everywhere it reduces to a normal nonlocal block; with a masked region the output does not depend on the masked features.

## 8c. Fusion inside T
1. Extend `models/mapping.py`: local branch `ρ_local` (ResBlocks), global branch `ρ_global` (PNL + ResBlocks).
2. Fuse: `F_fuse = (1 − m) ⊙ ρ_local(F) + m ⊙ ρ_global(O)`.
3. Retrain `T` with the mask supplied (ground-truth mask on synthetic training data, detector mask at inference on real photos).

## Variants to produce
| Variant | Description |
|---|---|
| **C** | full model, local + global branches, mask-guided fusion |
| **D** | full model without mask-guided fusion (ablation) |

## Outputs
- Detector checkpoint and metrics, `pnl.py`, fused `T`, outputs for variants C and D.

## Done when
- [ ] Detector metrics reported on the 20 held-out photos
- [ ] PNL unit tests pass
- [ ] Scratches visibly better filled than in variant B on real photos

## Risks
- Detector masks on real photos are noisy: inspect a few, dilate masks slightly if scratches are missed.
- Mask must be downscaled to the latent resolution (nearest or max-pool) before use.
