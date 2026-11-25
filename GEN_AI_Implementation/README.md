# GEN_AI_Implementation: Step-by-Step Plan

Implementation plan for PhotoRevive (latent-space triplet domain translation, after Wan et al., CVPR 2020).
Each step has its own folder and README with goal, inputs, tasks, outputs, and a done-check.

> **Status:** plan only. No code exists yet. Stage markers match the project proposal.

## Pipeline at a glance

```
r (real) ─┐
          ├─► E_R,X (VAE1) ─► Z_X ≈ Z_R ─► T (local + global branch) ─► Z_Y ─► G_Y (VAE2) ─► restored
x (synth) ┘        ▲
                   └── latent discriminator D_R,X
y (clean) ─► E_Y (VAE2) ─► Z_Y   (training target for T)
```

Inference: `r_R→Y = G_Y ∘ T ∘ E_R(r)`

## Steps

| # | Step | Stage | Weeks | Required? |
|---|------|-------|-------|-----------|
| 1 | [Environment and repo setup](step_01_environment_setup/README.md) | 1 | 1 | Yes |
| 2 | [Data preparation](step_02_data_preparation/README.md) | 1 | 1–2 | Yes |
| 3 | [Degradation pipeline](step_03_degradation_pipeline/README.md) | 1 | 2–3 | Yes |
| 4 | [Pix2Pix baseline](step_04_pix2pix_baseline/README.md) | 1 | 3 | Yes |
| 5 | [VAE models (VAE1, VAE2)](step_05_vae_models/README.md) | 2 | 4 | Yes |
| 6 | [VAE training and latent alignment](step_06_vae_training_alignment/README.md) | 2 | 4–5 | Yes |
| 7 | [Mapping network T](step_07_mapping_network/README.md) | 2 | 5–6 | Yes |
| 8 | [Scratch detector and partial nonlocal block](step_08_scratch_pnl/README.md) | 3 | 7–8 | Stretch |
| 9 | [Baselines and metrics](step_09_baselines_metrics/README.md) | 4 | 9 | Yes |
| 10 | [User study, ablations, report](step_10_userstudy_report/README.md) | 4 | 9–10 | Yes |

## Go / no-go gates

| Gate | When | Condition to proceed |
|------|------|----------------------|
| G1 | End of step 4 | Degraded image goes through Pix2Pix to an output; PSNR/SSIM computed on DIV2K test set |
| G2 | End of step 6 (week 6 latest) | VAE reconstructions look sane. If latent-adversarial training is unstable, drop `D_R,X` (fallback) |
| G3 | End of step 7 | Real photo restored end to end with `G_Y ∘ T ∘ E_R` |
| G4 | Before step 8 | Steps 1–7 stable. If not, skip step 8 and report without it |

## Shared contract (fix before writing models)

| Item | Value (proposed, confirm as a team) |
|------|-------------------------------------|
| Image tensor | `[B,3,256,256]`, float, range `[-1,1]` |
| Mask tensor | `[B,1,256,256]`, `{0,1}`, 1 = defect |
| Paired batch | `{"x": degraded, "y": clean, "mask": mask}` |
| Real batch | `{"r": real}` |
| Latent shape | `[B,64,64,64]` (4x downsample, 64 channels). The paper does not state it; this is our choice |
| Seeds | one fixed global seed in the config, used for splits and test corruption |
| Checkpoints / data | never committed to git |

## Directory layout (as implemented)

The planned top-level folders `data/ degrade/ models/ train/ baselines/ eval/` live inside one package, `src/`.

```
ReviveAl/
  GEN_AI_Implementation/   # this plan
  configs/                 # base.yaml
  src/                     # data, degrade, models, train, eval, baselines, infer.py, detect.py
  scripts/                 # data prep, test set, evaluation, report figures
  tests/                   # pytest suite
  docs/                    # REPORT.md
  Dataset/ datasets/ outputs/ checkpoints/   # raw zips, extracted data, results, weights (git-ignored)
```

Differences from this plan are listed in [docs/REPORT.md](../docs/REPORT.md) and [todo.md](../todo.md).

## Loss weights (from the paper)

`α = 10` (VAE ℓ₁ reconstruction), `λ₁ = 60` (latent ℓ₁ in T), `λ₂ = 10` (feature matching in T).
Adam β = (0.5, 0.999), lr 2e-4, linear decay. Paper trains 100 epochs plus decay; we use fewer because of limited GPU.

## Out of scope

Face-enhancement stage of the official release, CycleGAN baseline, operation-wise attention baseline.
