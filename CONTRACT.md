# CONTRACT

Shared interfaces for all modules. Change here first, then in code.

## Environment
- Python 3.12, PyTorch 2.6.0+cu124 (CUDA). Install: `pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124`, then `pip install -r requirements.txt`.
- Installing other packages can silently replace the CUDA build with a CPU build. Check `torch.cuda.is_available()` after any install.

## Layout
Code lives in the package `src/` (`data`, `degrade`, `models`, `train`, `eval`, `baselines`), scripts in `scripts/`, tests in `tests/`, configs in `configs/`. Raw data in `Dataset/` (zips, never modified), extracted data in `datasets/`, results in `outputs/`, weights in `checkpoints/`. All of these except `configs/` are git-ignored.

## Tensors
| Item | Shape | Range |
|---|---|---|
| image | `[B,3,256,256]` float | `[-1,1]` |
| mask | `[B,1,256,256]` float | `{0,1}`, 1 = defect |
| latent | `[B,64,64,64]` (4x downsample, 64 channels) | unbounded |

The paper does not give the latent shape. This one is our choice.

## Batches
- Paired: `{"x": degraded, "y": clean, "mask": mask}`
- Real: `{"r": real}`

## APIs
- VAE: `encode(img) -> (mu, logvar)`, `sample(mu, logvar) -> z`, `decode(z) -> img`
- Mapping: `T(z, mask=None) -> z_y` (`mask=None`: local branch only; mask is `[B,1,64,64]`)
- Metrics: `evaluate(pred_dir, gt_dir) -> dict`
- Degradation: `degrade(y_uint8, rng) -> (x_uint8, mask_uint8)` with `rng = np.random.default_rng(seed)`

## Seeds
One global seed in `configs/base.yaml`. VOC split and DIV2K test corruption derive from it.

## Output layout
`outputs/<method>/{synthetic,real}/<id>.png`
