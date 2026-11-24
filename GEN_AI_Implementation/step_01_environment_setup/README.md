# Step 1: Environment and Repo Setup

**Stage 1 · Week 1 · Required**

## Goal
Everyone can clone the repo, run Python with GPU, and share one folder layout and one data/latent contract.

## Tasks
1. Create a virtual environment and install dependencies.
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   pip install numpy pillow opencv-python scikit-image lpips pytorch-fid piq pyyaml tqdm
   pip freeze > requirements.txt
   ```
2. Check the GPU: `python -c "import torch; print(torch.cuda.is_available())"` must print `True`.
3. Create the folder layout from the main README (`configs/ data/ degrade/ models/ train/ baselines/ eval/`).
4. Add `.gitignore`: `.venv/`, `*.pth`, `datasets/`, `outputs/`, `__pycache__/`.
5. Write `CONTRACT.md` with the shared contract table from the main README (tensor ranges, batch dict keys, latent shape, VAE/T/metrics APIs, seed).
6. Add a `configs/base.yaml` holding seed, image size, batch size, lr, betas.
7. Add a small `seed_everything(seed)` helper (random, numpy, torch, cuda).

## Inputs
None.

## Outputs
- `requirements.txt`, `.gitignore`, `CONTRACT.md`, `configs/base.yaml`, folder skeleton.

## Done when
- [ ] Each team member runs the GPU check successfully
- [ ] `CONTRACT.md` merged to `main`
- [ ] Latent shape agreed in writing

## Risks
- CUDA/driver mismatch: pick the PyTorch build matching the installed driver.
- Latent shape disagreement later breaks VAE and T: settle it now.
