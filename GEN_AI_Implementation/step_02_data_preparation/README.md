# Step 2: Data Preparation

**Stage 1 · Weeks 1–2 · Required**

## Goal
All datasets downloaded, split with fixed seeds, and documented.

## Data needed

| Purpose | Data | Count |
|---|---|---|
| Training clean images `y` | PASCAL VOC 2012 | 5,000 images, split 4,500 train / 500 val |
| Synthetic test | DIV2K validation | 100 images |
| Real photos for training `r` | Public-domain old photos | as many as can be collected (the paper uses 5,718; we expect far fewer) |
| Real test | Library of Congress / Wikimedia Commons | 50 photos, held out |
| Scratch detector | Real photos with annotated masks | 60 (40 fine-tune, 20 evaluate) |
| Textures | Scratch and paper textures | enough for varied blending |

## Tasks
1. Download PASCAL VOC 2012 and DIV2K validation into `datasets/` (git-ignored).
2. Pick 5,000 VOC images with the fixed seed. Save the 4,500/500 split to `data/splits/voc_split.json`.
3. Collect real photos. Record every photo in `data/real_photos.csv` with columns: `id, url, license, split` (`train_r`, `test`, `scratch_finetune`, `scratch_eval`).
4. Keep the 50 real test photos and the 20 scratch-eval photos out of all training.
5. Collect scratch and paper textures. Record source and license for each.
6. Write loaders in `data/` that return the batch format from `CONTRACT.md`. Random 256×256 crops for training.
7. Write a quick check script that prints counts per split and verifies no overlap between train and test lists.

## Outputs
- `datasets/` populated, `data/splits/voc_split.json`, `data/real_photos.csv`, loaders.

## Done when
- [ ] Split counts match the table above
- [ ] No overlap between train and test lists
- [ ] Every real photo has a URL and license in the CSV

## Risks
- Real photos with unclear licenses: skip them, do not guess.
- Too few real photos for VAE1: report the actual number as a deviation.
