# Step 10: User Study, Ablations, Report

**Stage 4 · Weeks 9–10 · Required**

## Goal
Collect human judgments, summarise ablations, and write the final report.

## 10a. User study
- 15 participants, 20 real photos.
- For each photo, show outputs of all methods in **shuffled order** with anonymous labels. Participants rank them on defect removal, detail preservation, naturalness.

Tasks:
1. Pick the 20 photos from the 50-photo real test set; fix the choice and record it.
2. Build the study form (images plus rank inputs). Keep a private key file mapping labels to methods; shuffle per participant.
3. Collect responses, compute top-1 to top-k selection percentages per method (same format as paper Table 2), and mean rank.
4. State the sample is smaller than the paper's (22 users, 25 photos).

## 10b. Ablations
| Variant | Description |
|---|---|
| A | Pix2Pix baseline |
| B | VAE mapping without partial nonlocal block |
| C | full local + global (only if step 8 done) |
| D | full without mask-guided fusion (only if step 8 done) |

Report PSNR/SSIM/LPIPS/FID on synthetic data, Wasserstein distance and BRISQUE on real photos, and side-by-side images for each variant.

## 10c. Report
Sections:
1. Problem and motivation
2. Method (triplet translation, VAEs, mapping T, optional global branch)
3. Implementation details and deviations
4. Datasets and protocol
5. Results: quantitative table, qualitative figures, user study, ablations
6. Limitations
7. Conclusion

## Deviations to state honestly
256×256 crops and small batches, fewer epochs, 5,000-image training subset, far fewer real photos than 5,718, smaller user study, CycleGAN and attention baselines dropped, and (if applicable) latent discriminator dropped or Stage 3 not completed.

## Limitations to state
- GAN/VAE training instability
- BRISQUE measures quality, not correct restoration
- FID on 100 images is noisy
- Paper's known weakness on complex shading is documented, not fixed
- Synthetic degradation only approximates real damage

## Done when
- [ ] User study data collected and tabulated
- [ ] Ablation table complete for all variants actually trained
- [ ] Report written, every number traceable to `outputs/results.csv`
- [ ] README of the repo updated with install, usage and structure sections
