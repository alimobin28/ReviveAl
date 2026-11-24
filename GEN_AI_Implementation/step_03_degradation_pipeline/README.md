# Step 3: Degradation Pipeline

**Stage 1 · Weeks 2–3 · Required**

## Goal
Turn a clean image `y` into a synthetic old photo `x` plus a binary defect mask `m`, on the fly for training and once-only for testing.

## Degradations (after paper section 4.1)
1. **Scratches:** blend scratch textures over the image using layer addition, lighten-only, or screen mode, with random opacity. Apply elastic distortion to textures first.
2. **Large damage:** random-shaped holes with feathered edges that reveal a paper texture underneath.
3. **Film grain:** noise with random strength.
4. **Blur:** random amount.

Defect mask `m` marks scratch and hole pixels only (1 = defect). Save masks as binary PNG.

## Tasks
1. Write `degrade/degrade.py` with `degrade(y, rng) -> (x, mask)`. Take an explicit RNG so results are reproducible.
2. Visual check: degrade 10 images, save side by side, confirm all four defect types appear and look plausible.
3. Wrap in a `Dataset` that degrades on the fly during training (fixed seed for the validation split).
4. **Test set:** corrupt the 100 DIV2K validation images **once** with fixed seeds and save to `datasets/div2k_test/{x,y,mask}/`. Every method must use these exact files.
5. Test several degradation combinations (e.g. grain only, scratches only, all) so synthetic results are not tied to one setting.

## Outputs
- `degrade/degrade.py`, on-the-fly dataset, stored DIV2K test set with masks.

## Done when
- [ ] Running the test-set script twice produces byte-identical files
- [ ] Masks align with visible defects (overlay check)
- [ ] Training loader yields `{"x","y","mask"}` in the contract format

## Risks
- Synthetic damage only approximates real damage: this is the domain gap the project addresses. Document it, do not try to close it here.
