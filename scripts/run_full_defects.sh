#!/bin/sh
# All methods on datasets/div2k_test_full (all four defects on every image), then evaluate.
set -e
cd "$(dirname "$0")/.."
T=div2k_test_full
IN=datasets/$T/x
GT=datasets/$T/mask
DET=outputs/masks/$T
python -m src.detect --in-dir $IN --out-dir $DET
python -m src.baselines.infer_pix2pix --in-dir $IN --out-dir outputs/pix2pix/$T
python -m src.baselines.run_baselines --method seq --in-dir $IN --out-dir outputs/sequential/$T --masks $GT
python -m src.baselines.run_baselines --method dip --in-dir $IN --out-dir outputs/dip/$T
python -m src.infer --in-dir $IN --out-dir outputs/ours_local/$T --t map_local
for v in full nofuse; do
  python -m src.infer --in-dir $IN --out-dir outputs/ours_$v/$T --t map_$v --masks $DET
  python -m src.infer --in-dir $IN --out-dir outputs/ours_${v}_gt/$T --t map_$v --masks $GT
done
python scripts/run_eval.py --test $T --methods input pix2pix sequential dip ours_local ours_full ours_full_gt ours_nofuse ours_nofuse_gt
