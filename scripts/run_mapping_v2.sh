#!/bin/sh
# Mapping T variants B, C, D on the better VAE2 (vae2_v2), one after another, same budget as v1.
set -e
cd "$(dirname "$0")/.."
C="--epochs 5 --decay-epochs 2 --vae1 vae1 --vae2 vae2_v2"
python -m src.train.train_mapping $C --name map_local_v2 > outputs/map_local_v2_train.log 2>&1
python -m src.train.train_mapping $C --use-global --name map_full_v2 > outputs/map_full_v2_train.log 2>&1
python -m src.train.train_mapping $C --use-global --fusion sum --name map_nofuse_v2 > outputs/map_nofuse_v2_train.log 2>&1
