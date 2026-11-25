#!/bin/sh
# Train mapping variants B, C, D one after another (same budget: 5 epochs, 2 decay).
cd "$(dirname "$0")/.."
python -m src.train.train_mapping --epochs 5 --decay-epochs 2 --name map_local > outputs/map_local_train.log 2>&1
python -m src.train.train_mapping --epochs 5 --decay-epochs 2 --use-global --name map_full > outputs/map_full_train.log 2>&1
python -m src.train.train_mapping --epochs 5 --decay-epochs 2 --use-global --fusion sum --name map_nofuse > outputs/map_nofuse_train.log 2>&1
