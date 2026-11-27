import json

import pytest
import torch

from src.data.datasets import FixedTestSet, PairedDataset, RealDataset
from src.utils import ROOT, load_config

CFG = load_config()
DS = ROOT / CFG["paths"]["datasets"]
pytestmark = pytest.mark.skipif(not (DS / "splits" / "voc_split.json").exists(), reason="run scripts/prepare_data.py")


def test_split_sizes_and_no_overlap():
    s = json.loads((DS / "splits" / "voc_split.json").read_text())
    assert len(s["train"]) == 4500 and len(s["val"]) == 500
    assert not set(s["train"]) & set(s["val"])
    assert all((DS / "voc" / n).exists() for n in s["train"][:20] + s["val"][:20])


def test_paired_contract():
    b = PairedDataset("train")[0]
    assert b["x"].shape == b["y"].shape == (3, 256, 256) and b["mask"].shape == (1, 256, 256)
    assert -1 <= b["x"].min() and b["x"].max() <= 1
    assert set(b["mask"].unique().tolist()) <= {0.0, 1.0}


def test_val_is_deterministic():
    d = PairedDataset("val")
    a, b = d[3], d[3]
    assert torch.equal(a["x"], b["x"]) and torch.equal(a["mask"], b["mask"])


def test_fixed_test_set():
    t = FixedTestSet()
    assert len(t) == 100
    b = t[0]
    assert b["x"].shape == (3, 256, 256) and not torch.equal(b["x"], b["y"])


def test_real_dataset_missing_raises():
    with pytest.raises(FileNotFoundError):
        RealDataset("does_not_exist")
