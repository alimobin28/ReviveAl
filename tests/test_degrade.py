import numpy as np
import pytest

from src.degrade.degrade import ALL_MODES, degrade


def _img(seed=0, size=256):
    return np.random.default_rng(seed).integers(0, 256, (size, size, 3), dtype=np.uint8)


def test_shapes_and_dtypes():
    y = _img()
    x, m = degrade(y, np.random.default_rng(1))
    assert x.shape == y.shape and x.dtype == np.uint8
    assert m.shape == y.shape[:2] and m.dtype == np.uint8
    assert set(np.unique(m)) <= {0, 1}


def test_deterministic():
    y = _img()
    a = degrade(y, np.random.default_rng(7))
    b = degrade(y, np.random.default_rng(7))
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all()


def test_input_not_modified():
    y = _img()
    y0 = y.copy()
    degrade(y, np.random.default_rng(3), modes=ALL_MODES)
    assert (y == y0).all()


@pytest.mark.parametrize("mode", ALL_MODES)
def test_each_mode_changes_image(mode):
    y = _img()
    x, m = degrade(y, np.random.default_rng(5), modes=[mode])
    assert (x != y).any()
    if mode in ("scratch", "hole"):
        assert m.sum() > 0
    else:
        assert m.sum() == 0  # grain and blur are unstructured, no mask


def test_no_modes_is_identity():
    y = _img()
    x, m = degrade(y, np.random.default_rng(0), modes=[])
    assert (x == y).all() and m.sum() == 0


def test_mask_marks_changed_pixels():
    y = _img()
    x, m = degrade(y, np.random.default_rng(2), modes=["hole"])
    assert (x[m == 1] != y[m == 1]).any(axis=-1).mean() > 0.9


def test_unknown_mode_rejected():
    with pytest.raises(AssertionError):
        degrade(_img(), np.random.default_rng(0), modes=["rain"])
