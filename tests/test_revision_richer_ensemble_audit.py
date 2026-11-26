import numpy as np
import pytest

from revision.audit_richer_ensembles import reference_calibration, reference_score


def test_masked_regression():
    y = np.array([[[2., np.nan]]])
    assert reference_score(y, np.isfinite(y), np.array([[[3., 999.]]]), "energy") == 1.


def test_missing_ct_classes_count_in_macro():
    y = np.zeros((2, 2, 1))
    p = np.zeros((2, 2, 1, 4))
    p[..., 0] = 1
    assert reference_score(y, np.ones_like(y, dtype=bool), p, "ct") == -.25


def test_band_threshold():
    y = np.ones((2, 2, 1))
    assert reference_score(y, np.ones_like(y, dtype=bool), np.full((2, 2, 1, 2), .5), "band") == -1.


def test_calibration_population_variance_and_floor():
    y = np.ones((2, 2, 30))
    mask = np.ones_like(y, dtype=bool)
    assert reference_calibration([y * i for i in range(5)], y, mask) == .5
    assert reference_calibration([y * 0 for _ in range(5)], y, mask) == 1e8
    with pytest.raises(ValueError):
        reference_calibration([y], y, mask)
