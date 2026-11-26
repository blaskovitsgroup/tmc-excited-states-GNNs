import copy

import numpy as np
import pytest

from revision.audit_final_shift_controls import check_matrix


def test_molecule_weighted_error_and_corruption():
    actual = np.array([[0., 0.], [0., 0.]])
    prediction = np.array([[1., 3.], [9., 99.]])
    mask = np.array([[True, True], [True, False]])
    report = {
        "pooled": dict(n=3, mae=13/3, rmse=np.sqrt(91/3), signed_error=13/3, r2=None),
        "by_output": [
            dict(n=2, mae=5., rmse=np.sqrt(41), signed_error=5., r2=None),
            dict(n=1, mae=3., rmse=3., signed_error=3., r2=None),
        ],
        "n_molecules": 2,
        "molecule_weighted_mae": 5.5,
    }
    check_matrix(actual, prediction, mask, report)
    bad = copy.deepcopy(report)
    bad["molecule_weighted_mae"] = 13/3
    with pytest.raises(AssertionError):
        check_matrix(actual, prediction, mask, bad)
