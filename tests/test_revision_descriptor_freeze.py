import copy
from itertools import product

import numpy as np
import pytest

from revision.freeze_descriptor_ensembles import check_receipt, energy_calibration


def test_calibration_uses_mean_of_individual_variance_ratios():
    y = np.ones((4, 2, 30))
    offsets = np.arange(-2, 3, dtype=float)
    widths = np.arange(1, 31, dtype=float)[None, None, :]
    stack = y[None] + .3 + offsets[:, None, None, None] * widths[None]
    result = energy_calibration(stack, y, np.ones_like(y, bool))
    assert result["epistemic_variance_scale"] == pytest.approx(np.mean(.09 / (2 * widths**2)))
    assert result["epistemic_variance_scale"] != pytest.approx(.09 / np.mean(2 * widths**2))
    assert result["labels"] == 240


def test_calibration_respects_masks_and_reports_zero_variance():
    y = np.ones((4, 2, 30))
    stack = np.repeat((y + .1)[None], 5, axis=0)
    mask = np.ones_like(y, bool)
    y[0] = np.nan
    mask[0] = False
    result = energy_calibration(stack, y, mask)
    assert result["epistemic_variance_scale"] == pytest.approx(1e6)
    assert result["variance_below_floor_count"] == 180
    with pytest.raises(ValueError, match="five aligned"):
        energy_calibration(stack[:4], y, mask)
    stack[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        energy_calibration(stack, y, mask)


def test_receipt_requires_all_fixed_seeds_families_and_replay():
    protocol = {"final_seeds": list(range(5)), "families": list("abcdefgh")}
    audit = {"status": "passed", "scope": "training_validation_only", "test_data_used": False,
             "tier": "nine", "solvent_mode": "separate", "seeds": list(range(5)),
             "model_hashes_verified": True, "native_validation_replay": "exact_array_equality",
             "n_task_families": 40, "protocol_sha256": "p", "selection_sha256": "s",
             "rows": [{"seed": seed, "family": family} for seed, family in product(range(5), "abcdefgh")]}
    check_receipt(audit, "nine", "separate", protocol, "p", "s")
    for patch in ({"seeds": [0, 1, 2, 3]}, {"test_data_used": True}, {"native_validation_replay": "approximate"}):
        with pytest.raises(ValueError, match="receipt"):
            check_receipt({**audit, **patch}, "nine", "separate", protocol, "p", "s")
    bad = copy.deepcopy(audit)
    bad["rows"][-1] = bad["rows"][0]
    with pytest.raises(ValueError, match="Duplicate or missing"):
        check_receipt(bad, "nine", "separate", protocol, "p", "s")
