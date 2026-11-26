from copy import deepcopy

import numpy as np
import pytest

from revision.audit_xtb_ensemble import classification, close, independent_checks, validate_raw_reference
from revision.evaluation import evaluate_arrays
from revision.freeze_descriptor_ensembles import energy_calibration
from tmqmg_es import config as C


@pytest.fixture
def example():
    rng = np.random.default_rng(81)
    arrays = {}
    for family, width in (("energy", 30), ("logf", 30), ("peak_energy", 3),
                           ("peak_logf", 3), ("peak_logwidth", 3), ("nto", 2)):
        arrays[family + "_target"] = rng.uniform(.1, .8, (8, 2, width)).astype(np.float32)
        arrays[family + "_prediction"] = rng.uniform(.1, .8, (5, 8, 2, width))
    arrays.update(band_probability=rng.uniform(0, 1, (5, 8, 2, 3)),
                  band_target=np.ones((8, 2, 3)), ct_target=np.tile(np.arange(8)[:, None] % 4, (1, 2)),
                  ct_mask=np.ones((8, 2), bool), nto_mask=np.ones((8, 2), bool),
                  peak_mask=np.ones((8, 2, 3), bool))
    arrays["ct_probability"] = rng.uniform(0, 1, (5, 8, 2, 4))
    arrays["ct_probability"] /= arrays["ct_probability"].sum(-1, keepdims=True)
    arrays["nto_mask"][0] = False
    arrays["nto_target"][0] = np.nan
    arrays["peak_mask"][1] = False
    for k in ("peak_energy_target", "peak_logf_target", "peak_logwidth_target"):
        arrays[k][1] = np.nan
    master = arrays["energy_target"].astype(float) + 1e-9
    calibration = energy_calibration(arrays["energy_prediction"], master, np.ones_like(master, bool))
    metrics = evaluate_arrays(arrays, calibration["epistemic_variance_scale"])
    for solvent in C.SOLVENTS:
        u = metrics["solvents"][solvent]["uncertainty"]
        u["own_validation_scaled"] = u.pop("original_validation_scaled")
    return arrays, master, {"energy_uncertainty_calibration": calibration, "validation_metrics": metrics}


def test_manual_audit_matches_metric_routines_and_preserves_missing_masks(example):
    checks = independent_checks(*example)
    assert checks["ct_confusion_accuracy_macro_f1_checked"]
    assert checks["nto_masked_mae_checked"]


@pytest.mark.parametrize("change", ["scale", "s30", "width", "band", "peak", "ct", "nto"])
def test_corrupted_summary_detected(example, change):
    arrays, master, original = example
    saved = deepcopy(original)
    primary = saved["validation_metrics"]["solvents"][C.SOLVENTS[1]]
    secondary = saved["validation_metrics"]["secondary_legacy_definitions"]["solvents"][C.SOLVENTS[1]]
    if change == "scale":
        saved["energy_uncertainty_calibration"]["epistemic_variance_scale"] *= 1.001
    elif change == "s30":
        primary["raw_f_by_state"][29]["mae"] += .001
    elif change == "width":
        primary["uncertainty"]["own_validation_scaled"]["mean_95_interval_width_eV"] += .001
    elif change == "band":
        secondary["bands"][C.REGIONS[1]]["f1"] += .001
    elif change == "peak":
        secondary["peaks"][C.REGIONS[1]]["conditional_logwidth_mae"] += .001
    elif change == "ct":
        secondary["ct"]["macro_f1"] += .001
    else:
        secondary["nto"]["metal_fraction_mae"] += .001
    with pytest.raises(AssertionError):
        independent_checks(arrays, master, saved)


def test_count_based_macro_f1_includes_absent_classes():
    acc, macro, counts = classification(np.array([0, 0, 1]), np.array([0, 1, 1]), 4)
    assert acc == pytest.approx(2/3)
    assert macro == pytest.approx(1/3)
    assert counts.sum() == 3


@pytest.mark.parametrize("actual,expected", [({"x": 1}, {"y": 1}), ([1], [1, 2]), (True, False), (None, "x")])
def test_changed_metric_schema_rejected(actual, expected):
    with pytest.raises(ValueError):
        close(actual, expected)


def test_raw_reference_one_ulp_bound_without_metric_tolerance_change():
    import math
    logs = np.array([0., .01, .1, 1.], dtype=np.float32)
    reference = np.array([math.expm1(float(x)) for x in logs], dtype=np.float32)
    assert validate_raw_reference(logs, reference)["max_float32_ulp_error_against_scalar_float64_expm1"] <= .5
    corrupted = np.nextafter(np.nextafter(reference, np.float32(np.inf)), np.float32(np.inf))
    with pytest.raises(ValueError):
        validate_raw_reference(logs, corrupted)
    with pytest.raises(ValueError):
        validate_raw_reference(logs, reference.astype(float))
