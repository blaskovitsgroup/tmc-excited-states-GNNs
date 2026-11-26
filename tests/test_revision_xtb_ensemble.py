from copy import deepcopy

import numpy as np
import pytest

from revision.freeze_descriptor_ensembles import energy_calibration
from revision.freeze_xtb_ensemble import AUDIT_SOURCE, check_receipts, combine_members


@pytest.fixture
def members():
    values = {"molecule_ids": np.array(["a", "b", "c"])}
    for name, width in (("energy", 30), ("logf", 30), ("band", 3), ("peak_energy", 3),
                        ("peak_logf", 3), ("peak_logwidth", 3), ("nto", 2)):
        values[name + "_target"] = np.full((3, 2, width), .5, dtype=np.float32)
        key = "band_probability" if name == "band" else name + "_prediction"
        values[key] = values[name + "_target"][None].copy()
    values.update(ct_target=np.zeros((3, 2), int), ct_probability=np.full((1, 3, 2, 4), .25),
                  ct_mask=np.ones((3, 2), bool), nto_mask=np.ones((3, 2), bool),
                  peak_mask=np.ones((3, 2, 3), bool))
    return [{"seed": i, "arrays": deepcopy(values)} for i in range(5)]


def test_all_members_and_heads_retained_before_log_transform(members):
    for i, member in enumerate(members):
        member["arrays"]["energy_prediction"] += i * .1
        member["arrays"]["logf_prediction"] += i * .2
    arrays = combine_members(members, list(range(5)), ["a", "b", "c"])
    assert arrays["energy_prediction"].shape == (5, 3, 2, 30)
    assert arrays["energy_prediction"].dtype == np.float64
    assert arrays["nto_prediction"].shape == (5, 3, 2, 2)
    assert arrays["ct_probability"].shape == (5, 3, 2, 4)
    assert not np.allclose(np.expm1(arrays["logf_prediction"].mean(0)),
                           np.expm1(arrays["logf_prediction"]).mean(0))


@pytest.mark.parametrize("change", ["drop", "seed", "reorder", "ids", "target", "mask", "shape", "nan", "ct", "band"])
def test_incomplete_changed_or_invalid_members_rejected(members, change):
    if change == "drop":
        members.pop()
    elif change == "seed":
        members[0]["seed"] = 999
    elif change == "reorder":
        members.reverse()
    else:
        arrays = members[0]["arrays"]
        if change == "ids":
            arrays["molecule_ids"] = np.array(["b", "a", "c"])
        elif change == "target":
            arrays["energy_target"][0, 0, 29] = .9
        elif change == "mask":
            arrays["ct_mask"][0, 0] = False
        elif change == "shape":
            arrays["logf_prediction"] = arrays["logf_prediction"][..., :29]
        elif change == "nan":
            arrays["band_probability"][0, 0, 0, 0] = np.nan
        elif change == "ct":
            arrays["ct_probability"][0, 0, 0, 0] = .5
        else:
            arrays["band_probability"][0, 0, 0, 0] = 1.01
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        combine_members(members, list(range(5)), ["a", "b", "c"])


def test_population_variance_calibration_matches_explicit_formula():
    rng = np.random.default_rng(18)
    predictions = rng.normal(2, .2, (5, 3, 2, 30))
    targets = rng.normal(2, .3, (3, 2, 30))
    terms = []
    for index in np.ndindex(targets.shape):
        values = [predictions[(i, *index)] for i in range(5)]
        mean = sum(values) / 5
        variance = sum((v - mean)**2 for v in values) / 5
        terms.append((mean - targets[index])**2 / max(variance, 1e-8))
    actual = energy_calibration(predictions, targets, np.ones(targets.shape, bool))
    assert actual["epistemic_variance_scale"] == pytest.approx(sum(terms) / len(terms), rel=1e-14)
    assert actual["member_variance_ddof"] == 0
    predictions[:] = 2
    actual = energy_calibration(predictions, targets, np.ones(targets.shape, bool))
    assert actual["variance_below_floor_count"] == targets.size
    assert actual["epistemic_variance_scale"] == pytest.approx(np.mean((2 - targets)**2) / 1e-8)


@pytest.fixture
def receipts():
    common = {"condition": "scratch", "seed": 1, "test_data_used": False, "test_inference_authorized": False}
    native = {**common, "status": "passed_native_all_head_export", "all_head_inference_complete": True,
              "validation_cache_rebuilt_and_verified": True, "scope": "validation_only",
              "artifact_sha256": {"best.pt": "weights"}, "protocol_sha256": "protocol",
              "audit_execution_sha256": AUDIT_SOURCE, "prediction_sha256": "predictions",
              "energy_logf_native_replay_max_difference": {"acetone": 0}}
    local = {**common, "status": "passed", "scope": "selected_checkpoint_validation_all_families",
             "native_receipt_sha256": "receipt", "prediction_sha256": "predictions",
             "script_sha256": "script", "state_count": 30, "validation_molecules": 7431,
             "native_replay_max_difference": {"acetone": 0}}
    run = {"artifact_sha256": {"best.pt": "weights"}, "protocol_sha256": "protocol", "validation_molecules": 7431}
    return [native, local, run, "scratch", 1, "receipt", "predictions", "script"]


def test_matching_native_and_independent_receipts_required(receipts):
    check_receipts(*receipts)


@pytest.mark.parametrize("which,key,value", [(0, "test_data_used", True), (1, "seed", 2),
    (0, "artifact_sha256", {}), (0, "all_head_inference_complete", False),
    (1, "native_receipt_sha256", "changed"), (1, "script_sha256", "changed"),
    (1, "state_count", 1), (0, "audit_execution_sha256", "changed")])
def test_receipt_scope_source_and_artifact_mismatches_rejected(receipts, which, key, value):
    receipts[which][key] = value
    with pytest.raises(ValueError):
        check_receipts(*receipts)
