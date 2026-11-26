import copy

import pytest

from revision.readout_comparison import CONDITIONS, CONTRASTS, check_ensemble
from tmqmg_es.provenance import object_sha256


def fixture():
    seeds = [1, 2, 3, 4, 5]
    split = {"train": ["a", "b"], "val": ["c"]}
    architecture = {"condition": {"name": CONDITIONS[0]}, "capacity": {"total_parameters": 17}}
    row = {"status": "frozen_validation_ensemble", "condition": CONDITIONS[0],
           "fixed_seeds": seeds, "state_count": 30, "solvents": ["gasphase", "acetone"],
           "test_data_used": False, "test_inference_authorized": False,
           "held_domain_inference_authorized": False, "architecture": architecture,
           "train_ids_sha256": object_sha256(split["train"]),
           "validation_ids_sha256": object_sha256(split["val"]),
           "members": [{"seed": s} for s in seeds]}
    row["content_sha256"] = object_sha256(row)
    return row, seeds, split, architecture


def test_valid_ensemble_and_fixed_contrasts():
    row, seeds, split, architecture = fixture()
    check_ensemble(row, CONDITIONS[0], seeds, split, architecture)
    assert len(CONTRASTS) == 4
    assert all(a in CONDITIONS and b in CONDITIONS and a != b for a, b in CONTRASTS)


@pytest.mark.parametrize("key,value", [
    ("test_data_used", True), ("test_inference_authorized", True),
    ("held_domain_inference_authorized", True), ("state_count", 29),
    ("solvents", ["acetone", "gasphase"]), ("validation_ids_sha256", "wrong"),
    ("train_ids_sha256", "wrong"), ("fixed_seeds", [5, 4, 3, 2, 1]),
    ("condition", CONDITIONS[1]), ("architecture", {"capacity": 0}),
    ("members", [{"seed": 1}] * 5), ("content_sha256", "wrong")])
def test_changed_scope_or_evidence_rejected(key, value):
    row, seeds, split, architecture = fixture()
    row = copy.deepcopy(row)
    row[key] = value
    with pytest.raises(ValueError):
        check_ensemble(row, CONDITIONS[0], seeds, split, architecture)
