from copy import deepcopy

import pytest

from revision.generalization_protocol import NEURAL, TIERS, compute_budget, study_records
from tmqmg_es.provenance import object_sha256


def designs():
    split = {"train": ["A", "B", "C"], "val": ["D", "E"]}
    parts = {"train": ["A", "B"], "val": ["D"], "held_out_domain": ["C", "E"],
             "group_companions_excluded": []}
    row = {"partitions": parts, "counts": {p: len(v) for p, v in parts.items()},
           "ids_sha256": {p: object_sha256(v) for p, v in parts.items()}}
    curves = {f: {"train": ids, "molecules": len(ids), "ids_sha256": object_sha256(ids)}
              for f, ids in (("0.01", ["A"]), ("0.1", ["A", "B"]), ("0.5", ["A", "B"]),
                             ("1.0", split["train"]))}
    covariate = {"domains": {"metal_Fe": row}, "learning_subsets": curves,
                 "learning_validation_ids_sha256": object_sha256(split["val"])}
    ligand = {"domains": {"triphenylphosphine": deepcopy(row)}}
    return covariate, ligand, split


def test_generalization_reuses_only_full_learning_anchor():
    records = study_records(*designs())
    assert len(records) == 6
    assert [k for k, r in records.items() if not r["new_training_required"]] == ["learning_1.0"]
    assert all(r["new_training_required"] for r in records.values() if r["kind"] == "held_domain")
    assert len(NEURAL) == 4 and TIERS == ("geometry", "structure_nbo_gs")
    budget = compute_budget({str(i): {"new_training_required": i < 11} for i in range(12)})
    assert budget["new_neural_fits"] == 220
    assert budget["descriptor_search_tasks"] == budget["descriptor_remaining_seed_tasks"] == 88
    assert budget["neural_optimizer_smokes"] == 44


@pytest.mark.parametrize("fault", ["foreign", "overlap", "digest", "role", "nesting", "validation"])
def test_generalization_rejects_changed_partitions(fault):
    covariate, ligand, split = designs()
    row = covariate["domains"]["metal_Fe"]
    if fault == "foreign":
        row["partitions"]["train"][0] = "TEST_ID"
    elif fault == "overlap":
        row["partitions"]["held_out_domain"].append("A")
    elif fault == "digest":
        row["ids_sha256"]["val"] = "changed"
    elif fault == "role":
        row["partitions"]["train"] = ["D"]
        row["partitions"]["val"] = ["A", "B"]
    elif fault == "nesting":
        covariate["learning_subsets"]["0.1"]["train"] = ["B"]
    else:
        covariate["learning_validation_ids_sha256"] = "changed"
    with pytest.raises(ValueError):
        study_records(covariate, ligand, split)
