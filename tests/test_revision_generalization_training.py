from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from revision import audit_generalization_training as A
from revision import audit_generalization_readiness as R
from revision.generalization_neural import make_config
from revision.train_generalization import TRAIN_EXECUTION, check_gate_record, task_spec
from tmqmg_es.provenance import object_sha256

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "revision/protocol_generalization.json").read_text())


def test_task_mapping_covers_all_frozen_runs_once():
    tasks = [task_spec(PROTOCOL, i) for i in range(220)]
    assert len(set(tasks)) == 220
    assert "learning_1.0" not in {s for s, _, _ in tasks}
    for study, condition, seed in tasks:
        make_config(A.REMOTE_ROOT, study, condition, seed, PROTOCOL)
    for i in (-1, 220):
        with pytest.raises(ValueError):
            task_spec(PROTOCOL, i)


@pytest.fixture
def records():
    cfg = asdict(make_config(A.REMOTE_ROOT, "learning_0.01", "painn_3d", PROTOCOL["seeds"][0], PROTOCOL))
    common = {"config_sha256": object_sha256(cfg), "data_fingerprint_sha256": "fingerprint", "best_epoch": 0}
    history = [{"epoch": i, "val_checkpoint_score": .2, "val_joint_molecule_mae_eV": .2,
                "val_joint_logf_mae": .05, "learning_rate": .0002, "seconds": 1.,
                "train_components": {"total": .3}, "val_gasphase_mae_eV": .21,
                "val_acetone_mae_eV": .19, "val_gasphase_logf_mae": .05,
                "val_acetone_logf_mae": .05} for i in range(41)]
    runtime = {"git_dirty": False, "git_commit": "commit", "slurm_job_id": "123",
               "torch": {"cuda_available": True}}
    report = {**common, "config": cfg, "status": "valid", "scope": "training_and_validation_only",
              "study_status": "revision_r1_generalization", "history": history}
    run = {**common, "config": cfg, "status": "valid", "study_status": "revision_r1_generalization",
           "runtime": runtime, "completed_runtime": deepcopy(runtime)}
    checkpoint = {**common, "cfg": cfg, "best_validation_score": .2}
    cache = {"kind": "xyz", "receipt_sha256": "receipt"}
    initialization = {"study": "learning_0.01", "condition": "painn_3d", "seed": cfg["seed"],
                      "protocol_sha256": A.PROTOCOL_HASH, "initialization": "scratch", "config": cfg,
                      "test_data_used": False, "held_domain_targets_used": False, "cache_audit": cache,
                      "readiness_sha256": "readiness", "training_source_manifest_sha256": "source",
                      "label_support_sha256": "support", "runtime": deepcopy(runtime)}
    return [report, run, checkpoint, initialization, cfg, "fingerprint", "learning_0.01", "painn_3d",
            cache, "readiness", "commit", "source", "support"]


def test_records_follow_inner_only_checkpoint_rule(records):
    cfg, epoch = A.check_records(*records)
    assert epoch == 0 and cfg.initial_checkpoint is None and not cfg.resume


@pytest.mark.parametrize("which,key,value", [
    (0, "status", "failed"), (0, "scope", "test"), (0, "study_status", "revision_r1_architecture"),
    (1, "config_sha256", "changed"), (2, "data_fingerprint_sha256", "changed"),
    (2, "best_epoch", 1), (2, "best_validation_score", .19), (3, "initialization", "fine_tune"),
    (3, "test_data_used", True), (3, "held_domain_targets_used", True),
    (3, "readiness_sha256", "changed"), (3, "label_support_sha256", "changed"),
    (3, "cache_audit", {}), (3, "seed", 1), (3, "training_source_manifest_sha256", "changed"),
])
def test_records_reject_changed_provenance(records, which, key, value):
    records[which][key] = value
    with pytest.raises(ValueError):
        A.check_records(*records)


def test_records_reject_nonfinite_history_dirty_runtime_and_premature_stop(records):
    for key, value in (("val_acetone_logf_mae", np.nan), ("seconds", np.nan), ("seconds", -1)):
        bad = deepcopy(records)
        bad[0]["history"][0][key] = value
        with pytest.raises(ValueError):
            A.check_records(*bad)
    bad = deepcopy(records)
    bad[0]["history"].pop()
    with pytest.raises(ValueError):
        A.check_records(*bad)
    bad = deepcopy(records)
    bad[3]["runtime"]["git_dirty"] = True
    with pytest.raises(ValueError):
        A.check_records(*bad)


def release_record():
    studies = [s for s, v in PROTOCOL["studies"].items() if v["new_training_required"]]
    tiers = [t["name"] for t in PROTOCOL["descriptor_training"]["tiers"]]
    files = {}
    for study in studies:
        files[f"revision/data/generalization/{study}/audit.json"] = "digest"
        files[f"revision/results/generalization_optimizer_smoke/{study}/local_audit.json"] = "digest"
        for tier in tiers:
            files[f"revision/results/generalization_descriptor_smoke/{study}/{tier}/local_audit.json"] = "digest"
    return {"status": "passed", "scope": "generalization_training_readiness_only", "test_data_used": False,
            "held_domain_targets_used": False, "test_inference_authorized": False,
            "held_domain_inference_authorized": False, "protocol_sha256": A.PROTOCOL_HASH,
            "training_execution": TRAIN_EXECUTION, "training_source_manifest_sha256": "source",
            "studies": studies, "neural_conditions": list(PROTOCOL["neural_models"]), "descriptor_tiers": tiers,
            "neural_smokes_audited": 44, "descriptor_smokes_audited": 22, "planned_neural_fits": 220,
            "seeds": PROTOCOL["seeds"], "verified_files_sha256": files}


def test_release_requires_every_prespecified_study_condition_and_all_checks():
    record = release_record()
    check_gate_record(record, PROTOCOL, "source")
    for key, value in (("test_inference_authorized", True), ("held_domain_inference_authorized", True),
                       ("neural_smokes_audited", 43), ("descriptor_smokes_audited", 21),
                       ("planned_neural_fits", 219), ("seeds", PROTOCOL["seeds"][:-1]),
                       ("studies", record["studies"][:-1]), ("training_source_manifest_sha256", "changed")):
        bad = deepcopy(record)
        bad[key] = value
        with pytest.raises(ValueError):
            check_gate_record(bad, PROTOCOL, "source")
    for missing in record["verified_files_sha256"]:
        bad = deepcopy(record)
        del bad["verified_files_sha256"][missing]
        with pytest.raises(ValueError):
            check_gate_record(bad, PROTOCOL, "source")


def test_smoke_scope_cannot_be_substituted():
    common = {"status": "passed", "study": "learning_0.01", "protocol_sha256": A.PROTOCOL_HASH,
              "test_data_used": False, "held_domain_targets_used": False}
    neural = {**common, "n_conditions": 4, "n_steps_per_condition": 2, "trained_weights_discarded": True,
              "production_training_authorized": False, "execution": R.NEURAL_EXECUTION,
              "source_manifest_sha256": R.NEURAL_SOURCE}
    descriptor = {**common, "tier": "geometry", "smoke": True, "native_model_replay": False,
                  "source_manifest_sha256": R.TREE_SOURCE, "auditor_source_manifest_sha256": R.TREE_AUDIT_SOURCE,
                  "families": dict.fromkeys(R.FAMILIES, {})}
    R.check_smoke_audits(neural, descriptor, "learning_0.01", "geometry")
    for changes in ({"smoke": False}, {"native_model_replay": True}, {"tier": "unknown"},
                    {"held_domain_targets_used": True}, {"families": dict.fromkeys(range(8), {})}):
        with pytest.raises(ValueError):
            R.check_smoke_audits(neural, descriptor | changes, "learning_0.01", "geometry")


@pytest.fixture
def synthetic_arrays(monkeypatch):
    table = pd.DataFrame(index=["T", "V1", "V2"])
    split = {"train": ["T"], "val": ["V1", "V2"]}
    targets, masks = {}, {}
    arrays = {"molecule_ids": np.array(split["val"])}
    for family in A.FAMILIES:
        w = 30 if family in ("energy", "logf") else 1 if family == "ct" else 2 if family == "nto" else 3
        y = np.zeros((3, 2, w)) if family == "ct" else np.full((3, 2, w), .5)
        mask = np.ones(y.shape, bool)
        targets[family], masks[family] = y, mask
        target = y[1:].astype(np.float32)
        if family == "ct":
            target = target[..., 0].astype(int)
            p = np.zeros((1, 2, 2, 4), dtype=np.float32)
            p[..., 0] = 1
        else:
            p = target[None].copy()
        arrays[family + "_target"] = target.copy()
        arrays[family + ("_probability" if family in ("ct", "band") else "_prediction")] = p
    arrays["peak_mask"] = np.ones((2, 2, 3), bool)
    arrays["ct_mask"] = arrays["nto_mask"] = np.ones((2, 2), bool)

    def get_targets(rows, family):
        indices = table.index.get_indexer(rows.index)
        return targets[family][indices], masks[family][indices]
    monkeypatch.setattr(A, "target_arrays", get_targets)
    return arrays, table, split, targets, masks


def test_all_heads_scored_with_training_support_and_visible_masks(synthetic_arrays):
    arrays, table, split, targets, masks = synthetic_arrays
    rows = A.check_inner_arrays(arrays, table, split)
    assert len(rows) == 8 and rows["energy"]["scored_labels"] == 120
    assert rows["ct"]["scored_labels"] == 4 and rows["nto"]["scored_labels"] == 8
    masks["nto"][0, 0, 1] = False
    rows = A.check_inner_arrays(arrays, table, split)
    assert rows["nto"]["scored_labels"] == 6
    assert rows["nto"]["score_by_solvent"]["gasphase"]["per_output_metric"][1] is None
    masks["nto"][0] = False
    rows = A.check_inner_arrays(arrays, table, split)
    assert rows["nto"]["score"] is None and rows["nto"]["scored_labels"] == 0


@pytest.mark.parametrize("mutation", ["ids", "states", "target", "mask", "ct_probability", "nto_range", "nan", "order"])
def test_all_head_checks_reject_invalid_arrays(synthetic_arrays, mutation):
    arrays, table, split, _, _ = synthetic_arrays
    if mutation == "ids":
        arrays["molecule_ids"] = np.array(["OUTER", "V2"])
    elif mutation == "states":
        arrays["logf_prediction"] = arrays["logf_prediction"][..., :29]
    elif mutation == "target":
        arrays["logf_target"][0, 1, 29] += .1
    elif mutation == "mask":
        arrays["peak_mask"][0, 1, 0] = False
    elif mutation == "ct_probability":
        arrays["ct_probability"][0, 0, 1, 1] = .1
    elif mutation == "nto_range":
        arrays["nto_prediction"][0, 0, 1, 1] = 1.01
    elif mutation == "nan":
        arrays["peak_logwidth_prediction"][0, 0, 1, 1] = np.nan
    else:
        arrays["energy_prediction"][0, 0, 1, 29] = .4
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        A.check_inner_arrays(arrays, table, split)


def test_real_inner_validation_targets_match_existing_all_head_export():
    prediction = ROOT / "revision/results/architecture_validation/graph_baseline_mean_seed1409281222/predictions.npz"
    if not prediction.exists():
        pytest.skip("Requires the already-audited architecture validation export; no inference performed")
    table, split, _, _ = A.load_inner(ROOT, "learning_0.01")
    with np.load(prediction, allow_pickle=False) as arrays:
        rows = A.check_inner_arrays(arrays, table, split)
    assert rows["energy"]["scored_labels"] == 7431 * 2 * 30
    assert len(rows["logf"]["per_output_metric"]) == 30
