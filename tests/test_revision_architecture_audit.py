from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from revision.architecture_controls import conditions, make_config
from revision.audit_architecture_training import REMOTE_ROOT, check_records, check_replay, check_saved_predictions
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256
from tmqmg_es.train.trainer import FROZEN_SEEDS


@pytest.fixture
def records():
    candidate = {"condition": conditions()[0]}
    seed = FROZEN_SEEDS[0]
    cfg = asdict(make_config(REMOTE_ROOT, candidate["condition"], seed))
    common = {"config_sha256": object_sha256(cfg), "data_fingerprint_sha256": "fingerprint", "best_epoch": 0}
    history = [{"epoch": i, "val_checkpoint_score": .2, "val_joint_molecule_mae_eV": .2,
                "val_joint_logf_mae": .05, "learning_rate": .0002, "seconds": 1.,
                "train_components": {"total": .3}, "val_gasphase_mae_eV": .21,
                "val_acetone_mae_eV": .19, "val_gasphase_logf_mae": .05,
                "val_acetone_logf_mae": .05} for i in range(41)]
    report = {**common, "config": cfg, "status": "valid", "scope": "training_and_validation_only",
              "study_status": "revision_r1_architecture", "history": history}
    run = {**common, "config": cfg, "status": "valid", "study_status": "revision_r1_architecture",
           "runtime": {"git_dirty": False, "git_commit": "commit"},
           "completed_runtime": {"git_dirty": False, "git_commit": "commit"}}
    checkpoint = {**common, "cfg": cfg, "best_validation_score": .2}
    cache = {"kind": "baseline", "receipt_sha256": "receipt", "cache_files_sha256": {"a": "digest"}}
    initialization = {"config": cfg, "condition": candidate["condition"], "protocol_sha256": "protocol",
                      "initialization": "scratch", "test_data_used": False, "cache_audit": cache}
    return [report, run, checkpoint, initialization, candidate, seed, "protocol", "fingerprint", cache, "commit"]


def test_selected_architecture_records_preserve_exact_frozen_configuration(records):
    cfg, epoch = check_records(*records)
    assert epoch == 0 and cfg.seed == FROZEN_SEEDS[0] and cfg.revision_readout == "mean"
    assert cfg.initial_checkpoint is None


@pytest.mark.parametrize("which,key,value", [
    (0, "status", "failed"), (0, "study_status", "revision_r1_geometry"),
    (1, "config_sha256", "changed"), (2, "data_fingerprint_sha256", "changed"),
    (2, "best_epoch", 1), (2, "best_validation_score", .19),
    (3, "initialization", "fine_tune"), (3, "test_data_used", True),
    (3, "cache_audit", {}), (3, "protocol_sha256", "changed"),
])
def test_architecture_audit_rejects_changed_records(records, which, key, value):
    broken = deepcopy(records)
    broken[which][key] = value
    with pytest.raises(ValueError):
        check_records(*broken)


def test_architecture_audit_rejects_different_seed_dirty_source_and_incomplete_training(records):
    broken = deepcopy(records)
    broken[5] = FROZEN_SEEDS[1]
    with pytest.raises(ValueError, match="configuration"):
        check_records(*broken)
    broken = deepcopy(records)
    broken[1]["completed_runtime"]["git_dirty"] = True
    with pytest.raises(ValueError, match="execution"):
        check_records(*broken)
    broken = deepcopy(records)
    broken[0]["history"].pop()
    with pytest.raises(ValueError, match="did not reach"):
        check_records(*broken)
    broken = deepcopy(records)
    broken[0]["history"][0]["val_acetone_logf_mae"] = float("nan")
    with pytest.raises(ValueError, match="solvent-resolved"):
        check_records(*broken)


def state_arrays():
    ids = ["A", "B"]
    columns, arrays, metrics = {}, {"molecule_ids": np.array(ids)}, {}
    for solvent in C.SOLVENTS:
        for family, suffix in (("energy", ""), ("logf", "_logf")):
            y = np.full((2, 30), 2. if family == "energy" else .125, np.float32)
            p = y + .125
            for state in range(1, 31):
                key = f"E_{state}_{solvent}_eV" if family == "energy" else f"logf_{state}_{solvent}"
                columns[key] = y[:, state-1]
            arrays[f"{solvent}{suffix}_target"] = y
            arrays[f"{solvent}{suffix}_prediction"] = p
            metrics[f"{solvent}{suffix}_mae" + ("_eV" if family == "energy" else "")] = .125
    report = {"final_validation": metrics, "best_validation_score": .125,
              "best_val_joint_molecule_mae_eV": .125, "best_val_joint_logf_mae": .125}
    return arrays, pd.DataFrame(columns, index=ids), ids, report


def test_architecture_saved_arrays_check_both_solvents_all_thirty_states():
    arrays, table, ids, report = state_arrays()
    metrics, saved = check_saved_predictions(arrays, table, ids, report)
    assert metrics["joint_molecule_mae_eV"] == .125 and len(saved) == 4
    for mutation in ("ids", "target", "states", "negative", "score"):
        bad, bad_report = deepcopy(arrays), deepcopy(report)
        if mutation == "ids":
            bad["molecule_ids"] = bad["molecule_ids"][::-1]
        elif mutation == "target":
            bad["acetone_logf_target"][0, 29] += .01
        elif mutation == "states":
            bad["gasphase_prediction"] = bad["gasphase_prediction"][:, :29]
        elif mutation == "negative":
            bad["gasphase_prediction"][0, 0] = -.01
        else:
            bad_report["best_val_joint_logf_mae"] = .01
        with pytest.raises((ValueError, AssertionError)):
            check_saved_predictions(bad, table, ids, bad_report)


def test_architecture_all_head_replay_is_checked_locally_too():
    arrays, table, ids, report = state_arrays()
    _, saved = check_saved_predictions(arrays, table, ids, report)
    replay = {f"{family}_prediction": np.stack([saved[f"{s}{suffix}"] for s in C.SOLVENTS], axis=1)[None]
              for family, suffix in (("energy", ""), ("logf", "_logf"))}
    assert set(check_replay(replay, saved).values()) == {0.}
    replay["logf_prediction"][0, 1, 1, 29] += .01
    with pytest.raises(AssertionError):
        check_replay(replay, saved)
