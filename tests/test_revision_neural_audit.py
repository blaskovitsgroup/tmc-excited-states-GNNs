import copy

import numpy as np
import pandas as pd
import pytest

from revision.audit_xtb_training import selected_epoch
from revision.audit_richer_predictions import check_receipt
from revision.audit_neural_validation import FAMILIES, check_arrays
from revision.descriptor_baselines import target_arrays
from tmqmg_es import config as C


def history(scores):
    return [{"epoch": i, "val_checkpoint_score": score, "val_joint_molecule_mae_eV": score,
             "val_joint_logf_mae": .05, "learning_rate": .0002, "seconds": 1.,
             "train_components": {"total": .2}} for i, score in enumerate(scores)]


def test_checkpoint_selection_respects_min_delta_not_unqualified_argmin():
    # A slightly smaller score does not replace the selected checkpoint.
    assert selected_epoch(history([.5, .4, .39995, .39994]), 1e-4, 2, 300) == (1, .4)
    assert selected_epoch(history([.5, .4]), 1e-4, 40, 2) == (1, .4)


def test_incomplete_nonfinite_or_overrun_history_is_rejected():
    with pytest.raises(ValueError, match="did not reach"):
        selected_epoch(history([.5, .4]), 1e-4, 40, 300)
    with pytest.raises(ValueError, match="beyond"):
        selected_epoch(history([.5, .6, .7, .8]), 1e-4, 2, 300)
    with pytest.raises(ValueError, match="Nonfinite"):
        selected_epoch(history([.5, float("nan")]), 1e-4, 2, 2)
    rows = history([.5, .4])
    rows[1]["epoch"] = 3
    with pytest.raises(ValueError, match="reordered"):
        selected_epoch(rows, 1e-4, 40, 2)


def test_richer_receipts_reject_smoke_scope_or_missing_family_mismatches():
    protocol = {"families": ["energy", "logf"], "tuning_seed": 123}
    task = {"status": "complete_audited", "tier": "x", "solvent_mode": "separate", "setting": "fixed",
            "scope": "training_validation_only", "test_data_used": False, "smoke": True, "seed": 123,
            "completed": protocol["families"], "protocol_sha256": "p", "source_manifest_sha256": "s"}
    audit = {"status": "passed", "scope": "training_validation_only", "test_data_used": False, "smoke": True,
             "n_task_families": 2, "protocol_sha256": "p", "source_manifest_sha256": "s",
             "native_validation_replay": "exact_array_equality",
             "rows": [{"family": f, "native_replay_max_difference": 0.} for f in protocol["families"]]}
    args = (("x", "separate", "fixed"), protocol, True, "p", "s")
    check_receipt(task, audit, *args)
    with pytest.raises(ValueError, match="mismatched"):
        check_receipt({**task, "test_data_used": True}, audit, *args)
    bad = copy.deepcopy(audit)
    bad["rows"] = bad["rows"][:1] * 2
    with pytest.raises(ValueError, match="duplicate"):
        check_receipt(task, bad, *args)
    with pytest.raises(ValueError, match="mismatched"):
        check_receipt(task, audit, args[0], protocol, False, "p", "s")


@pytest.fixture
def all_heads():
    ids = ["a", "b", "c"]
    cols = {}
    for solvent in C.SOLVENTS:
        for i in range(1, 31):
            cols[f"E_{i}_{solvent}_eV"] = [1.+i*.1] * 3
            cols[f"logf_{i}_{solvent}"] = [.05] * 3
        for region in C.REGIONS:
            cols[f"mask_peak_{region}_{solvent}"] = [True, False, True]
            cols[f"E_max_{region}_{solvent}_eV"] = [2., np.nan, 3.]
            cols[f"f_max_{region}_{solvent}"] = [.01, np.nan, .2]
            cols[f"sigma_{region}_{solvent}"] = [3., np.nan, 40.]
        cols[f"mask_ct_{solvent}"] = [True, False, True]
        cols[f"transition_nature_vis_{solvent}"] = [C.CT_CLASSES[0], None, C.CT_CLASSES[1]]
        cols[f"mask_nto_{solvent}"] = [True, False, True]
        for side in ("occ", "virt"):
            cols[f"M_frac_{side}_{solvent}"] = [.1, np.nan, .7]
    table = pd.DataFrame(cols, index=ids)
    arrays = {"molecule_ids": np.asarray(ids)}
    for family in FAMILIES:
        y, mask = target_arrays(table, family)
        if family == "ct":
            arrays["ct_target"] = np.nan_to_num(y[..., 0], nan=-1).astype(int)
            arrays["ct_probability"] = np.full((1, 3, 2, 4), .25)
            arrays["ct_mask"] = mask[..., 0]
        else:
            arrays[f"{family}_target"] = y.astype(np.float32)
            key = "band_probability" if family == "band" else f"{family}_prediction"
            arrays[key] = np.nan_to_num(y.astype(np.float32), nan=.1)[None]
            if family.startswith("peak_"):
                arrays["peak_mask"] = mask
            if family == "nto":
                arrays["nto_mask"] = mask[..., 0]
    return arrays, table, ids


def test_all_head_audit_keeps_thirty_states_and_masked_auxiliary_labels(all_heads):
    arrays, table, ids = all_heads
    result = check_arrays(arrays, table, ids)
    assert set(result) == set(FAMILIES)
    assert result["energy"]["valid_labels_by_solvent_output"] == [[3]*30, [3]*30]
    assert result["nto"]["valid_labels_by_solvent_output"] == [[2, 2], [2, 2]]
    assert result["ct"]["valid_labels_by_solvent_output"] == [[2], [2]]


def test_all_head_audit_rejects_wrong_rows_masks_and_probabilities(all_heads):
    arrays, table, ids = all_heads
    with pytest.raises(ValueError, match="IDs/order"):
        check_arrays(arrays, table, ids[::-1])
    bad = copy.deepcopy(arrays)
    bad["ct_mask"][1, 0] = True
    with pytest.raises(AssertionError):
        check_arrays(bad, table, ids)
    bad = copy.deepcopy(arrays)
    bad["band_probability"][0, 0, 0, 0] = 1.01
    with pytest.raises(RuntimeError, match="probabilities outside"):
        check_arrays(bad, table, ids)
    bad = copy.deepcopy(arrays)
    bad["energy_prediction"] = bad["energy_prediction"][..., :29]
    with pytest.raises(RuntimeError, match="shape"):
        check_arrays(bad, table, ids)
