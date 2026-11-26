"""Independent state-index solvent-shift and baseline score reconstruction."""

import json
from pathlib import Path

import numpy as np

from revision.audit_final_targets_regression import check_score
from revision.generalization_baseline_scoring import load_constants
from tmqmg_es.provenance import sha256_file


def check_matrix(actual, prediction, mask, report):
    check_score(actual[mask], prediction[mask], report["pooled"])
    assert len(report["by_output"]) == actual.shape[1]
    for j, row in enumerate(report["by_output"]):
        check_score(actual[:, j][mask[:, j]], prediction[:, j][mask[:, j]], row)
    # Average the available errors within each molecule first, so a molecule with more reported
    # outputs does not get more votes.
    molecule_errors = [
        np.abs(prediction[i, selected] - actual[i, selected]).mean()
        for i, selected in enumerate(mask) if selected.any()
    ]
    assert report["n_molecules"] == len(molecule_errors)
    if molecule_errors:
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(report["molecule_weighted_mae"], np.mean(molecule_errors), atol=1e-12)
    else:
        assert report["molecule_weighted_mae"] is None


def audit(root, directory):
    run = json.loads((directory / "run.json").read_text())
    previous = json.loads((directory / "local_target_regression_audit.json").read_text())
    assert previous["run_sha256"] == sha256_file(directory / "run.json")
    plan_path = root / "revision/protocol_generalization_evaluation.json"
    assert sha256_file(plan_path) == run["protocol_sha256"]
    plan = json.loads(plan_path.read_text())
    task = next(t for t in plan["tasks"] if t["task_id"] == run["task_id"])
    fitted = load_constants(root, task)
    # Verify the saved outputs against the run record before interpreting their values.
    for name, digest in run["output_sha256"].items():
        assert sha256_file(directory / name) == digest
    report = json.loads((directory / "metrics.json").read_text())["baselines"]["state_index_solvent_shift"]
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        target = data["energy_target"].astype(float)
        prediction = data["energy_prediction"].mean(0).astype(float)
        mask, support = data["energy_mask"], data["energy_support"]
        assert target.shape[1:] == (2, 30)
        # Subtract gas-phase energy from acetone energy for each molecule and state rank. A negative
        # shift means the state is lower in acetone.
        actual = target[:, 1] - target[:, 0]
        estimated = prediction[:, 1] - prediction[:, 0]
        reference = mask[:, 0] & mask[:, 1]
        valid = reference & support[0] & support[1]
        bs = np.asarray(fitted["shift_counts"]) > 0
        # Reuse the same values across the requested dimensions so they line up with the entries
        # being compared.
        baseline = np.broadcast_to(np.asarray(fitted["shift_mean"], dtype=float), actual.shape)
        common = valid & bs
        np.testing.assert_array_equal(report["reference_counts"], reference.sum(0))
        np.testing.assert_array_equal(report["scored_counts"], valid.sum(0))
        np.testing.assert_array_equal(report["training_mean_support"], bs)
        np.testing.assert_array_equal(report["common_label_counts"], common.sum(0))
        zero = np.zeros_like(actual)
        for key, pred, selected in (
            ("model", estimated, valid), ("zero_shift", zero, valid),
            ("training_mean_all_supported", baseline, reference & bs),
            ("common_support_model", estimated, common),
            ("common_support_training_mean", baseline, common),
            ("common_support_zero", zero, common),
        ):
            check_matrix(actual, pred, selected, report[key])
    with (directory / "local_shift_control_audit.json").open("x") as handle:
        json.dump(dict(status="passed_independent_state_index_shift_controls",
                       task_id=run["task_id"], run_sha256=sha256_file(directory / "run.json"),
                       definition="Acetone minus gasphase; same ranked state index, not character-tracked.",
                       constants_refitted=False), handle, indent=2)
        handle.write("\n")
    print(run["task_id"], "passed shift controls", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "revision/results/generalization_evaluation").glob("task_*/local_target_regression_audit.json")):
        if not (path.parent / "local_shift_control_audit.json").exists():
            audit(root, path.parent)
