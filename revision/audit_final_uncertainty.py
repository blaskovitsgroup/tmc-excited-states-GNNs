"""Independent interval and uncertainty-bin replay; no calibration fitting."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from tmqmg_es.provenance import sha256_file


def interval(error, std, report):
    assert report["n"] == error.size
    assert report["zero_std_count"] == int(np.count_nonzero(std == 0))
    for key, value in (
        ("coverage_68", np.count_nonzero(error <= std) / error.size if error.size else None),
        ("coverage_95", np.count_nonzero(error <= 1.96 * std) / error.size if error.size else None),
        ("mean_95_full_width_eV", float(np.mean(3.92 * std)) if error.size else None),
    ):
        if value is None:
            assert report[key] is None
        else:
            # Compare the recomputed numbers with their reference values, allowing the stated
            # numerical tolerance.
            np.testing.assert_allclose(report[key], value, rtol=1e-10, atol=1e-12)


def audit(root, directory):
    record = json.loads((directory / "run.json").read_text())
    plan_path = root / "revision/protocol_generalization_evaluation.json"
    assert record["protocol_sha256"] == sha256_file(plan_path)
    plan = json.loads(plan_path.read_text())
    task = next(t for t in plan["tasks"] if t["task_id"] == record["task_id"])
    # Verify the saved outputs against the run record before interpreting their values.
    for name, digest in record["output_sha256"].items():
        assert sha256_file(directory / name) == digest
    report = json.loads((directory / "metrics.json").read_text())["energy_uncertainty"]
    scale = task["energy_uncertainty_calibration"]["epistemic_variance_scale"]
    assert report["frozen_variance_scale"] == scale and scale > 0
    assert report["member_variance_ddof"] == 0 and not report["variance_floor_applied_at_evaluation"]
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        members, y = data["energy_prediction"], data["energy_target"]
        mask = data["energy_mask"]
        valid = mask & data["energy_support"][None]
        ids = data["molecule_ids"]
        assert members.shape == (5, len(ids), 2, 30)
        mean = np.sum(members, axis=0) / 5
        std = np.sqrt(np.sum((members - mean[None]) ** 2, axis=0) / 5)
        error = np.abs(mean - y)
        for s, solvent in enumerate(("gasphase", "acetone")):
            block = report["solvents"][solvent]
            np.testing.assert_array_equal(block["reference_counts"], mask[:, s].sum(0))
            np.testing.assert_array_equal(block["scored_counts"], valid[:, s].sum(0))
            for name, factor in (("raw", 1), ("frozen_validation_scaled", np.sqrt(scale))):
                sigma = std[:, s] * factor
                interval(error[:, s][valid[:, s]], sigma[valid[:, s]], block["intervals"][name]["pooled"])
                for state in range(30):
                    selected = valid[:, s, state]
                    interval(error[selected, s, state], sigma[selected, state],
                             block["intervals"][name]["by_state"][state])
            for name, cols in (("molecule_mean30", slice(None)), ("s1", slice(0, 1))):
                selected = valid[:, s, cols]
                counts = selected.sum(1)
                keep = counts > 0
                err = np.where(selected, error[:, s, cols], 0).sum(1)[keep] / counts[keep]
                spread = np.where(selected, std[:, s, cols], 0).sum(1)[keep] / counts[keep]
                row = block[name]
                assert row["n"] == len(err)
                corr = spearmanr(spread, err).statistic if len(err) > 1 and np.ptp(spread) and np.ptp(err) else np.nan
                if np.isfinite(corr):
                    np.testing.assert_allclose(row["spearman_error_spread"], corr, atol=1e-10)
                else:
                    assert row["spearman_error_spread"] is None
                order = sorted(range(len(err)), key=lambda i: (spread[i], ids[keep][i]))
                # Walk the inputs together. Strict pairing catches different lengths instead of
                # silently dropping trailing entries.
                for expected, indices in zip(row["equal_count_spread_bins"], np.array_split(order, 10), strict=True):
                    assert expected["n"] == len(indices)
                    if len(indices):
                        np.testing.assert_allclose(expected["mae_eV"], err[indices].mean())
                        np.testing.assert_allclose(expected["mean_raw_std_eV"], spread[indices].mean())
    with (directory / "local_uncertainty_audit.json").open("x") as handle:
        json.dump(dict(status="passed_independent_uncertainty_replay", task_id=record["task_id"],
                       run_sha256=sha256_file(directory / "run.json"), refitting=False,
                       remaining="Checkpoint, baseline and bootstrap audits remain separate."), handle, indent=2)
        handle.write("\n")
    print(record["task_id"], "passed uncertainty replay", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "revision/results/generalization_evaluation").glob("task_*/local_target_regression_audit.json")):
        if not (path.parent / "local_uncertainty_audit.json").exists():
            audit(root, path.parent)
