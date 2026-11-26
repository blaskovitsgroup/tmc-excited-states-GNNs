"""Replay continuous baseline intervals without the production bootstrap routine."""

import json
from pathlib import Path

import numpy as np

from revision.generalization_baseline_scoring import load_constants
from revision.generalization_regression_metrics import cohort_groups
from tmqmg_es.provenance import sha256_file


def interval(delta, groups, seed, resamples):
    totals = {}
    # Walk the inputs together. Strict pairing catches different lengths instead of silently dropping
    # trailing entries.
    for value, group in zip(delta, groups, strict=True):
        total, count = totals.get(group, (0.0, 0))
        totals[group] = (total + value, count + 1)
    if len(totals) < 2:
        return None
    sums, counts = np.asarray([totals[g] for g in sorted(totals)]).T
    # Start the random draws from the recorded seed so the same calculation can be repeated.
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0, resamples, 32):
        draw = rng.integers(0, len(totals), (min(32, resamples - start), len(totals)))
        values.extend((sums[draw].sum(1) / counts[draw].sum(1)).tolist())
    return np.quantile(values, [0.025, 0.975])


def audit(root, directory):
    run = json.loads((directory / "run.json").read_text())
    plan_path = root / "revision/protocol_generalization_evaluation.json"
    assert sha256_file(plan_path) == run["protocol_sha256"]
    plan = json.loads(plan_path.read_text())
    task = next(t for t in plan["tasks"] if t["task_id"] == run["task_id"])
    groups = cohort_groups(root, plan, plan["cohorts"][task["cohort"]])
    fitted = load_constants(root, task)
    # Verify the saved outputs against the run record before interpreting their values.
    for name, digest in run["output_sha256"].items():
        assert sha256_file(directory / name) == digest
    report = json.loads((directory / "metrics.json").read_text())["baselines"]["continuous"]
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        for name, block in report.items():
            family = "logf" if name == "raw_f" else name
            y = data[family + "_target"].copy()
            prediction = data[family + "_prediction"].mean(0)
            if name == "raw_f":
                # Undo the log(1 + x) transform before working in the original units.
                y, prediction = np.expm1(y), np.expm1(prediction)
            constants = fitted["continuous"][name]
            baseline = np.asarray(constants["mean"], dtype=float)
            mask = (data[family + "_mask"] & data[family + "_support"][None]
                    & (np.asarray(constants["counts"]) > 0)[None])
            for s, solvent in enumerate(("gasphase", "acetone")):
                count = mask[:, s].sum(1)
                keep = count > 0
                error = np.abs(prediction[:, s] - y[:, s]) - np.abs(baseline[s] - y[:, s])
                delta = np.where(mask[:, s], error, 0).sum(1)[keep] / count[keep]
                selected_groups = groups[keep]
                result = block["paired_model_minus_training_mean"]["solvents"][solvent]
                n_groups = len(set(selected_groups))
                assert result["n_molecules"] == len(delta)
                assert result["n_identity_geometry_groups"] == n_groups
                assert result["resamples"] == (plan["bootstrap"]["resamples"] if n_groups >= 2 else 0)
                ci = interval(delta, selected_groups, plan["bootstrap"]["seed"], plan["bootstrap"]["resamples"])
                if ci is None:
                    assert result["ci95"] is None
                else:
                    # Compare the recomputed numbers with their reference values, allowing the stated
                    # numerical tolerance.
                    np.testing.assert_allclose(result["ci95"], ci, rtol=1e-10, atol=1e-12)
    with (directory / "local_bootstrap_audit.json").open("x") as handle:
        json.dump(dict(status="passed_independent_continuous_baseline_bootstrap",
                       task_id=run["task_id"], run_sha256=sha256_file(directory / "run.json"),
                       grouping="Hash-checked production cohort closure reused; resampling and aggregation independently implemented.",
                       remaining="Other contrasts, controls and checkpoint audit remain separate."), handle, indent=2)
        handle.write("\n")
    print(run["task_id"], "passed continuous baseline bootstrap", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "revision/results/generalization_evaluation").glob("task_*/local_continuous_baseline_audit.json")):
        if not (path.parent / "local_bootstrap_audit.json").exists():
            audit(root, path.parent)
