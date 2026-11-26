"""Compute frozen paired contrasts from available outputs, without inference."""

import json
import argparse
from pathlib import Path

import numpy as np

from revision.audit_final_bootstrap import interval
from revision.generalization_regression_metrics import cohort_groups
from tmqmg_es.provenance import sha256_file


def load(root, task, plan):
    directory = root / f"revision/results/generalization_evaluation/task_{task['task_id']:03d}"
    run_path = directory / "run.json"
    if not run_path.exists():
        return None
    run = json.loads(run_path.read_text())
    assert run["status"] == "complete_pending_independent_audit"
    assert run["protocol_sha256"] == sha256_file(root / "revision/protocol_generalization_evaluation.json")
    assert run["authorization_sha256"] == sha256_file(root / "revision/generalization_evaluation_authorization_20261020.json")
    assert run["seeds"] == plan["seeds"]
    audit = json.loads((directory / "local_target_regression_audit.json").read_text())
    assert audit["run_sha256"] == sha256_file(run_path)
    # Verify the saved outputs against the run record before interpreting their values.
    for name, digest in run["output_sha256"].items():
        assert sha256_file(directory / name) == digest
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        result = {"ids": data["molecule_ids"].tolist(), "run_sha256": sha256_file(run_path)}
        for family in ("energy", "peak_energy"):
            result[family] = {key: data[f"{family}_{key}"] for key in ("target", "mask", "support")}
            result[family]["mean"] = data[f"{family}_prediction"].mean(0)
    assert result["ids"] == plan["cohorts"][task["cohort"]]["ids"]
    return result


def main(root, output=None, previous=None):
    plan_path = root / "revision/protocol_generalization_evaluation.json"
    plan = json.loads(plan_path.read_text())
    prior = {}
    if previous is not None:
        saved = json.loads(previous.read_text())
        assert saved['protocol_sha256'] == sha256_file(plan_path)
        assert saved['bootstrap'] == plan['bootstrap']
        prior = {item['index']: item for item in saved['results']}
    tasks = {t["task_id"]: t for t in plan["tasks"]}
    data = {i: load(root, t, plan) for i, t in tasks.items()}
    groups = {}
    results, unavailable = [], []
    for index, spec in enumerate(plan["contrasts"]):
        left, right = data[spec["left_task"]], data[spec["right_task"]]
        if left is None or right is None:
            unavailable.append(dict(index=index, specification=spec, reason="One or both completed outputs not locally available; no job-state inference."))
            continue
        if index in prior:
            item = prior[index]
            assert item['specification'] == spec
            assert item['left_run_sha256'] == left['run_sha256']
            assert item['right_run_sha256'] == right['run_sha256']
            results.append(item)
            continue
        assert left["ids"] == right["ids"]
        cohort = tasks[spec["left_task"]]["cohort"]
        assert cohort == tasks[spec["right_task"]]["cohort"]
        if cohort not in groups:
            groups[cohort] = cohort_groups(root, plan, plan["cohorts"][cohort])
        scores = {}
        for label, family, cols in (
            ("S1_MAE_eV", "energy", slice(0, 1)),
            ("visible_peak_energy_MAE_eV", "peak_energy", slice(1, 2)),
            ("E30_molecule_MAE_eV", "energy", slice(None)),
        ):
            l, r = left[family], right[family]
            np.testing.assert_array_equal(l["target"], r["target"])
            np.testing.assert_array_equal(l["mask"], r["mask"])
            common = (l["mask"] & l["support"][None] & r["support"][None])[..., cols]
            y = l["target"][..., cols]
            errors = np.abs(l["mean"][..., cols] - y) - np.abs(r["mean"][..., cols] - y)
            scores[label] = {}
            for s, solvent in enumerate(("gasphase", "acetone")):
                count = common[:, s].sum(1)
                keep = count > 0
                delta = np.where(common[:, s], errors[:, s], 0).sum(1)[keep] / count[keep]
                assert np.isfinite(delta).all()
                selected = groups[cohort][keep]
                ci = interval(delta, selected, plan["bootstrap"]["seed"], plan["bootstrap"]["resamples"])
                scores[label][solvent] = dict(delta_mae=float(delta.mean()) if len(delta) else None,
                    ci95=ci.tolist() if ci is not None else None, n_molecules=len(delta),
                    n_groups=len(set(selected)), paired_label_counts=common[:, s].sum(0).tolist())
        results.append(dict(index=index, specification=spec, left_run_sha256=left["run_sha256"],
                            right_run_sha256=right["run_sha256"], scores=scores))
        print(index, "computed frozen paired contrast", flush=True)
    output = output or root / "revision/results/available_final_contrasts_20261020_1903.json"
    with output.open("x") as handle:
        json.dump(dict(status="provisional_pending_remaining_audits", protocol_sha256=sha256_file(plan_path),
                       bootstrap=plan["bootstrap"], direction="left minus right; negative favors left",
                       historical_test="Not a fresh confirmatory holdout; no model selection from these results.",
                       results=results, unavailable=unavailable, new_inference=False,
                       reused_result_sha256=sha256_file(previous) if previous else None,
                       reused_indices=sorted(prior)), handle, indent=2)
        handle.write("\n")
    print(len(results), "computed;", len(unavailable), "unavailable", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--previous', type=Path)
    args = parser.parse_args()
    main(Path(__file__).resolve().parents[1], args.output, args.previous)
