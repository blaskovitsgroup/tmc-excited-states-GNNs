"""Replay authorized original labels and independently recompute regression scores."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision.descriptor_baselines import target_arrays
from revision.generalization_outer_inputs import load_outer_table
from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file


def check_score(y, prediction, record):
    assert record["n"] == len(y)
    if not len(y):
        return
    residual = prediction - y
    values = dict(mae=np.abs(residual).mean(),
                  rmse=np.sqrt(np.square(residual).mean()), signed_error=residual.mean())
    total = np.square(y - y.mean()).sum()
    if len(y) >= 2 and total > 0:
        values["r2"] = 1 - np.square(residual).sum() / total
    for key, value in values.items():
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(record[key], value, rtol=1e-9, atol=1e-10)


def audit(root, task_id):
    directory = root / f"revision/results/generalization_evaluation/task_{task_id:03d}"
    transfer = json.loads((directory / "local_transfer_audit.json").read_text())
    assert transfer["run_sha256"] == sha256_file(directory / "run.json")
    record = json.loads((directory / "run.json").read_text())
    # Verify the saved outputs against the run record before interpreting their values.
    for name, digest in record["output_sha256"].items():
        assert sha256_file(directory / name) == digest
    table, task, cohort, receipt = load_outer_table(
        root, task_id, "revision/generalization_evaluation_authorization_20261020.json",
        record["source_manifest_sha256"])
    metrics = json.loads((directory / "metrics.json").read_text())
    families = json.loads((root / "revision/protocol_generalization_evaluation.json").read_text())["families"]
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        assert data["molecule_ids"].tolist() == cohort["ids"]
        for family in families:
            y, mask = target_arrays(table, family)
            if family in ("logf", "peak_logf", "peak_logwidth"):
                # Native/local libm can differ by a few float64 ulps in logs.
                np.testing.assert_allclose(data[family + "_target"], y,
                                           rtol=2e-15, atol=2e-15, equal_nan=True)
            else:
                np.testing.assert_array_equal(data[family + "_target"], y)
            np.testing.assert_array_equal(data[family + "_mask"], mask)
            if family not in metrics["continuous"]:
                continue
            support = data[family + "_support"]
            active = mask & support[None, ...]
            pred = data[family + "_prediction"].mean(axis=0)
            score = metrics["continuous"][family]
            np.testing.assert_array_equal(score["reference_counts"], mask.sum(0))
            np.testing.assert_array_equal(score["scored_counts"], active.sum(0))
            for index, solvent in enumerate(C.SOLVENTS):
                selected = active[:, index]
                check_score(y[:, index][selected], pred[:, index][selected],
                            score["solvents"][solvent]["pooled"])
                for output, summary in enumerate(score["solvents"][solvent]["by_output"]):
                    selected = active[:, index, output]
                    check_score(y[selected, index, output], pred[selected, index, output], summary)
    result = dict(status="passed_original_target_mask_and_regression_replay", task_id=task_id,
                  run_sha256=sha256_file(directory / "run.json"), source_receipt=receipt,
                  limitations="Original-label replay reuses target_arrays; regression formulas are independently computed. Checkpoint, classification, baseline, bootstrap and calibration audits remain pending.")
    with (directory / "local_target_regression_audit.json").open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(task_id, result["status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", type=int, required=True)
    for task_id in parser.parse_args().tasks:
        audit(Path(__file__).resolve().parents[1], task_id)
