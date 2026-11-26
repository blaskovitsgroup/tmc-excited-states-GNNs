"""Validate original graph/hybrid saved energies without new model inference."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision.audit_original_selection import MODELS, sha
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256


def check_saved(saved, table, ids, report):
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if saved["molecule_ids"].tolist() != ids:
        raise ValueError("Saved validation IDs/order differ")
    metrics = {}
    for solvent in C.SOLVENTS:
        expected = table.loc[ids, [f"E_{i}_{solvent}_eV" for i in range(1, 31)]].to_numpy(np.float32)
        target = saved[f"{solvent}_target"]
        pred = saved[f"{solvent}_prediction"]
        if target.shape != (len(ids), 30) or pred.shape != target.shape:
            raise ValueError("Expected exactly 30 state energies")
        np.testing.assert_equal(target, expected)
        mask = np.isfinite(expected)
        if not np.isfinite(pred).all() or np.any((pred <= 0) | (pred > 15)):
            raise ValueError("Invalid saved energy predictions")
        if not mask.all():
            raise ValueError("Unexpected missing original validation energy labels")
        error = np.abs(pred.astype(np.float64) - expected.astype(np.float64))
        mae = float(error.mean())
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(mae, report["final_validation"][f"{solvent}_mae_eV"], atol=1e-12, rtol=1e-12)
        metrics[solvent] = {"mae_eV": mae, "per_state_mae_eV": error.mean(0).tolist(),
                            "valid_labels_per_state": mask.sum(0).tolist()}
    joint = float(np.mean([metrics[s]["mae_eV"] for s in C.SOLVENTS]))
    np.testing.assert_allclose(joint, report["best_val_joint_molecule_mae_eV"], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(joint, report["final_validation"]["joint_molecule_mae_eV"], atol=1e-12, rtol=1e-12)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    root = parser.parse_args().project_root.resolve()
    out = root / "revision/results/original_energy_validation_audit.json"
    if out.exists():
        raise FileExistsError(out)
    reconciliation_path = root / "revision/results/original_selection_reconciled.json"
    reconciled = json.loads(reconciliation_path.read_text())
    if reconciled["status"] != "passed_selection_replay_with_documented_historical_metadata":
        raise ValueError("Selection reconciliation not passed")
    manifest_path = root / "manifests/final_ensemble_manifest.json"
    prior = json.loads((root / "revision/results/original_selection_audit.json").read_text())
    if sha(manifest_path) != prior["manifest_sha256"]:
        raise ValueError("Original manifest changed")
    table, split = load_development(root)
    if len(split["val"]) != 7431 or len(split["train"]) != 59417:
        raise ValueError("Original development cohort differs")
    manifest = json.loads(manifest_path.read_text())
    records = []
    for model in MODELS:
        members = manifest["models"][model]["members"]
        if [m["seed"] for m in members] != manifest["fixed_seeds"]:
            raise ValueError("Original fixed seed order changed")
        for member in members:
            path = root / member["validation_predictions"]
            report_path = root / member["run_dir"] / "report.json"
            if sha(path) != member["validation_predictions_sha256"] or sha(report_path) != member["report_sha256"]:
                raise ValueError("Saved validation artifacts changed")
            report = json.loads(report_path.read_text())
            with np.load(path, allow_pickle=False) as saved:
                metrics = check_saved(saved, table, split["val"], report)
            records.append({"model": model, "seed": member["seed"], "metrics": metrics,
                            "prediction_sha256": sha(path), "report_sha256": sha(report_path)})
    result = {"status": "passed_saved_energy_validation_audit", "scope": "original_validation_only",
              "members": records, "validation_molecules": 7431, "state_count": 30,
              "ids_sha256": {k: object_sha256(split[k]) for k in ("train", "val")},
              "reconciliation_sha256": sha(reconciliation_path), "manifest_sha256": sha(manifest_path),
              "source_sha256": sha(Path(__file__)), "new_inference": False,
              "test_or_held_domain_data_used": False,
              "all_head_export_complete": False,
              "pending": "Frozen validation-only graph/hybrid export, independent target/mask checks for f and auxiliary heads, and native energy reproduction."}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["status"], len(records))


if __name__ == "__main__":
    main()
