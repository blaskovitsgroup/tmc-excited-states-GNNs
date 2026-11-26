"""Audit frozen five-seed descriptor fits and replay validation inference."""

import argparse
import hashlib
import json
import os
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from revision.audit_descriptors import audit_fits, independent_score
from revision.descriptor_baselines import GROUND_SCALARS, feature_frame, target_arrays
from revision.descriptor_final import task_map
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def verify_prediction(saved, ids, y, mask, family):
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if saved["molecule_ids"].tolist() != ids:
        raise ValueError("Validation row order mismatch")
    np.testing.assert_array_equal(saved["mask"], mask)
    if family in ("peak_logf", "peak_logwidth"):
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(saved["target"], y, rtol=1e-14, atol=1e-14, equal_nan=True)
    else:
        np.testing.assert_equal(saved["target"], y)
    pred = saved["prediction"]
    expected = (*y.shape, 4 if family == "ct" else 2) if family in ("ct", "band") else y.shape
    if pred.shape != expected or not np.isfinite(pred).all():
        raise ValueError("Invalid validation prediction dimensions or values")
    if family in ("ct", "band"):
        if np.any((pred < 0) | (pred > 1)):
            raise ValueError("Invalid classifier probabilities")
        np.testing.assert_allclose(pred.sum(-1), 1, atol=1e-6, rtol=1e-6)
    if family in ("logf", "peak_logf", "peak_logwidth", "nto") and np.any(pred < 0):
        raise ValueError("Invalid lower postprocessing bound")
    if family == "nto" and np.any(pred > 1):
        raise ValueError("Invalid upper NTO bound")
    return independent_score(y, mask, pred, family)


def replay(folder, report, xval, prediction):
    """Use the native Booster interface, not the fitting wrapper's predict call."""
    family, mode = report["family"], report["solvent_mode"]
    classification = family in ("ct", "band")
    fits = {r["output"]: r for r in report["fits"]}
    maximum_difference = 0.
    for column in range(prediction.shape[2]):
        for env in ([None] if mode == "shared_flag" else range(2)):
            key = f"output_{column + 1}_{'shared' if env is None else C.SOLVENTS[env]}"
            fit = fits[key]
            x = (np.column_stack([np.repeat(xval, 2, axis=0), np.tile([0., 1.], len(xval))])
                 if env is None else xval)
            booster = xgb.Booster(params={"nthread": int(os.environ.get("OMP_NUM_THREADS", "2"))})
            booster.load_model(folder / f"{key}.ubj")
            raw = booster.predict(xgb.DMatrix(x), iteration_range=(0, fit["best_iteration"] + 1))
            if family == "band":
                raw = np.column_stack([1 - raw, raw])
            p = raw.copy()
            if family in ("logf", "peak_logf", "peak_logwidth"):
                p = np.maximum(p, 0)
            elif family == "nto":
                p = np.clip(p, 0, 1)
            np.testing.assert_equal(float(raw.min()), fit["unclipped_min"])
            np.testing.assert_equal(float(raw.max()), fit["unclipped_max"])
            if int(np.sum(raw != p)) != fit["n_clipped"]:
                raise ValueError("Saved postprocessing correction count differs from replay")
            if env is None:
                shape = (len(xval), 2, prediction.shape[-1]) if classification else (len(xval), 2)
                p = p.reshape(shape)
                expected = prediction[:, :, column]
            else:
                expected = prediction[:, env, column]
            maximum_difference = max(maximum_difference, float(np.max(np.abs(p - expected))))
            np.testing.assert_array_equal(p, expected)
    return maximum_difference


def validate_final_task(task, protocol, selection_hash, execution_hash, script_hash, tier, mode, seed):
    expected_index = task_map(protocol).index((tier, mode, seed))
    expected = {"status": "complete", "scope": "training_validation_only", "test_data_used": False,
                "tier": tier, "solvent_mode": mode, "seed": seed, "task": expected_index,
                "selection_sha256": selection_hash, "source_manifest_sha256": execution_hash,
                "script_sha256": script_hash, "completed": protocol["families"]}
    if any(task.get(k) != v for k, v in expected.items()):
        raise ValueError("Final descriptor task scope, completion or execution mismatch")


def main(args):
    root = args.project_root.resolve()
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev":
        raise ValueError("Audit root must remain V3_After_Rev")
    protocol_path = root / "revision/protocol_descriptors.json"
    selection_path = root / "revision/protocol_descriptor_selection.json"
    protocol = json.loads(protocol_path.read_text())
    selection = json.loads(selection_path.read_text())
    if (selection["status"] != "frozen_validation_selection" or selection["test_data_used"]
            or selection["test_inference_authorized"] or selection["protocol_sha256"] != sha256_file(protocol_path)
            or selection["final_seeds"] != protocol["final_seeds"]):
        raise ValueError("Frozen selection guard failed")
    for relative in ("revision/protocol_descriptors.json", "revision/protocol_descriptor_selection.json"):
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(root / relative) != sha256_file(C.REPO_ROOT / relative):
            raise ValueError("Audit snapshot protocol differs from project")
    audit_manifest = C.REPO_ROOT / "source_manifest.json"
    if audit_manifest.exists():
        for item in json.loads(audit_manifest.read_text())["files"]:
            if sha256_file(C.REPO_ROOT / item["path"]) != item["sha256"]:
                raise ValueError("Audit execution snapshot changed")
    execution = root / "revision/executions/descriptor_final_20261014"
    execution_manifest = execution / "source_manifest.json"
    for item in json.loads(execution_manifest.read_text())["files"]:
        if sha256_file(execution / item["path"]) != item["sha256"]:
            raise ValueError("Final training execution snapshot changed")
    tasks = list(product(protocol["initial_tiers"], protocol["solvent_modes"]))
    if not 0 <= args.task < len(tasks):
        raise ValueError("Unknown audit task")
    tier, mode = tasks[args.task]
    out = revision_output(root / "revision/results/descriptor_final_audit" / f"{tier}_{mode}.json", root=root)
    if out.exists():
        raise RuntimeError("Refusing to replace a final audit")
    out.parent.mkdir(parents=True, exist_ok=True)
    data, split = load_development(root)
    if (selection["train_ids_sha256"] != object_sha256(split["train"])
            or selection["validation_ids_sha256"] != object_sha256(split["val"])):
        raise ValueError("Selected development partition changed")
    parent_path = root / "revision/data/tmQMg_properties_and_targets.csv"
    if sha256_file(parent_path) != selection["source_parent_sha256"]:
        raise ValueError("Ground-state descriptor source changed")
    parent = pd.read_csv(parent_path, usecols=["id", "metal_center", *GROUND_SCALARS]).set_index("id", verify_integrity=True).loc[data.index]
    np.testing.assert_equal(parent.charge.to_numpy(), data.charge.to_numpy())
    features = feature_frame(parent, tier)
    feature_hash = object_sha256({"ids": list(features.index), "values_hash": hashlib.sha256(features.to_numpy().tobytes()).hexdigest()})
    names = features.columns.tolist() + (["solvent_flag"] if mode == "shared_flag" else [])
    xval = features.loc[split["val"]].to_numpy()
    selected = [r for r in selection["selected"] if r["tier"] == tier and r["solvent_mode"] == mode]
    if [r["family"] for r in selected] != protocol["families"]:
        raise ValueError("Incomplete selected target families")
    rows, task_hashes = [], {}
    started = time.monotonic()
    for seed in protocol["final_seeds"]:
        if seed != protocol["tuning_seed"]:
            task_dir = root / "revision/results/descriptor_final" / f"{tier}_{mode}_seed{seed}"
            task = json.loads((task_dir / "task.json").read_text())
            validate_final_task(task, protocol, sha256_file(selection_path), sha256_file(execution_manifest),
                                sha256_file(execution / "revision/descriptor_final.py"), tier, mode, seed)
            if task["settings_by_family"] != {r["family"]: r["setting"] for r in selected}:
                raise ValueError("Final task deviates from selected settings")
            task_hashes[str((task_dir / "task.json").relative_to(root))] = sha256_file(task_dir / "task.json")
        for choice in selected:
            family = choice["family"]
            folder = revision_output(root / choice["folder"] if seed == protocol["tuning_seed"] else task_dir / family, root=root)
            report_path, prediction_path = folder / "report.json", folder / "validation_predictions.npz"
            report = json.loads(report_path.read_text())
            expected = {"status": "complete", "scope": "development_only", "test_data_used": False, "smoke": False,
                        "tier": tier, "solvent_mode": mode, "family": family, "seed": seed,
                        "setting": choice["setting"], "parameters": choice["parameters"],
                        "source_parent_sha256": selection["source_parent_sha256"], "protocol_sha256": sha256_file(protocol_path),
                        "train_ids_sha256": selection["train_ids_sha256"], "validation_ids_sha256": selection["validation_ids_sha256"],
                        "development_fingerprint_sha256": sha256_file(root / "outputs/phase1/data_fingerprint.json"),
                        "feature_array_sha256": feature_hash, "n_features": len(names),
                        "prediction_sha256": sha256_file(prediction_path)}
            if any(report.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Invalid final report: {folder}")
            recorded_names = report["feature_names"]
            if mode == "shared_flag" and recorded_names == features.columns.tolist():
                recorded_names += ["solvent_flag"]
            if recorded_names != names:
                raise ValueError("Input feature names differ")
            if seed == protocol["tuning_seed"]:
                if sha256_file(report_path) != choice["report_sha256"] or sha256_file(prediction_path) != choice["prediction_sha256"]:
                    raise ValueError("Reused tuning-seed member changed after selection")
            elif report["script_sha256"] != sha256_file(execution / "revision/descriptor_baselines.py"):
                raise ValueError("Final fit script differs from frozen execution")
            if report["xgboost_version"] != xgb.__version__:
                raise ValueError("Native-version replay required")
            y, mask = target_arrays(data.loc[split["val"]], family)
            yt, mt = target_arrays(data.loc[split["train"]], family)
            with np.load(prediction_path, allow_pickle=False) as saved:
                score = verify_prediction(saved, split["val"], y, mask, family)
                np.testing.assert_allclose(score, report["selection_score"], atol=1e-12, rtol=1e-12)
                trees, model_hashes = audit_fits(folder, report, yt, mt, y, mask, mode, family, choice["parameters"])
                if seed == protocol["tuning_seed"] and model_hashes != choice["model_sha256"]:
                    raise ValueError("Reused tuning-seed booster changed after selection")
                delta = replay(folder, report, xval, saved["prediction"])
                row = {"family": family, "seed": seed, "setting": choice["setting"], "score": score,
                       "folder": str(folder.relative_to(root)), "n_fits": len(report["fits"]),
                       "model_sha256": model_hashes, "total_fitted_trees": trees,
                       "report_sha256": sha256_file(report_path), "prediction_sha256": sha256_file(prediction_path),
                       "native_replay_max_difference": delta, "valid_labels_by_solvent_output": mask.sum(0).tolist()}
                if family == "energy":
                    p = saved["prediction"]
                    row.update(energy_min=float(p.min()), energy_max=float(p.max()),
                               energy_outside_0_to_15_count=int(np.sum((p <= 0) | (p > 15))),
                               energy_mae_by_solvent={s: float(np.abs(p[:, i] - y[:, i]).mean()) for i, s in enumerate(C.SOLVENTS)})
            rows.append(row)
            print(f"Replayed {tier}/{mode}/{seed}/{family}", flush=True)
    result = {"status": "passed", "scope": "training_validation_only", "test_data_used": False,
              "tier": tier, "solvent_mode": mode, "seeds": protocol["final_seeds"], "n_task_families": len(rows),
              "model_hashes_verified": True, "native_validation_replay": "exact_array_equality",
              "selection_sha256": sha256_file(selection_path), "protocol_sha256": sha256_file(protocol_path),
              "execution_source_manifest_sha256": sha256_file(execution_manifest),
              "audit_source_manifest_sha256": sha256_file(audit_manifest) if audit_manifest.exists() else None,
              "script_sha256": sha256_file(Path(__file__)), "xgboost_version": xgb.__version__,
              "task_sha256": task_hashes, "elapsed_seconds": time.monotonic() - started,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "rows": rows}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    main(parser.parse_args())
