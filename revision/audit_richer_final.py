"""Audit final richer estimators natively and retrieved validation arrays locally."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from revision.audit_descriptor_final import replay, verify_prediction
from revision.audit_descriptors import audit_fits
from revision.descriptor_baselines import GROUND_SCALARS, target_arrays
from revision.freeze_richer_selection import SELECTION
from revision.predict_geometry import load_development
from revision.richer_descriptors import PROTOCOL, load_features, subset_scores
from revision.richer_final import check_gate, choices_for_task
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def check_task(task, identity, choices, protocol, index, selection_hash, source_hash, protocol_hash, native):
    tier, mode, seed = identity
    expected = {"status": "fitted_pending_audit" if native else "complete_audited",
                "scope": "training_validation_only", "test_data_used": False, "test_inference_authorized": False,
                "smoke": False, "task": index, "tier": tier, "solvent_mode": mode, "seed": seed,
                "completed": protocol["families"], "settings_by_family": {r["family"]: r["setting"] for r in choices},
                "selection_sha256": selection_hash, "source_manifest_sha256": source_hash,
                "protocol_sha256": protocol_hash}
    if any(task.get(k) != v for k, v in expected.items()):
        raise ValueError("Incomplete, wrong-seed or altered final task")


def check_native_receipt(audit, identity, choices, selection_hash, source_hash, protocol_hash):
    expected = {"status": "passed_native_replay", "scope": "training_validation_only", "test_data_used": False,
                "test_inference_authorized": False, "n_task_families": len(choices),
                "selection_sha256": selection_hash, "source_manifest_sha256": source_hash,
                "protocol_sha256": protocol_hash, "native_validation_replay": "exact_array_equality"}
    if any(audit.get(k) != v for k, v in expected.items()):
        raise ValueError("Invalid native final receipt")
    tier, mode, seed = identity
    if [(r["tier"], r["solvent_mode"], r["seed"], r["family"], r["setting"]) for r in audit["rows"]] != [
            (tier, mode, seed, c["family"], c["setting"]) for c in choices]:
        raise ValueError("Missing, duplicated or altered native family row")
    if any(r["native_replay_max_difference"] != 0 for r in audit["rows"]):
        raise ValueError("Native replay was not exact")


def audit_task(root, protocol, selection, parent_path, source_hash, index, native):
    identity, choices = choices_for_task(protocol, selection, index)
    tier, mode, seed = identity
    folder = root / "revision/results/richer_descriptor_final" / f"{tier}_{mode}_seed{seed}"
    task_path = folder / "task.json"
    task = json.loads(task_path.read_text())
    selection_hash, protocol_hash = sha256_file(root / SELECTION), sha256_file(root / PROTOCOL)
    check_task(task, identity, choices, protocol, index, selection_hash, source_hash, protocol_hash, native)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if task["script_sha256"] != sha256_file(C.REPO_ROOT / "revision/richer_final.py"):
        raise ValueError("Final task script changed")
    native_receipt = None
    if not native:
        native_path = folder / "audit.json"
        if sha256_file(native_path) != task["audit_sha256"]:
            raise ValueError("Native audit binding changed")
        native_receipt = json.loads(native_path.read_text())
        check_native_receipt(native_receipt, identity, choices, selection_hash, source_hash, protocol_hash)
        if native_receipt["script_sha256"] != sha256_file(Path(__file__)):
            raise ValueError("Native audit used another source")
    data, split = load_development(root)
    parent = pd.read_csv(parent_path, usecols=["id", "metal_center", *GROUND_SCALARS]).set_index("id", verify_integrity=True).loc[data.index]
    features, provenance, groups = load_features(root, parent_path, parent, data.index, tier, protocol)
    feature_hash = object_sha256({"ids": list(features.index), "values_hash": hashlib.sha256(features.to_numpy().tobytes()).hexdigest()})
    names = features.columns.tolist() + (["solvent_flag"] if mode == "shared_flag" else [])
    xval = features.loc[split["val"]].to_numpy()
    rows = []
    for i, choice in enumerate(choices):
        family = choice["family"]
        path = folder / family
        report = json.loads((path / "report.json").read_text())
        prediction_path = path / "validation_predictions.npz"
        expected = {"status": "complete", "scope": "development_only", "test_data_used": False, "smoke": False,
                    "tier": tier, "solvent_mode": mode, "family": family, "seed": seed,
                    "setting": choice["setting"], "parameters": choice["parameters"],
                    "source_parent_sha256": selection["source_parent_sha256"], "protocol_sha256": protocol_hash,
                    "train_ids_sha256": object_sha256(split["train"]), "validation_ids_sha256": object_sha256(split["val"]),
                    "feature_array_sha256": feature_hash, "feature_names": names, "n_features": len(names),
                    "feature_provenance": provenance, "script_sha256": sha256_file(C.REPO_ROOT / "revision/descriptor_baselines.py"),
                    "development_fingerprint_sha256": sha256_file(root / "outputs/phase1/data_fingerprint.json"),
                    "prediction_sha256": sha256_file(prediction_path)}
        if native:
            expected["xgboost_version"] = xgb.__version__
        elif report["xgboost_version"] != native_receipt["xgboost_version"]:
            raise ValueError("Native replay version differs from fit version")
        if any(report.get(k) != v for k, v in expected.items()):
            raise ValueError("Final report differs from frozen settings, IDs, features or labels")
        hashes = {f"{f['output']}.ubj": f["model_sha256"] for f in report["fits"]}
        yt, mt = target_arrays(data.loc[split["train"]], family)
        y, mask = target_arrays(data.loc[split["val"]], family)
        with np.load(prediction_path, allow_pickle=False) as saved:
            score = verify_prediction(saved, split["val"], y, mask, family)
            # Compare the recomputed numbers with their reference values, allowing the stated
            # numerical tolerance.
            np.testing.assert_allclose(score, report["selection_score"], rtol=1e-12, atol=1e-12)
            row = {"tier": tier, "solvent_mode": mode, "seed": seed, "family": family,
                   "setting": choice["setting"], "parameters": choice["parameters"], "score": score,
                   "folder": str(path.relative_to(root)), "report_sha256": sha256_file(path / "report.json"),
                   "prediction_sha256": expected["prediction_sha256"], "model_sha256": hashes,
                   "valid_labels_by_solvent_output": mask.sum(0).tolist(),
                   "feature_coverage_subsets": subset_scores(y, mask, saved["prediction"], family, groups.loc[split["val"]])}
            if native:
                ntrees, verified_hashes = audit_fits(path, report, yt, mt, y, mask, mode, family, choice["parameters"])
                if verified_hashes != hashes:
                    raise ValueError("Native estimator hash map differs from report")
                row.update(total_fitted_trees=ntrees, native_replay_max_difference=replay(path, report, xval, saved["prediction"]))
            else:
                original = native_receipt["rows"][i]
                for key in row.keys() - {"score", "feature_coverage_subsets"}:
                    if row[key] != original[key]:
                        raise ValueError("Retrieved final evidence differs from native audit: " + key)
                np.testing.assert_allclose(score, original["score"], rtol=1e-12, atol=1e-12)
                for name, cohort in row["feature_coverage_subsets"].items():
                    old = original["feature_coverage_subsets"][name]
                    if {k: v for k, v in cohort.items() if k != "score"} != {k: v for k, v in old.items() if k != "score"}:
                        raise ValueError("Feature-availability cohort changed")
                    if cohort["score"] is None:
                        if old["score"] is not None:
                            raise ValueError("Empty cohort has a score")
                    else:
                        np.testing.assert_allclose(cohort["score"], old["score"], rtol=1e-12, atol=1e-12)
            if family == "energy":
                pred = saved["prediction"]
                row.update(energy_min=float(pred.min()), energy_max=float(pred.max()),
                           energy_outside_0_to_15_count=int(((pred <= 0) | (pred > 15)).sum()))
            rows.append(row)
    result = {"status": "passed_native_replay" if native else "passed_independent_local_audit",
              "scope": "training_validation_only", "test_data_used": False, "test_inference_authorized": False,
              "n_task_families": len(rows), "selection_sha256": selection_hash, "protocol_sha256": protocol_hash,
              "source_manifest_sha256": source_hash, "rows": rows, "script_sha256": sha256_file(Path(__file__))}
    if native:
        result.update(native_validation_replay="exact_array_equality", xgboost_version=xgb.__version__)
    else:
        result.update(native_audit_sha256=sha256_file(folder / "audit.json"), task_sha256=sha256_file(task_path),
                      verification_scope="Local arrays, masks, targets, IDs, features, scores and subgroup checks; native receipt verifies estimators and exact Booster replay. No local Booster replay.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--task", required=True, type=int)
    args = parser.parse_args()
    root = args.project_root.resolve()
    protocol, selection, parent, source_hash = check_gate(root)
    identity, _ = choices_for_task(protocol, selection, args.task)
    tier, mode, seed = identity
    out = root / "revision/results/richer_descriptor_final_local_audit" / f"{tier}_{mode}_seed{seed}.json"
    if out.exists():
        raise RuntimeError("Refusing to overwrite a local final audit")
    result = audit_task(root, protocol, selection, parent, source_hash, args.task, native=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "families": result["n_task_families"]}))
