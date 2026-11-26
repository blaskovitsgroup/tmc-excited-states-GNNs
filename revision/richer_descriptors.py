"""Audited richer-input XGBoost controls; development data only."""

import argparse
import hashlib
import json
import os
import time
import traceback
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from revision.audit_descriptor_final import replay, verify_prediction
from revision.audit_descriptors import audit_fits, independent_score
from revision.descriptor_baselines import GROUND_SCALARS, main as fit, target_arrays
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file

EXTRA_SCALARS = tuple(n for n in GROUND_SCALARS if n not in
                      ("charge", "molecular_mass", "n_atoms", "n_electrons"))
PROTOCOL = "revision/protocol_richer_descriptors.json"


# Check that the two protocol definitions agree with the development-only experiment and combine
# their settings.
def load_protocol(root):
    rich = json.loads((root / PROTOCOL).read_text())
    if rich["test_inference_authorized"] or rich["scope"] != "original_training_and_validation_only":
        raise ValueError("Invalid richer descriptor scope")
    base_path = root / rich["base_protocol"]
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(base_path) != rich["base_protocol_sha256"]:
        raise ValueError("Base descriptor protocol changed")
    base = json.loads(base_path.read_text())
    return {**base, **rich}


# Expand a descriptor tier into ordered columns. Append ground-state scalars when requested and
# verify the final feature count.
def assemble_features(structural, blocks, parent, tier):
    # Expand the descriptor blocks in this tier into individual XGBoost columns.
    names = [n for block in tier["blocks"] for n in blocks[block]]
    if len(names) != len(set(names)) or not structural.index.equals(parent.index):
        raise ValueError("Duplicate feature or mismatched source row order")
    features = structural[names].astype(np.float32).copy()
    if tier["add_ground_scalars"]:
        for name in EXTRA_SCALARS:
            features[f"gs_{name}"] = pd.to_numeric(parent[name], errors="raise").astype(np.float32)
    if features.shape[1] != tier["n_molecular_features"] or np.isinf(features.to_numpy()).any():
        raise ValueError("Invalid richer feature dimensions/values")
    return features


# Mark which molecules have the blocks required by this tier so performance can also be examined by
# feature availability.
def availability(preparation, parent, tier, all_blocks):
    # Track which descriptor blocks are available for each molecule.
    all_available = pd.DataFrame({block: preparation[f"{block}_status"].eq("available") for block in all_blocks})
    if not all_available.index.equals(parent.index):
        raise ValueError("Mismatched availability rows")
    gs_finite = pd.Series(np.isfinite(parent[list(EXTRA_SCALARS)].to_numpy(float)).all(1), index=parent.index)
    tier_available = all_available[tier["blocks"]].all(1)
    if tier["add_ground_scalars"]:
        tier_available &= gs_finite
    return pd.DataFrame({"tier_available": tier_available, "tier_unavailable": ~tier_available,
                         "common_complete": all_available.all(1) & gs_finite})


# Verify the preparation records and feature files before aligning their rows with the development
# molecules.
def load_features(root, parent_path, parent, ids, tier_name, protocol):
    for relative, expected in protocol["input_files"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"Richer input hash changed: {relative}")
    if sha256_file(parent_path) != protocol["source_parent_sha256"]:
        raise ValueError("Richer parent source changed")
    for name in ("native", "local"):
        audit = json.loads((root / f"revision/results/structural_features_{name}_audit.json").read_text())
        if audit["status"] != "passed" or audit["test_data_used"] or audit["n_rows_checked"] != len(ids):
            raise ValueError("Full richer feature audit required")
    # Read the saved feature table and the record of which inputs could be prepared.
    base = root / "revision/data/structural_features"
    summary = json.loads((base / "summary.json").read_text())
    structural = pd.read_parquet(base / "features.parquet")
    preparation = pd.read_csv(base / "preparation.csv").set_index("id", verify_integrity=True)
    # Check that the table has one unambiguous row per key before looking up or combining records.
    if (not structural.index.is_unique or set(structural.index) != set(ids)
            or set(preparation.index) != set(ids) or set(parent.index) != set(ids)):
        raise ValueError("Features contain missing, duplicate or nondevelopment IDs")
    # Construct the requested tier and retain evidence of its column definitions, row identity and
    # feature availability.
    structural, preparation, parent = structural.loc[ids], preparation.loc[ids], parent.loc[ids]
    if structural.columns.tolist() != [n for names in summary["blocks"].values() for n in names]:
        raise ValueError("Full feature schema changed")
    tier = next(t for t in protocol["tiers"] if t["name"] == tier_name)
    features = assemble_features(structural, summary["blocks"], parent, tier)
    groups = availability(preparation, parent, tier, summary["blocks"])
    provenance = {"files_sha256": protocol["input_files"], "parent_sha256": sha256_file(parent_path),
                  "blocks": tier["blocks"], "extra_ground_scalars": list(EXTRA_SCALARS) if tier["add_ground_scalars"] else [],
                  "missing_by_column": features.isna().sum().astype(int).to_dict(),
                  "availability_counts": groups.sum().astype(int).to_dict(),
                  "availability_ids_sha256": {g: object_sha256(groups.index[groups[g]].tolist()) for g in groups},
                  "script_sha256": sha256_file(Path(__file__))}
    return features, provenance, groups


# Enumerate tier, solvent mode and setting combinations. The scoring helper then measures validation
# performance on specified subsets.
def task_map(protocol, smoke=False):
    tiers = [protocol["tiers"][-1]["name"]] if smoke else [t["name"] for t in protocol["tiers"]]
    settings = ["original_fixed"] if smoke else [s["name"] for s in protocol["settings"]]
    # One fitting task covers one feature tier, solvent treatment and tree setting.
    return list(product(tiers, protocol["solvent_modes"], settings))


def subset_scores(y, mask, prediction, family, groups):
    scores = {}
    for name in groups:
        chosen = groups[name].to_numpy(bool)
        mm = mask[chosen]
        scores[name] = {"molecules": int(chosen.sum()), "labels_by_solvent_output": mm.sum(0).tolist(),
                        "score": independent_score(y[chosen], mm, prediction[chosen], family) if mm.any() else None}
    return scores


# Compare the running code with the released execution snapshot before using it to produce study
# results.
def check_execution(root):
    manifest_path = C.REPO_ROOT / "source_manifest.json"
    if not manifest_path.exists():
        raise ValueError("Use an immutable execution snapshot")
    for row in json.loads(manifest_path.read_text())["files"]:
        if sha256_file(C.REPO_ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Immutable richer descriptor source changed")
    for relative in (PROTOCOL, "revision/protocol_descriptors.json"):
        if sha256_file(root / relative) != sha256_file(C.REPO_ROOT / relative):
            raise ValueError("Project and execution protocols differ")
    return sha256_file(manifest_path)


# Check the identity and completeness of a saved search task. A short smoke run has a deliberately
# smaller budget than a full candidate fit.
def audit_task(root, folder, parent_path, protocol, expected_task, smoke):
    task = json.loads((folder / "task.json").read_text())
    tier, mode, setting_name = expected_task
    expected = {"status": "fitted_pending_audit", "tier": tier, "solvent_mode": mode, "setting": setting_name,
                "scope": "training_validation_only", "test_data_used": False, "smoke": smoke,
                "seed": protocol["tuning_seed"], "completed": protocol["families"],
                "protocol_sha256": sha256_file(root / PROTOCOL), "source_manifest_sha256": check_execution(root)}
    if any(task.get(k) != v for k, v in expected.items()):
        raise ValueError("Richer task identity/scope/completion mismatch")
    data, splits = load_development(root)
    parent = pd.read_csv(parent_path, usecols=["id", "metal_center", *GROUND_SCALARS]).set_index("id", verify_integrity=True).loc[data.index]
    features, provenance, groups = load_features(root, parent_path, parent, data.index, tier, protocol)
    feature_hash = object_sha256({"ids": list(features.index), "values_hash": hashlib.sha256(features.to_numpy().tobytes()).hexdigest()})
    setting = {k: v for k, v in next(s for s in protocol["settings"] if s["name"] == setting_name).items() if k != "name"}
    if smoke:
        setting.update(n_estimators=3, early_stopping_rounds=None)
    names = features.columns.tolist() + (["solvent_flag"] if mode == "shared_flag" else [])
    # Rebuild validation inputs in split order before checking saved model predictions.
    xval = features.loc[splits["val"]].to_numpy()
    rows = []
    for family in protocol["families"]:
        path = folder / family
        report = json.loads((path / "report.json").read_text())
        # Reconstruct the target and feature context for each saved family. Stored predictions must
        # line up with the expected validation rows.
        expected = {"status": "complete", "scope": "development_only", "test_data_used": False, "smoke": smoke,
                    "tier": tier, "solvent_mode": mode, "family": family, "seed": protocol["tuning_seed"],
                    "setting": setting_name, "parameters": setting, "source_parent_sha256": sha256_file(parent_path),
                    "protocol_sha256": sha256_file(root / PROTOCOL), "train_ids_sha256": object_sha256(splits["train"]),
                    "validation_ids_sha256": object_sha256(splits["val"]), "feature_array_sha256": feature_hash,
                    "feature_names": names, "n_features": len(names), "feature_provenance": provenance,
                    "script_sha256": sha256_file(C.REPO_ROOT / "revision/descriptor_baselines.py"),
                    "development_fingerprint_sha256": sha256_file(root / "outputs/phase1/data_fingerprint.json"),
                    "prediction_sha256": sha256_file(path / "validation_predictions.npz"), "xgboost_version": xgb.__version__}
        if any(report.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Invalid richer fit report: {family}")
        yt, mt = target_arrays(data.loc[splits["train"]], family)
        y, mask = target_arrays(data.loc[splits["val"]], family)
        with np.load(path / "validation_predictions.npz", allow_pickle=False) as saved:
            # Compare predictions and scores with the saved audit evidence and collect one checked
            # record per candidate family.
            score = verify_prediction(saved, splits["val"], y, mask, family)
            np.testing.assert_allclose(score, report["selection_score"], rtol=1e-12, atol=1e-12)
            ntrees, hashes = audit_fits(path, report, yt, mt, y, mask, mode, family, setting)
            delta = replay(path, report, xval, saved["prediction"])
            row = {"tier": tier, "solvent_mode": mode, "setting": setting_name, "family": family,
                   "seed": protocol["tuning_seed"], "score": score, "metric": report["selection_metric"],
                   "parameters": setting, "total_fitted_trees": ntrees, "n_fits": len(report["fits"]),
                   "folder": str(path.relative_to(root)), "report_sha256": sha256_file(path / "report.json"),
                   "prediction_sha256": report["prediction_sha256"], "model_sha256": hashes,
                   "native_replay_max_difference": delta, "valid_labels_by_solvent_output": mask.sum(0).tolist(),
                   "feature_coverage_subsets": subset_scores(y, mask, saved["prediction"], family, groups.loc[splits["val"]])}
            if family == "energy":
                p = saved["prediction"]
                row.update(energy_min=float(p.min()), energy_max=float(p.max()),
                           energy_outside_0_to_15_count=int(np.sum((p <= 0) | (p > 15))),
                           energy_mae_by_solvent={s: float(np.abs(p[:, i] - y[:, i]).mean()) for i, s in enumerate(C.SOLVENTS)})
            rows.append(row)
        print(f"Audited {tier}/{mode}/{setting_name}/{family}", flush=True)
    return {"status": "passed", "smoke": smoke, "scope": "training_validation_only", "test_data_used": False,
            "n_task_families": len(rows), "protocol_sha256": sha256_file(root / PROTOCOL),
            "source_manifest_sha256": check_execution(root), "native_validation_replay": "exact_array_equality",
            "xgboost_version": xgb.__version__, "rows": rows}


# Read the selected task and verify the prerequisites for the requested search stage before creating
# its output directory.
def main(args):
    root = args.project_root.resolve()
    if root.name != "V3_After_Rev":
        raise ValueError("Richer descriptor work must remain within V3_After_Rev")
    source_hash = check_execution(root)
    protocol = load_protocol(root)
    tasks = task_map(protocol, args.smoke)
    if not 0 <= args.task < len(tasks):
        raise ValueError("Unspecified richer descriptor task")
    tier, mode, setting = tasks[args.task]
    if not args.smoke:
        for _, smoke_mode, _ in task_map(protocol, True):
            smoke_path = root / "revision/results/richer_descriptor_smoke" / f"structure_nbo_gs_{smoke_mode}_original_fixed"
            record = json.loads((smoke_path / "task.json").read_text())
            audit = json.loads((smoke_path / "audit.json").read_text())
            if (record["status"] != "complete_audited" or not record["smoke"] or not audit["smoke"]
                    or audit["status"] != "passed" or audit["n_task_families"] != len(protocol["families"])
                    or audit["source_manifest_sha256"] != source_hash or record["source_manifest_sha256"] != source_hash
                    or audit["protocol_sha256"] != sha256_file(root / PROTOCOL)
                    or record["audit_sha256"] != sha256_file(smoke_path / "audit.json")):
                raise ValueError("Both native full-family smokes must pass before production")
    stage = "smoke" if args.smoke else "search"
    out = revision_output(root / f"revision/results/richer_descriptor_{stage}" / f"{tier}_{mode}_{setting}", root=root)
    if out.exists():
        raise RuntimeError("Refusing to overwrite richer descriptor evidence")
    # Fit the target families with the chosen tier and setting. Save progress and record a failure if
    # a family cannot finish.
    out.mkdir(parents=True)
    record = {"status": "running", "scope": "training_validation_only", "test_data_used": False, "smoke": args.smoke,
              "tier": tier, "solvent_mode": mode, "setting": setting, "seed": protocol["tuning_seed"], "task": args.task,
              "protocol_sha256": sha256_file(root / PROTOCOL), "source_manifest_sha256": source_hash,
              "completed": [], "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    task_path = out / "task.json"
    task_path.write_text(json.dumps(record, indent=2) + "\n")
    start = time.monotonic()
    try:
        # Fit this candidate for each target family using the designated tuning seed.
        for family in protocol["families"]:
            fit(argparse.Namespace(project_root=root, parent=args.parent, tier=tier, mode=mode, family=family,
                                   setting=setting, seed=protocol["tuning_seed"], threads=args.threads,
                                   smoke=args.smoke, smoke_full_data=True, out=out / family, richer_features=True))
            record["completed"].append(family)
            task_path.write_text(json.dumps(record, indent=2) + "\n")
        record["status"] = "fitted_pending_audit"
        task_path.write_text(json.dumps(record, indent=2) + "\n")
        audit = audit_task(root, out, args.parent, protocol, (tier, mode, setting), args.smoke)
        (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        record.update(status="complete_audited", audit_sha256=sha256_file(out / "audit.json"))
    except BaseException as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record["elapsed_seconds"] = time.monotonic() - start
        # Parse the cluster or command-line options and dispatch the selected task.
        task_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
