"""Recompute saved validation scores and verify every fitted output's scope."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from revision.descriptor_baselines import GROUND_SCALARS, feature_frame, selection_score, target_arrays
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def independent_score(y, mask, prediction, family):
    if family not in ("band", "ct"):
        return float(np.abs(prediction[mask] - y[mask]).mean())
    labels = prediction.argmax(-1) if family == "ct" else (prediction[..., 1] >= 0.5)
    scores = []
    for column in range(y.shape[-1]):
        actual = y[:, :, column][mask[:, :, column]]
        predicted = labels[:, :, column][mask[:, :, column]]
        class_scores = []
        for label in (range(4) if family == "ct" else [1]):
            tp = np.sum((actual == label) & (predicted == label))
            fp = np.sum((actual != label) & (predicted == label))
            fn = np.sum((actual == label) & (predicted != label))
            denominator = 2 * tp + fp + fn
            class_scores.append(float(2 * tp / denominator) if denominator else 0.)
        scores.append(np.mean(class_scores))
    return -float(np.mean(scores))


def audit_fits(folder, report, ytrain, mtrain, yval, mval, mode, family, setting):
    expected = {}
    for column in range(ytrain.shape[-1]):
        for env in ([None] if mode == "shared_flag" else range(2)):
            key = f"output_{column + 1}_{'shared' if env is None else C.SOLVENTS[env]}"
            yt = ytrain[:, :, column] if env is None else ytrain[:, env, column]
            mt = mtrain[:, :, column] if env is None else mtrain[:, env, column]
            yv = yval[:, :, column] if env is None else yval[:, env, column]
            mv = mval[:, :, column] if env is None else mval[:, env, column]
            expected[key] = (yt[mt], yv[mv])
    if len(report["fits"]) != len(expected) or {f["output"] for f in report["fits"]} != set(expected):
        raise ValueError("Missing, duplicate or unexpected fitted output")
    hashes, total_trees = {}, 0
    for fit in report["fits"]:
        model_path = folder / f"{fit['output']}.ubj"
        hashes[model_path.name] = sha256_file(model_path)
        if hashes[model_path.name] != fit["model_sha256"]:
            raise ValueError("Saved fitted model hash mismatch")
        yt, yv = expected[fit["output"]]
        if fit["n_train"] != len(yt) or fit["n_validation"] != len(yv):
            raise ValueError("Fitted label count mismatch")
        if family in ("ct", "band"):
            nclasses = 4 if family == "ct" else 2
            for field, labels in [("train_class_counts", yt), ("validation_class_counts", yv)]:
                if fit[field] != np.bincount(labels.astype(int), minlength=nclasses).tolist():
                    raise ValueError("Classifier class-count mismatch")
        booster = xgb.Booster()
        booster.load_model(model_path)
        rounds = booster.num_boosted_rounds()
        if booster.num_features() != report["n_features"] or not 0 <= fit["best_iteration"] < rounds <= setting["n_estimators"]:
            raise ValueError("Invalid fitted model dimensions or iteration selection")
        if setting["early_stopping_rounds"]:
            if int(booster.attr("best_iteration")) != fit["best_iteration"]:
                raise ValueError("Saved early-stopping iteration mismatch")
        elif rounds != setting["n_estimators"]:
            raise ValueError("Fixed-budget model has wrong number of boosting rounds")
        total_trees += rounds * (4 if family == "ct" else 1)
    return total_trees, hashes


def main(args):
    out = revision_output(args.out)
    args.results = revision_output(args.results)
    if out.exists():
        raise RuntimeError("Descriptor audit already exists")
    data, split = load_development(C.REPO_ROOT)
    parent = pd.read_csv(args.parent, usecols=["id", "metal_center", *GROUND_SCALARS]).set_index("id", verify_integrity=True).loc[data.index]
    protocol_path = C.REPO_ROOT / "revision/protocol_descriptors.json"
    protocol = json.loads(protocol_path.read_text())
    parent_sha = sha256_file(args.parent)
    rows = []
    settings = [s for s in protocol["settings"] if (s["name"] == "original_fixed") == (args.stage == "initial")]
    for tier in protocol["initial_tiers"]:
        features = feature_frame(parent, tier)
        molecular_features = features.columns.tolist()
        feature_hash = object_sha256({"ids": list(features.index), "values_hash": hashlib.sha256(features.to_numpy().tobytes()).hexdigest()})
        for mode, specification in product(protocol["solvent_modes"], settings):
            setting_name = specification["name"]
            setting = {k: v for k, v in specification.items() if k != "name"}
            task_dir = args.results / (f"{tier}_{mode}" + (f"_{setting_name}" if args.stage == "search" else ""))
            task = json.loads((task_dir / "task.json").read_text())
            if task["status"] != "complete" or task["smoke"] or task["completed"] != protocol["families"]:
                raise ValueError("Incomplete/nonproduction descriptor task")
            if task.get("setting", "original_fixed") != setting_name or task["tier"] != tier or task["solvent_mode"] != mode or task.get("stage", "initial") != args.stage:
                raise ValueError("Descriptor task map mismatch")
            # Compare the file contents with the recorded fingerprint before relying on this input.
            if task["protocol_sha256"] != sha256_file(protocol_path) or task["scope"] != "training_and_validation_only":
                raise ValueError("Descriptor task protocol/scope mismatch")
            for family in protocol["families"]:
                folder = task_dir / family
                report = json.loads((folder / "report.json").read_text())
                if report["source_parent_sha256"] != parent_sha or report["protocol_sha256"] != sha256_file(protocol_path):
                    raise ValueError("Descriptor source/protocol mismatch")
                if report["status"] != "complete" or report["scope"] != "development_only" or report["test_data_used"] or report["smoke"]:
                    raise ValueError("Invalid fit scope")
                # Check the requested molecule IDs against the recorded IDs before using positions to
                # match the rows.
                if report["train_ids_sha256"] != object_sha256(split["train"]) or report["validation_ids_sha256"] != object_sha256(split["val"]):
                    raise ValueError("Molecular partition mismatch")
                if (report["tier"], report["solvent_mode"], report["family"], report["seed"], report["setting"]) != (tier, mode, family, protocol["tuning_seed"], setting_name):
                    raise ValueError("Fit setting/seed/target-family mismatch")
                if report["parameters"] != setting or report["feature_array_sha256"] != feature_hash:
                    raise ValueError("Model settings or feature array mismatch")
                if report["development_fingerprint_sha256"] != sha256_file(C.REPO_ROOT / "outputs/phase1/data_fingerprint.json"):
                    raise ValueError("Development data fingerprint mismatch")
                expected_features = molecular_features + (["solvent_flag"] if mode == "shared_flag" else [])
                recorded_features = report["feature_names"]
                # Initial reports list molecular columns and describe the extra flag
                # via solvent_mode/n_features; later reports list the flag explicitly.
                if mode == "shared_flag" and recorded_features == molecular_features:
                    recorded_features = recorded_features + ["solvent_flag"]
                if recorded_features != expected_features or report["n_features"] != len(expected_features):
                    raise ValueError("Input feature map mismatch")
                if sha256_file(folder / "validation_predictions.npz") != report["prediction_sha256"]:
                    raise ValueError("Saved prediction hash mismatch")
                # Read the saved predictions for this calculation. The model need not be trained
                # again to check its scores.
                with np.load(folder / "validation_predictions.npz", allow_pickle=False) as arrays:
                    y, mask = target_arrays(data.loc[split["val"]], family)
                    if arrays["molecule_ids"].tolist() != split["val"]:
                        raise ValueError("Validation row order mismatch")
                    if family in ("peak_logf", "peak_logwidth"):
                        # Compare the recomputed numbers with their reference values, allowing the
                        # stated numerical tolerance.
                        np.testing.assert_allclose(arrays["target"], y, rtol=1e-14, atol=1e-14, equal_nan=True)
                    else:
                        np.testing.assert_equal(arrays["target"], y)
                    np.testing.assert_equal(arrays["mask"], mask)
                    pred = arrays["prediction"]
                    expected_shape = (*y.shape, 4 if family == "ct" else 2) if family in ("band", "ct") else y.shape
                    if pred.shape != expected_shape:
                        raise ValueError("Prediction dimensions mismatch")
                    if not np.isfinite(pred).all():
                        raise ValueError("Nonfinite validation output")
                    if family in ("band", "ct"):
                        if np.any((pred < 0) | (pred > 1)):
                            raise ValueError("Invalid classifier probability")
                        np.testing.assert_allclose(pred.sum(-1), 1, rtol=1e-6, atol=1e-6)
                    if family in ("logf", "peak_logf", "peak_logwidth", "nto") and np.any(pred < 0):
                        raise ValueError("Postprocessing bound violated")
                    if family == "nto" and np.any(pred > 1):
                        raise ValueError("NTO postprocessing bound violated")
                    score, _, metric = selection_score(y, mask, pred, family)
                    np.testing.assert_allclose(score, report["selection_score"], rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(independent_score(y, mask, pred, family), score, rtol=1e-12, atol=1e-12)
                    yt, mt = target_arrays(data.loc[split["train"]], family)
                    ntrees, model_hashes = audit_fits(folder, report, yt, mt, y, mask, mode, family, setting)
                    row = {"tier": tier, "solvent_mode": mode, "family": family, "score": score, "metric": metric,
                           "setting": setting_name, "seed": report["seed"], "parameters": setting,
                           "total_fitted_trees": ntrees, "model_sha256": model_hashes,
                           "folder": str(folder.relative_to(C.REPO_ROOT)),
                           "prediction_sha256": report["prediction_sha256"],
                           "feature_names": expected_features, "n_fits": len(report["fits"]),
                           "report_sha256": sha256_file(folder / "report.json")}
                    if family == "energy":
                        row["energy_mae_by_solvent"] = {s: float(np.mean(np.abs(pred[:, i] - y[:, i]))) for i, s in enumerate(C.SOLVENTS)}
                rows.append(row)
                print(f"Audited {tier}/{mode}/{setting_name}/{family}", flush=True)
    result = {"status": "passed", "scope": "training_validation_only", "n_task_families": len(rows), "rows": rows,
              "stage": args.stage, "protocol_sha256": sha256_file(protocol_path), "script_sha256": sha256_file(Path(__file__)),
              "source_parent_sha256": parent_sha, "model_hashes_verified": True,
              "comparison_note": "New fixed-budget scalar controls use native missing-input handling. Original submitted fitted XGBoost is preserved separately; these runs are not a bitwise reproduction.",
              "reporting_note": "Shared-solvent models have one additional binary flag; the molecular tiers have 9,39,54 columns before that flag."}
    out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=C.REPO_ROOT / "revision/results/descriptor_initial")
    parser.add_argument("--stage", choices=["initial", "search"], default="initial")
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
