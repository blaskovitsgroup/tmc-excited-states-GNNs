"""Inner-only descriptor controls with explicit sparse-label behavior."""

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score

from revision.descriptor_baselines import shared_inputs, target_arrays
from revision.evaluation import finite_json
from revision.generalization_inputs import PROTOCOL_HASH, load_inner, load_protocol, write_json
from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, runtime_manifest, sha256_file

LOGLOSS_EPSILON = 1e-15


# Put predicted class probabilities into a fixed column order. A class missing from training still
# needs a defined position in the evaluation arrays.
def expanded_probabilities(raw, classes, nclasses):
    raw = np.asarray(raw)
    classes = np.asarray(classes, dtype=int)
    if len(classes) == 2 and raw.ndim == 1:
        raw = np.column_stack([1 - raw, raw])
    if raw.ndim != 2 or raw.shape[1] != len(classes):
        raise ValueError("Unexpected fitted class probability shape")
    if (not np.isfinite(raw).all() or (raw < 0).any() or (raw > 1).any()
            or not np.allclose(raw.sum(1), 1, atol=2e-6, rtol=0)):
        raise ValueError("Invalid class probabilities")
    result = np.zeros((len(raw), nclasses), dtype=raw.dtype)
    result[:, classes] = raw
    return result


# Compute classification loss with the aligned probabilities. Separate postprocessing converts raw
# outputs to the allowed range for each target.
def fixed_class_logloss(raw, matrix, classes, nclasses):
    probabilities = expanded_probabilities(raw, classes, nclasses)
    labels = matrix.get_label().astype(int)
    selected = probabilities[np.arange(len(labels)), labels].astype(float)
    return "fixed_class_logloss", float(-np.log(np.clip(selected, LOGLOSS_EPSILON, 1)).mean())


def postprocess(raw, family):
    if family in ("logf", "peak_logf", "peak_logwidth"):
        return np.maximum(raw, 0)
    if family == "nto":
        return np.clip(raw, 0, 1)
    return raw.copy()


# Check that the available labels belong to the permitted classes before attempting a fit.
def check_labels(y, mask, nclasses):
    if y.ndim != 1 or mask.shape != y.shape or mask.dtype != bool or not np.isfinite(y[mask]).all():
        raise ValueError("Invalid target/mask")
    if nclasses and not np.isin(y[mask], np.arange(nclasses)).all():
        raise ValueError("Unknown fixed class label")


# Prepare one target's training and validation features and masks. Both sets must use the same input
# columns.
def fit_output(xt, yt, mt, xv, yv, mv, family, setting, seed, threads, path):
    """Fit one shared-solvent output; outer targets are not an argument."""
    nclasses = 4 if family == "ct" else 2 if family == "band" else 0
    check_labels(yt, mt, nclasses)
    check_labels(yv, mv, nclasses)
    if (xt.ndim != 2 or xv.ndim != 2 or xt.shape[1] != xv.shape[1]
            or len(xt) != len(yt) or len(xv) != len(yv)
            or np.isinf(xt).any() or np.isinf(xv).any()):
        raise ValueError("Invalid feature arrays")
    model_path = path.with_suffix(".ubj")
    sentinel = path.with_suffix(".json")
    if model_path.exists() or sentinel.exists():
        raise RuntimeError("Refusing to overwrite fitted output")
    params = dict(setting)
    params.pop("name", None)
    early_stopping = params["early_stopping_rounds"] if mv.any() else None
    params.update(early_stopping_rounds=early_stopping, random_state=seed,
                  n_jobs=threads, tree_method="hist")
    # Count usable examples before fitting. An unavailable target or a single observed class needs an
    # explicit fallback and a record of what happened.
    classes = np.unique(yt[mt]).astype(int) if nclasses else None
    record = {"n_train": int(mt.sum()), "n_validation": int(mv.sum()),
              "train_class_counts": np.bincount(yt[mt].astype(int), minlength=nclasses).tolist() if nclasses else None,
              "validation_class_counts": np.bincount(yv[mv].astype(int), minlength=nclasses).tolist() if nclasses else None,
              "observed_classes": classes.tolist() if nclasses else None,
              "nclasses": nclasses, "effective_early_stopping_rounds": early_stopping,
              "validation_score_available": bool(mt.any() and mv.any()),
              "available": bool(mt.any()), "best_iteration": None, "fitted_rounds": 0,
              "fitted_trees": 0, "selected_rounds": 0, "evaluation_history": {}}
    if not mt.any() or (nclasses and len(classes) == 1):
        kind = "unavailable" if not mt.any() else "constant_class"
        record.update(engine=kind, effective_early_stopping_rounds=None)
        value = {"kind": kind, "nclasses": nclasses,
                 "class": int(classes[0]) if kind == "constant_class" else None}
        write_json(sentinel, value)
        record["model_file"] = sentinel.name
        raw = replay_output(sentinel.parent, record, xv, check_hash=False)
    elif nclasses == 4 and len(classes) < 4:
        # Only fit labels are remapped. Validation retains all fixed-order labels,
        # including unseen classes, which receive zero probability in the metric.
        record["engine"] = "mapped_class_booster"
        mapping = {value: k for k, value in enumerate(classes)}
        labels = np.array([mapping[int(value)] for value in yt[mt]])
        native = dict(params)
        native.pop("early_stopping_rounds")
        rounds = native.pop("n_estimators")
        native.update(objective="binary:logistic" if len(classes) == 2 else "multi:softprob",
                      disable_default_eval_metric=True)
        if len(classes) > 2:
            native["num_class"] = len(classes)
        validation = [(xgb.DMatrix(xv[mv], label=yv[mv], nthread=threads), "validation_0")] if mv.any() else []
        # Fit and save the classification model or regression model as appropriate. Early stopping
        # depends on having usable validation labels.
        history = {}
        model = xgb.train(native, xgb.DMatrix(xt[mt], label=labels, nthread=threads),
                          num_boost_round=rounds, evals=validation, evals_result=history,
                          custom_metric=lambda p, d: fixed_class_logloss(p, d, classes, nclasses),
                          early_stopping_rounds=early_stopping, maximize=False, verbose_eval=False)
        record.update(best_iteration=int(model.best_iteration) if early_stopping else rounds - 1,
                      fitted_rounds=model.num_boosted_rounds(), fitted_trees=len(model.get_dump()),
                      evaluation_history=history, logloss_epsilon=LOGLOSS_EPSILON)
        record["selected_rounds"] = record["best_iteration"] + 1
        model.save_model(model_path)
        record["model_file"] = model_path.name
        raw = replay_output(model_path.parent, record, xv, check_hash=False)
    else:
        if nclasses:
            params.update(objective="multi:softprob" if nclasses == 4 else "binary:logistic",
                          eval_metric="mlogloss" if nclasses == 4 else "logloss")
            model = xgb.XGBClassifier(**params)
            record["engine"] = "sklearn_classifier"
        else:
            model = xgb.XGBRegressor(objective="reg:squarederror", eval_metric="mae", **params)
            record["engine"] = "sklearn_regressor"
        model.fit(xt[mt], yt[mt], eval_set=[(xv[mv], yv[mv])] if mv.any() else None, verbose=False)
        raw = model.predict_proba(xv) if nclasses else model.predict(xv)
        booster = model.get_booster()
        record.update(best_iteration=int(model.best_iteration) if early_stopping else params["n_estimators"] - 1,
                      fitted_rounds=booster.num_boosted_rounds(), fitted_trees=len(booster.get_dump()),
                      evaluation_history=model.evals_result() if mv.any() else {})
        # Convert predictions to the target's representation and retain the fit information needed to
        # reproduce them.
        record["selected_rounds"] = record["best_iteration"] + 1
        model.save_model(model_path)
        record["model_file"] = model_path.name
    processed = postprocess(raw, family)
    record.update(model_sha256=sha256_file(path.parent / record["model_file"]),
                  unclipped_min=float(raw.min()) if record["available"] else None,
                  unclipped_max=float(raw.max()) if record["available"] else None,
                  n_clipped=int((raw != processed).sum()) if record["available"] else 0)
    if record["available"] and not np.isfinite(processed).all():
        raise ValueError("Nonfinite supported prediction")
    return processed, record


# Reconstruct predictions from a saved fit. Handle constant or unavailable outputs separately from
# estimators stored on disk.
def replay_output(folder, record, features, check_hash=True):
    path = folder / record["model_file"]
    if path.parent != folder or (check_hash and sha256_file(path) != record["model_sha256"]):
        raise ValueError("Changed or foreign saved estimator")
    nclasses = record["nclasses"]
    if record["engine"] in ("unavailable", "constant_class"):
        value = json.loads(path.read_text())
        if value["kind"] != record["engine"] or value["nclasses"] != nclasses:
            raise ValueError("Estimator sentinel mismatch")
        shape = (len(features), nclasses) if nclasses else (len(features),)
        raw = np.full(shape, np.nan)
        if value["kind"] == "constant_class":
            if [value["class"]] != record["observed_classes"]:
                raise ValueError("Constant estimator class mismatch")
            raw[:] = 0
            raw[:, value["class"]] = 1
        return raw
    model = xgb.Booster()
    model.load_model(path)
    if model.num_boosted_rounds() != record["fitted_rounds"] or len(model.get_dump()) != record["fitted_trees"]:
        raise ValueError("Saved tree count mismatch")
    raw = model.predict(xgb.DMatrix(features), iteration_range=(0, record["selected_rounds"]))
    return expanded_probabilities(raw, record["observed_classes"], nclasses) if nclasses else raw


# Score only outputs for which the training data provided support. Classification uses class-based
# scores while numerical targets use absolute error.
def supported_score(y, mask, prediction, family, available):
    classification = family in ("ct", "band")
    expected = (*y.shape, 4 if family == "ct" else 2) if classification else y.shape
    if prediction.shape != expected or available.shape != (y.shape[-1],) or available.dtype != bool:
        raise ValueError("Prediction/support shape mismatch")
    # Reuse the same values across the requested dimensions so they line up with the entries being
    # compared.
    supported = np.broadcast_to(available, y.shape)
    finite = np.isfinite(prediction).all(-1) if classification else np.isfinite(prediction)
    missing = np.isnan(prediction).all(-1) if classification else np.isnan(prediction)
    if not finite[supported].all() or not missing[~supported].all():
        raise ValueError("Unavailable outputs must be NaN; supported outputs must be finite")
    valid = mask & supported
    if classification:
        predicted = prediction.argmax(-1) if family == "ct" else (prediction[..., 1] >= .5).astype(int)
        per_output = [float(f1_score(y[:, :, k][valid[:, :, k]], predicted[:, :, k][valid[:, :, k]],
                                    labels=np.arange(4 if family == "ct" else 2),
                                    average="macro" if family == "ct" else "binary", zero_division=0))
                      if valid[:, :, k].any() else None for k in range(y.shape[-1])]
        scores = [v for v in per_output if v is not None]
        score = -float(np.mean(scores)) if scores else None
        metric = "negative_macro_f1" if family == "ct" else "negative_mean_regional_f1"
    else:
        errors = np.abs(prediction - y)
        per_output = [float(errors[:, :, k][valid[:, :, k]].mean()) if valid[:, :, k].any() else None
                      for k in range(y.shape[-1])]
        score = float(errors[valid].mean()) if valid.any() else None
        metric = "pooled_valid_label_mae"
    return {"selection_score": score, "selection_metric": metric, "per_output_metric": per_output,
            "eligible_validation_labels": int(mask.sum()), "scored_validation_labels": int(valid.sum()),
            "available_outputs": available.tolist(), "no_validation_selection_possible": score is None}


# Fit the outputs belonging to one target family, preserving which rows have valid answers in each
# solvent.
def fit_family(table, split, features, family, setting, seed, threads, folder):
    if folder.exists():
        raise RuntimeError("Refusing to overwrite descriptor family")
    yt, mt = target_arrays(table.loc[split["train"]], family)
    yv, mv = target_arrays(table.loc[split["val"]], family)
    xt = features.loc[split["train"]].to_numpy()
    xv = features.loc[split["val"]].to_numpy()
    nclasses = 4 if family == "ct" else 2 if family == "band" else 0
    prediction = np.full((*yv.shape, nclasses) if nclasses else yv.shape, np.nan)
    records = []
    folder.mkdir(parents=True)
    for k in range(yt.shape[-1]):
        train = shared_inputs(xt, yt, mt, k)
        validation = shared_inputs(xv, yv, mv, k)
        value, record = fit_output(*train, *validation, family, setting, seed, threads,
                                   folder / f"output_{k + 1}_shared")
        prediction[:, :, k] = value.reshape((len(xv), 2, nclasses) if nclasses else (len(xv), 2))
        record["output"] = k + 1
        # Save the validation arrays, score and molecule identities together so the later search can
        # compare candidates on the correct examples.
        records.append(record)
    available = np.array([r["available"] for r in records], dtype=bool)
    np.savez_compressed(folder / "validation_predictions.npz", molecule_ids=np.array(split["val"]),
                        prediction=prediction, target=yv, mask=mv, available=available)
    report = {"family": family, "setting": setting, "seed": seed, "fits": records,
              "train_ids_sha256": object_sha256(split["train"]),
              "validation_ids_sha256": object_sha256(split["val"]),
              "feature_names": features.columns.tolist() + ["solvent_flag"],
              "prediction_sha256": sha256_file(folder / "validation_predictions.npz"),
              **supported_score(yv, mv, prediction, family, available)}
    write_json(folder / "report.json", finite_json(report))
    return report


# Use a small trial fit to check the inner table, descriptor dimensions and task setup before
# spending the full training budget.
def smoke(root, study, tier, threads):
    protocol, _, _ = load_protocol(root)
    table, split, fingerprint, _ = load_inner(root, study)
    if threads < 1:
        raise ValueError("Positive CPU count required")
    info = next(t for t in protocol["descriptor_training"]["tiers"] if t["name"] == tier)
    source = C.REPO_ROOT / "source_manifest.json"
    runtime = runtime_manifest(C.REPO_ROOT)
    if not source.exists() or runtime["git_dirty"]:
        raise ValueError("Smoke requires a clean frozen execution")
    inp = root / "revision/data/generalization" / study
    features = pd.read_parquet(inp / f"{tier}.parquet")
    if features.index.tolist() != split["train"] + split["val"] or features.shape[1] != info["n_molecular_features"]:
        raise ValueError("Wrong inner features")
    setting = dict(protocol["descriptor_training"]["candidate_settings"][0])
    setting.update(n_estimators=3, early_stopping_rounds=None)
    out = revision_output(root / "revision/results/generalization_descriptor_smoke" / study / tier, root=root)
    if out.exists():
        raise RuntimeError("Refusing to overwrite smoke evidence")
    out.mkdir(parents=True)
    start = time.monotonic()
    # Run the trial families and preserve a completion or failure record. The command-line options
    # identify the study and descriptor tier being checked.
    task = {"status": "running", "smoke": True, "study": study, "tier": tier, "scope": "inner_only",
            "test_data_used": False, "held_domain_targets_used": False, "protocol_sha256": PROTOCOL_HASH,
            "execution_path": str(C.REPO_ROOT), "source_manifest_sha256": sha256_file(source),
            "runtime": runtime, "xgboost_version": xgb.__version__, "threads": threads,
            "seed": protocol["descriptor_training"]["tuning_seed"], "setting": setting,
            "input_audit_sha256": sha256_file(inp / "audit.json"),
            "fingerprint": fingerprint, "feature_file_sha256": sha256_file(inp / f"{tier}.parquet"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "families": {}}
    write_json(out / "task.json", task)
    try:
        for family in protocol["families"]:
            fit_family(table, split, features, family, setting, task["seed"], threads, out / family)
            task["families"][family] = sha256_file(out / family / "report.json")
            write_json(out / "task.json", task)
            print(f"{study}/{tier}/{family}: fitted", flush=True)
        task.update(status="fitted_pending_audit", elapsed_seconds=time.monotonic() - start)
        write_json(out / "task.json", task)
        from revision.audit_generalization_descriptors import audit
        audit(root, study, tier, C.REPO_ROOT, task["source_manifest_sha256"], native_replay=True)
    except Exception:
        task.update(status="failed", traceback=traceback.format_exc(), elapsed_seconds=time.monotonic() - start)
        write_json(out / "task.json", task)
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--study", required=True)
    p.add_argument("--tier", choices=["geometry", "structure_nbo_gs"], required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--smoke", action="store_true", required=True)
    args = p.parse_args()
    smoke(args.project_root.resolve(), args.study, args.tier, args.threads)
