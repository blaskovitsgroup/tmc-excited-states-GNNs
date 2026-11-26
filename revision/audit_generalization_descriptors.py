"""Audit inner descriptor labels, stopping, scores, provenance and native replay."""

import argparse
import json
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from revision.descriptor_baselines import target_arrays
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_descriptors import postprocess, replay_output
from revision.generalization_inputs import PROTOCOL_HASH, load_inner, load_protocol, write_json
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, object_sha256, sha256_file


def independent_metrics(y, mask, prediction, family, support):
    # Reuse the same values across the requested dimensions so they line up with the entries being
    # compared.
    valid = mask & np.broadcast_to(support, mask.shape)
    metrics = []
    for k in range(y.shape[-1]):
        eligible = valid[:, :, k]
        if not eligible.any():
            metrics.append(None)
            continue
        target = y[:, :, k][eligible]
        p = prediction[:, :, k][eligible]
        if family not in ("ct", "band"):
            metrics.append(float(np.abs(p - target).mean()))
            continue
        if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
                or not np.allclose(p.sum(-1), 1, atol=2e-6, rtol=0)):
            raise ValueError("Invalid probability array")
        labels = p.argmax(-1) if family == "ct" else (p[:, 1] >= .5).astype(int)
        scores = []
        for c in (range(4) if family == "ct" else [1]):
            tp = int(((target == c) & (labels == c)).sum())
            fp = int(((target != c) & (labels == c)).sum())
            fn = int(((target == c) & (labels != c)).sum())
            scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
        metrics.append(float(np.mean(scores)))
    scores = [v for v in metrics if v is not None]
    if not scores:
        score = None
    elif family in ("ct", "band"):
        score = -float(np.mean(scores))
    else:
        score = float(np.abs(prediction[valid] - y[valid]).mean())
    return score, metrics, int(valid.sum())


def compare_optional(actual, expected):
    if actual is None or expected is None:
        if actual != expected:
            raise ValueError("Undefined metric changed")
    elif not np.isclose(actual, expected, rtol=0, atol=1e-12):
        raise ValueError("Independent metric differs")


def check_targets(actual, expected, family, raw=None, native=False):
    if actual.dtype != np.float64 or actual.shape != expected.shape:
        raise ValueError("Target dtype/shape changed")
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    different = ~((actual == expected) | (np.isnan(actual) & np.isnan(expected)))
    record = {"bitwise_equal": not different.any(), "rounding_differences": int(different.sum()),
              "max_absolute_difference": 0., "max_native_ulps_from_decimal": 0.,
              "max_local_ulps_from_decimal": 0.}
    if not different.any():
        return record
    if native or family not in ("peak_logf", "peak_logwidth") or raw is None:
        raise ValueError("Untransformed/native targets must match exactly")
    # Work with log(1 + x), which maps a zero to zero and compresses large values.
    np.testing.assert_allclose(np.log1p(raw), expected, atol=0, rtol=0, equal_nan=True)
    # libm/SIMD log1p can differ between arm64 and x86_64. Resolve only the
    # mismatches against a separate 100-digit reference; never relax replay.
    with localcontext() as context:
        context.prec = 100
        for idx in zip(*np.where(different)):
            if not np.isfinite(raw[idx]) or raw[idx] < 0:
                raise ValueError("Invalid raw regional target")
            correct = float((Decimal(1) + Decimal.from_float(float(raw[idx]))).ln())
            ulp = abs(np.spacing(correct))
            a, b = float(actual[idx]), float(expected[idx])
            if not np.isfinite([a, b]).all() or abs(a - correct) > ulp or abs(b - correct) > ulp:
                raise ValueError("Log target differs by more than one ULP from independent decimal reference")
            record["max_absolute_difference"] = max(record["max_absolute_difference"], abs(a - b))
            record["max_native_ulps_from_decimal"] = max(record["max_native_ulps_from_decimal"], abs(a - correct) / ulp)
            record["max_local_ulps_from_decimal"] = max(record["max_local_ulps_from_decimal"], abs(b - correct) / ulp)
    return record


def check_boosting_history(fit, setting):
    constant = fit["engine"] in ("constant_class", "unavailable")
    early = None if constant or fit["n_validation"] == 0 else setting["early_stopping_rounds"]
    if fit["effective_early_stopping_rounds"] != early:
        raise ValueError("Early-stopping rule differs from frozen budget/support")
    if constant:
        if (fit["selected_rounds"] != 0 or fit["fitted_rounds"] != 0 or fit["fitted_trees"] != 0
                or fit["best_iteration"] is not None or fit["evaluation_history"]):
            raise ValueError("Constant/unavailable output has fitted trees")
        return
    rounds = fit["fitted_rounds"]
    history = fit["evaluation_history"]
    if fit["n_validation"]:
        metric = ("fixed_class_logloss" if fit["engine"] == "mapped_class_booster" else
                  "mlogloss" if fit["nclasses"] == 4 else "logloss" if fit["nclasses"] else "mae")
        if set(history) != {"validation_0"} or set(history["validation_0"]) != {metric}:
            raise ValueError("Wrong validation metric for stopping")
        values = history["validation_0"][metric]
        if len(values) != rounds or not np.isfinite(values).all() or np.any(np.asarray(values) < 0):
            raise ValueError("Missing/nonfinite stopping history")
        best = int(np.argmin(values)) if early else setting["n_estimators"] - 1
        if early:
            running_best, best_index = float("inf"), 0
            for i, value in enumerate(values):
                if value < running_best:
                    running_best, best_index = value, i
                if i - best_index >= early and i != len(values) - 1:
                    raise ValueError("History continued after the first stopping point")
    else:
        if history:
            raise ValueError("Validation history despite zero labels")
        best = setting["n_estimators"] - 1
    expected_rounds = min(setting["n_estimators"], best + 1 + early) if early else setting["n_estimators"]
    trees_per_round = len(fit["observed_classes"]) if fit["nclasses"] == 4 and len(fit["observed_classes"]) > 2 else 1
    if (rounds != expected_rounds or fit["best_iteration"] != best or fit["selected_rounds"] != best + 1
            or fit["fitted_trees"] != rounds * trees_per_round):
        raise ValueError("Selected iteration/tree count violates frozen stopping rule")


def audit(root, study, tier, execution, source_hash, native_replay=False, stage="smoke", task_index=None):
    auditor_manifest = C.REPO_ROOT / "source_manifest.json"
    if not auditor_manifest.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("Audit requires its own clean frozen source")
    auditor_source_hash = sha256_file(auditor_manifest)
    verify_snapshot(root, C.REPO_ROOT.name, auditor_source_hash)
    execution = root / "revision/executions" / Path(execution).name
    verify_snapshot(root, execution.name, source_hash)
    if git_is_dirty(execution):
        raise ValueError("Execution snapshot changed")
    manifest = json.loads((execution / "source_manifest.json").read_text())
    files = {r["path"]: r["sha256"] for r in manifest["files"]}
    for name in ("revision/generalization_descriptors.py",
                 "revision/descriptor_baselines.py", "revision/generalization_inputs.py"):
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(C.REPO_ROOT / name) != files[name]:
            raise ValueError("Audit implementation differs from frozen execution")
    protocol, _, _ = load_protocol(root)
    table, split, fingerprint, _ = load_inner(root, study)
    selection_hash, readiness_hash = None, None
    if stage == "smoke":
        folder = root / "revision/results/generalization_descriptor_smoke" / study / tier
        expected_setting = dict(protocol["descriptor_training"]["candidate_settings"][0])
        expected_setting.update(n_estimators=3, early_stopping_rounds=None)
        settings = {family: expected_setting for family in protocol["families"]}
        seed = protocol["descriptor_training"]["tuning_seed"]
    else:
        from revision.generalization_descriptor_runs import specification
        from revision.train_generalization import READINESS, training_gate
        training_gate(root, require_current_execution=False)
        s, t, seed, settings, selection_hash, folder = specification(root, protocol, stage, task_index)
        if (s, t) != (study, tier):
            raise ValueError("Wrong study/tier for frozen task index")
        readiness_hash = sha256_file(root / READINESS)
        if sha256_file(C.REPO_ROOT / "revision/generalization_descriptor_runs.py") != files["revision/generalization_descriptor_runs.py"]:
            raise ValueError("Production orchestration changed")
    out = folder / ("native_audit.json" if native_replay else "local_audit.json")
    if out.exists():
        raise RuntimeError("Refusing to replace descriptor audit")
    task = json.loads((folder / "task.json").read_text())
    inputs = root / "revision/data/generalization" / study
    expected = {"status": "fitted_pending_audit", "smoke": stage == "smoke", "study": study, "tier": tier,
                "scope": "inner_only", "test_data_used": False, "held_domain_targets_used": False,
                "protocol_sha256": PROTOCOL_HASH, "source_manifest_sha256": source_hash,
                "fingerprint": fingerprint, "input_audit_sha256": sha256_file(inputs / "audit.json"),
                "seed": seed,
                "feature_file_sha256": sha256_file(inputs / f"{tier}.parquet")}
    expected.update({"setting": settings[protocol["families"][0]]} if stage == "smoke" else
                    {"stage": stage, "task": task_index, "settings_by_family": settings,
                     "selection_sha256": selection_hash, "readiness_sha256": readiness_hash})
    if any(task.get(k) != value for k, value in expected.items()):
        raise ValueError("Descriptor task differs from frozen protocol/inner inputs")
    runtime = task["runtime"]
    if (runtime["git_dirty"] or runtime["git_commit"] != git_commit(execution)
            or not task["slurm_job_id"] or runtime["slurm_job_id"] != task["slurm_job_id"]
            or Path(task["execution_path"]).name != execution.name
            or task["elapsed_seconds"] <= 0 or task["threads"] < 1):
        raise ValueError("Invalid native runtime provenance")
    if set(task["families"]) != set(protocol["families"]):
        raise ValueError("Missing target family")
    features = pd.read_parquet(inputs / f"{tier}.parquet")
    xtest = features.loc[split["val"]].to_numpy()
    xflag = np.column_stack([np.repeat(xtest, 2, axis=0), np.tile([0., 1.], len(xtest))])
    receipts, rounding = {}, {}
    for family in protocol["families"]:
        expected_setting = settings[family]
        path = folder / family
        report_path = path / "report.json"
        if sha256_file(report_path) != task["families"][family]:
            raise ValueError("Family report changed")
        report = json.loads(report_path.read_text())
        prediction_path = path / "validation_predictions.npz"
        if sha256_file(prediction_path) != report["prediction_sha256"]:
            raise ValueError("Prediction archive changed")
        yp, mp = target_arrays(table.loc[split["val"]], family)
        yt, mt = target_arrays(table.loc[split["train"]], family)
        expected_support = mt.any((0, 1))
        nclasses = 4 if family == "ct" else 2 if family == "band" else 0
        with np.load(prediction_path, allow_pickle=False) as data:
            if data["molecule_ids"].tolist() != split["val"]:
                raise ValueError("Predictions not in inner validation order")
            raw = None
            if family in ("peak_logf", "peak_logwidth"):
                prefix = "f_max" if family == "peak_logf" else "sigma"
                raw = np.stack([table.loc[split["val"], [f"{prefix}_{r}_{s}" for r in C.REGIONS]].to_numpy(float)
                                for s in C.SOLVENTS], axis=1)
            rounding[family] = check_targets(data["target"], yp, family, raw, native=native_replay)
            np.testing.assert_array_equal(data["mask"], mp)
            np.testing.assert_array_equal(data["available"], expected_support)
            prediction = data["prediction"]
        if prediction.shape != ((*yp.shape, nclasses) if nclasses else yp.shape):
            raise ValueError("Output shape/30-state coverage differs")
        if (report["family"] != family or report["seed"] != task["seed"] or report["setting"] != expected_setting
                or report["feature_names"] != features.columns.tolist() + ["solvent_flag"]
                or report["train_ids_sha256"] != object_sha256(split["train"])
                or report["validation_ids_sha256"] != object_sha256(split["val"])
                or len(report["fits"]) != yt.shape[-1]):
            raise ValueError("Family configuration mismatch")
        for k, fit in enumerate(report["fits"]):
            observed = np.unique(yt[:, :, k][mt[:, :, k]]).astype(int).tolist() if nclasses else None
            supported = bool(expected_support[k])
            kind = ("unavailable" if not supported else "constant_class" if nclasses and len(observed) == 1
                    else "mapped_class_booster" if nclasses == 4 and len(observed) < 4
                    else "sklearn_classifier" if nclasses else "sklearn_regressor")
            expected_fit = {"n_train": int(mt[:, :, k].sum()), "n_validation": int(mp[:, :, k].sum()),
                            "observed_classes": observed, "available": supported, "output": k + 1,
                            "engine": kind, "nclasses": nclasses,
                            "validation_score_available": bool(supported and mp[:, :, k].any())}
            if any(fit.get(key) != value for key, value in expected_fit.items()):
                raise ValueError("Output training support or class handling differs")
            if nclasses:
                for part, y, mask in (("train", yt, mt), ("validation", yp, mp)):
                    counts = np.bincount(y[:, :, k][mask[:, :, k]].astype(int), minlength=nclasses).tolist()
                    if fit[f"{part}_class_counts"] != counts:
                        raise ValueError("Class counts differ")
            v = prediction[:, :, k]
            if supported and not np.isfinite(v).all() or not supported and not np.isnan(v).all():
                raise ValueError("Prediction availability inconsistent")
            check_boosting_history(fit, expected_setting)
            if family in ("logf", "peak_logf", "peak_logwidth", "nto") and supported and (v < 0).any():
                raise ValueError("Postprocessing bounds differ")
            if family == "nto" and supported and (v > 1).any():
                raise ValueError("NTO fraction exceeds one")
            if native_replay:
                raw = replay_output(path, fit, xflag)
                if kind not in ("constant_class", "unavailable"):
                    booster = xgb.Booster()
                    booster.load_model(path / fit["model_file"])
                    if booster.num_features() != xflag.shape[1]:
                        raise ValueError("Saved estimator feature count changed")
                    if fit["effective_early_stopping_rounds"] and int(booster.attr("best_iteration")) != fit["best_iteration"]:
                        raise ValueError("Saved estimator selected iteration changed")
                replay = postprocess(raw, family).reshape(v.shape)
                # Compare the recomputed numbers with their reference values, allowing the stated
                # numerical tolerance.
                np.testing.assert_allclose(replay, v, rtol=0, atol=0, equal_nan=True)
                compare_optional(fit["unclipped_min"], float(raw.min()) if supported else None)
                compare_optional(fit["unclipped_max"], float(raw.max()) if supported else None)
                if fit["n_clipped"] != (int((raw != postprocess(raw, family)).sum()) if supported else 0):
                    raise ValueError("Clipping count differs")
        score, metrics, nvalid = independent_metrics(yp, mp, prediction, family, expected_support)
        compare_optional(report["selection_score"], score)
        # Walk the inputs together. Strict pairing catches different lengths instead of silently
        # dropping trailing entries.
        for a, b in zip(report["per_output_metric"], metrics, strict=True):
            compare_optional(a, b)
        if (report["eligible_validation_labels"] != int(mp.sum()) or report["scored_validation_labels"] != nvalid
                or report["available_outputs"] != expected_support.tolist()
                or report["no_validation_selection_possible"] != (score is None)):
            raise ValueError("Coverage/selection availability differs")
        receipts[family] = {"report_sha256": sha256_file(report_path), "prediction_sha256": sha256_file(prediction_path)}
    native_path = folder / "native_audit.json"
    if not native_replay:
        native = json.loads(native_path.read_text())
        if (native["status"] != "passed" or not native["native_model_replay"] or native["families"] != receipts
                or native["source_manifest_sha256"] != source_hash
                or native["task_sha256"] != sha256_file(folder / "task.json")
                or native["script_sha256"] != files["revision/audit_generalization_descriptors.py"]):
            raise ValueError("Native replay audit missing or inconsistent")
    result = {"status": "passed", "study": study, "tier": tier, "smoke": stage == "smoke",
              "test_data_used": False, "held_domain_targets_used": False, "protocol_sha256": PROTOCOL_HASH,
              "source_manifest_sha256": source_hash, "execution_commit": git_commit(execution),
              "task_sha256": sha256_file(folder / "task.json"), "families": receipts,
              "native_model_replay": native_replay, "script_sha256": sha256_file(Path(__file__)),
              "auditor_source_manifest_sha256": auditor_source_hash,
              "auditor_execution_commit": git_commit(C.REPO_ROOT),
              "cross_runtime_target_rounding": rounding,
              "native_audit_sha256": None if native_replay else sha256_file(native_path),
              "scope": "All inner validation IDs, audited targets/masks, training support, stopping histories, all 30 E/f and available other outputs, independent scores; exact saved-model replay only in native audit. Smoke metrics are not scientific results."}
    if stage != "smoke":
        result.update(stage=stage, task=task_index, seed=seed, settings_by_family=settings,
                      selection_sha256=selection_hash, readiness_sha256=readiness_hash)
    write_json(out, result)
    print(json.dumps({"status": "passed", "study": study, "tier": tier, "native_replay": native_replay}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--study", required=True)
    p.add_argument("--tier", required=True)
    p.add_argument("--execution", required=True)
    p.add_argument("--source-hash", required=True)
    p.add_argument("--stage", choices=["smoke", "search", "final"], default="smoke")
    p.add_argument("--task", type=int)
    args = p.parse_args()
    audit(args.project_root.resolve(), args.study, args.tier, args.execution, args.source_hash,
          stage=args.stage, task_index=args.task)
