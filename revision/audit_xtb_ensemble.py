"""Verify frozen xTB ensemble evidence and independently check key metrics."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from revision.descriptor_baselines import target_arrays
from revision.evaluation import evaluate_arrays, state_metrics
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.predict_geometry import PREDICTION_HEADS, load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.locked_eval import _validate_prediction_arrays
from tmqmg_es.train.metrics import spectrum_metrics


def close(actual, expected):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError("Metric schema differs")
        for key in expected:
            close(actual[key], expected[key])
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError("Metric length differs")
        for a, e in zip(actual, expected):
            close(a, e)
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    elif actual != expected:
        raise ValueError("Metric value differs")


def classification(y, p, classes):
    counts = np.bincount(y.astype(int) * classes + p.astype(int), minlength=classes**2).reshape(classes, classes)
    true_positive = counts.diagonal()
    denominator = counts.sum(0) + counts.sum(1)
    f1 = np.divide(2 * true_positive, denominator, out=np.zeros(classes), where=denominator != 0)
    return float(true_positive.sum() / len(y)), float(f1.mean()), counts


def validate_raw_reference(log_target, raw_reference):
    if raw_reference.shape != log_target.shape or raw_reference.dtype != np.float32:
        raise ValueError("Wrong transformed-reference shape or precision")
    accurate = np.array([math.expm1(float(x)) for x in log_target.ravel()]).reshape(log_target.shape)
    unit = np.spacing(accurate.astype(np.float32)).astype(float)
    if not np.isfinite(raw_reference).all() or np.any(np.abs(raw_reference.astype(float) - accurate) > unit):
        raise ValueError("Transformed reference differs by more than one float32 ULP from scalar float64 expm1")
    # Undo the log(1 + x) transform before working in the original units.
    current = np.expm1(log_target)
    if not np.isfinite(current).all():
        raise ValueError("Nonfinite native target transform")
    return {"max_float32_ulp_error_against_scalar_float64_expm1": float(np.max(np.abs(raw_reference - accurate) / unit)),
            "native_max_float32_ulp_error_against_scalar_float64_expm1": float(np.max(np.abs(current - accurate) / unit)),
            "native_count_above_one_ulp_not_used_for_replay": int(np.count_nonzero(np.abs(current - accurate) > unit)),
            "max_absolute_difference_from_this_runtime_numpy": float(np.max(np.abs(current.astype(float) - raw_reference))),
            "n_differences_from_this_runtime_numpy": int(np.count_nonzero(raw_reference != current)),
            "reference_precision": "Pinned original-metric float32 expm1 targets must be within one ULP of scalar float64 math.expm1. Runtime float32 transforms are diagnosed but not used for raw-f/spectrum replay; the one-ULP pin and 1e-12 metric tolerances are unchanged."}


def independent_checks(arrays, master_energy, saved, raw_reference=None):
    # Explicit five-term arithmetic avoids the production mean/variance helper.
    means = {k: sum(arrays[k][i].astype(np.float64) for i in range(5)) / 5 for k in PREDICTION_HEADS}
    energy = means["energy_prediction"]
    variance = sum((arrays["energy_prediction"][i] - energy)**2 for i in range(5)) / 5
    expected_scale = np.sum((energy - master_energy)**2 / np.maximum(variance, 1e-8)) / master_energy.size
    calibration = saved["energy_uncertainty_calibration"]
    close(expected_scale, calibration["epistemic_variance_scale"])
    close(int((variance < 1e-8).sum()), calibration["variance_below_floor_count"])
    if calibration["labels"] != master_energy.size or calibration["member_variance_ddof"] != 0:
        raise ValueError("Calibration scope differs")
    metrics = saved["validation_metrics"]
    for s, solvent in enumerate(C.SOLVENTS):
        primary = metrics["solvents"][solvent]
        secondary = metrics["secondary_legacy_definitions"]["solvents"][solvent]
        close(np.abs(energy[:, s] - arrays["energy_target"][:, s]).mean(), primary["energy_mae_eV"])
        for family, key in (("energy", "energy_by_state"), ("logf", "logf_by_state"), ("raw_f", "raw_f_by_state")):
            if family == "raw_f":
                target = np.expm1(arrays["logf_target"][:, s]) if raw_reference is None else raw_reference[:, s]
                prediction = np.expm1(means["logf_prediction"][:, s])
            else:
                target = arrays[family + "_target"][:, s]
                prediction = means[family + "_prediction"][:, s]
            for state in range(30):
                delta = prediction[:, state] - target[:, state]
                row = primary[key][state]
                close(row["state"], state + 1)
                close(row["n"], len(target))
                close(row["mae"], np.abs(delta).sum() / len(delta))
                close(row["rmse"], np.sqrt(np.dot(delta, delta) / len(delta)))
                close(row["signed_error"], delta.sum() / len(delta))
        for name, scale in (("raw", 1.), ("own_validation_scaled", expected_scale)):
            std = np.sqrt(variance[:, s] * scale)
            residual = np.abs(energy[:, s] - arrays["energy_target"][:, s])
            u = primary["uncertainty"][name]
            close(u["coverage_68"], np.count_nonzero(residual <= std) / residual.size)
            close(u["coverage_95"], np.count_nonzero(residual <= 1.96 * std) / residual.size)
            close(u["mean_95_interval_width_eV"], (3.92 * std).mean())
        for r, region in enumerate(C.REGIONS):
            present = means["band_probability"][:, s, r] >= .5
            truth = arrays["band_target"][:, s, r].astype(bool)
            tp, fp, fn, tn = (int(v.sum()) for v in (present & truth, present & ~truth, ~present & truth, ~present & ~truth))
            band = secondary["bands"][region]
            close(band["confusion"], {"tp": tp, "fp": fp, "fn": fn, "tn": tn})
            close(band["f1"], 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.)
            mask = arrays["peak_mask"][:, s, r].astype(bool)
            for family, metric in (("peak_energy", "conditional_energy_mae_eV"), ("peak_logf", "conditional_logf_mae"),
                                   ("peak_logwidth", "conditional_logwidth_mae")):
                target = arrays[family + "_target"][:, s, r]
                valid = mask & np.isfinite(target)
                value = float(np.abs(means[family + "_prediction"][:, s, r][valid] - target[valid]).mean()) if valid.any() else None
                close(secondary["peaks"][region][metric], value)
        mask = arrays["ct_mask"][:, s].astype(bool)
        p = means["ct_probability"][:, s].argmax(-1)
        accuracy, macro, counts = classification(arrays["ct_target"][mask, s], p[mask], 4)
        close(secondary["ct"]["accuracy"], accuracy)
        close(secondary["ct"]["macro_f1"], macro)
        close(secondary["ct"]["confusion_matrix"], counts.tolist())
        mask = np.repeat(arrays["nto_mask"][:, s, None].astype(bool), 2, axis=1)
        target = arrays["nto_target"][:, s]
        mask &= np.isfinite(target)
        close(secondary["nto"]["metal_fraction_mae"], np.abs(means["nto_prediction"][:, s][mask] - target[mask]).mean())
    return {"variance_scale": float(expected_scale), "all_state_mae_rmse_signed_errors_checked": True,
            "coverage_and_interval_widths_checked": True, "band_confusion_f1_checked": True,
            "conditional_peak_errors_checked": True, "ct_confusion_accuracy_macro_f1_checked": True,
            "nto_masked_mae_checked": True}


def main(args):
    root = args.project_root.resolve()
    out = args.out.resolve()
    # Check where the resolved path points before using it. A relative path can still lead outside
    # the expected directory.
    if root.name != "V3_After_Rev" or not out.is_relative_to(root / "revision/results") or out.exists():
        raise ValueError("New receipt inside isolated revision results required")
    if git_is_dirty(C.REPO_ROOT):
        raise ValueError("Clean frozen audit source required")
    verify_snapshot(root, C.REPO_ROOT.name, sha256_file(C.REPO_ROOT / "source_manifest.json"))
    path = root / f"revision/protocol_xtb_ensemble_{args.condition}.json"
    saved = json.loads(path.read_text())
    content = {k: v for k, v in saved.items() if k != "content_sha256"}
    if object_sha256(content) != saved["content_sha256"]:
        raise ValueError("Frozen ensemble manifest content changed")
    protocol = json.loads((root / "revision/protocol_xtb_training.json").read_text())
    if (saved["status"] != "frozen_validation_ensemble" or saved["condition"] != args.condition
            or saved["fixed_seeds"] != protocol["seeds"] or len(saved["members"]) != 5
            or [m["seed"] for m in saved["members"]] != protocol["seeds"]
            or any(saved[k] for k in ("test_data_used", "test_inference_authorized", "held_domain_inference_authorized"))):
        raise ValueError("Wrong membership or scope")
    verify_snapshot(root, saved["execution"], saved["source_manifest_sha256"])
    for relative, digest in saved["verified_files_sha256"].items():
        file = (root / relative).resolve()
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if not file.is_relative_to(root) or sha256_file(file) != digest:
            raise ValueError("Frozen evidence hash changed")
    table, split = load_development(root)
    for part, key in (("train", "train_ids_sha256"), ("val", "validation_ids_sha256")):
        if object_sha256(split[part]) != saved[key]:
            raise ValueError("Development IDs changed")
    arrays, predictions = {}, {k: [] for k in PREDICTION_HEADS}
    for member in saved["members"]:
        relative = member["validation_prediction"]
        if relative not in saved["verified_files_sha256"]:
            raise ValueError("Unbound predictions")
        with np.load(root / relative, allow_pickle=False) as data:
            _validate_prediction_arrays(data, "painn_3d", 1, len(split["val"]))
            if data["molecule_ids"].tolist() != split["val"]:
                raise ValueError("Prediction ordering changed")
            for key in data.files:
                if key in predictions:
                    predictions[key].append(data[key][0].astype(np.float64))
                elif key not in arrays:
                    arrays[key] = data[key].copy()
                else:
                    np.testing.assert_equal(arrays[key], data[key])
    arrays.update({k: np.stack(v) for k, v in predictions.items()})
    energy, mask = target_arrays(table.loc[split["val"]], "energy")
    if not mask.all() or energy.shape[1:] != (2, 30):
        raise ValueError("Incomplete calibration energies")
    reference_path = root / f"revision/results/xtb_ensemble_{args.condition}_raw_f_reference.npz"
    reference_receipt = reference_path.with_suffix(".json")
    if args.prepare_reference:
        if reference_path.exists() or reference_receipt.exists():
            raise ValueError("Refusing to replace pinned transformed targets")
        raw_reference = np.expm1(arrays["logf_target"])
    else:
        record = json.loads(reference_receipt.read_text())
        if record["manifest_sha256"] != sha256_file(path) or record["reference_sha256"] != sha256_file(reference_path):
            raise ValueError("Pinned transformed targets differ from verified manifest")
        with np.load(reference_path, allow_pickle=False) as reference:
            np.testing.assert_equal(reference["logf_target"], arrays["logf_target"])
            raw_reference = reference["raw_f_target"].copy()
    rounding = validate_raw_reference(arrays["logf_target"], raw_reference)
    checks = independent_checks(arrays, energy, saved, raw_reference)
    replay = evaluate_arrays(arrays, checks["variance_scale"])
    for s, solvent in enumerate(C.SOLVENTS):
        u = replay["solvents"][solvent]["uncertainty"]
        u["own_validation_scaled"] = u.pop("original_validation_scaled")
        # Only the platform-dependent float32 target transform is pinned; predictions are untouched.
        f_pred = np.expm1(arrays["logf_prediction"].mean(0)[:, s])
        replay["solvents"][solvent]["raw_f_by_state"] = state_metrics(raw_reference[:, s], f_pred)
        replay["secondary_legacy_definitions"]["solvents"][solvent]["spectrum"] = spectrum_metrics(
            arrays["energy_prediction"].mean(0)[:, s], f_pred, arrays["energy_target"][:, s], raw_reference[:, s])
    close(replay, saved["validation_metrics"])
    if args.prepare_reference:
        np.savez_compressed(reference_path, logf_target=arrays["logf_target"], raw_f_target=raw_reference)
        reference_receipt.write_text(json.dumps({"manifest_sha256": sha256_file(path),
            "reference_sha256": sha256_file(reference_path), "original_metric_replay_passed": True,
            "independent_roundoff_check": rounding, "script_sha256": sha256_file(Path(__file__))}, indent=2) + "\n")
    result = {"status": "passed", "scope": "saved_validation_predictions_only", "condition": args.condition,
              "test_inference_performed": False, "test_inference_authorized": False,
              "manifest_sha256": sha256_file(path), "bound_evidence_files_verified": len(saved["verified_files_sha256"]),
              "independent_checks": checks, "full_metric_replay": "all values matched within 1e-12 absolute/relative",
              "raw_f_reference_sha256": sha256_file(reference_path), "raw_f_reference_receipt_sha256": sha256_file(reference_receipt),
              "transformed_target_roundoff_check": rounding,
              "limitation": "R2, rank correlations, spectrum metrics and remaining auxiliary metrics use a replay of the established metric routines, not a second independent implementation. Member targets/masks were independently audited before freezing.",
              "runtime": runtime_manifest(C.REPO_ROOT), "script_sha256": sha256_file(Path(__file__)),
              "created_utc": datetime.now(timezone.utc).isoformat()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "passed", "condition": args.condition, "variance_scale": checks["variance_scale"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--condition", choices=("scratch", "fine_tune"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prepare-reference", action="store_true")
    main(parser.parse_args())
