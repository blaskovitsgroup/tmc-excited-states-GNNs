"""Validation-only comparison for the oscillator-strength weighting follow-up."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..provenance import object_sha256, sha256_file
from .ensemble_manifest import _load_valid_member
from .locked_eval import _energy_summary, _neural_secondary, _predict_neural
from .selected_output_audit import _assert_neural_constraints
from .trainer import FROZEN_SEEDS


PROTOCOL = (
    Path(__file__).resolve().parents[2]
    / "protocol/followups/OSCILLATOR_STRENGTH_V1_PROTOCOL.md"
)
MODEL_ID = "painn_3d"


def _members(runs_root: Path) -> list[dict]:
    members = [
        _load_valid_member(
            runs_root / f"{MODEL_ID}_seed{seed}",
            MODEL_ID,
            seed,
        )
        for seed in FROZEN_SEEDS
    ]
    failures = [member for member in members if member["status"] != "valid"]
    if failures:
        raise RuntimeError(
            "oscillator follow-up comparison requires all five fixed seeds; "
            f"invalid seeds={[member['seed'] for member in failures]}"
        )
    return members


def _raw_f_metrics(logf_prediction: np.ndarray, logf_target: np.ndarray) -> dict:
    prediction = np.expm1(np.asarray(logf_prediction, dtype=float))
    target = np.expm1(np.asarray(logf_target, dtype=float))
    valid = np.isfinite(prediction) & np.isfinite(target)
    prediction = prediction[valid]
    target = target[valid]

    def errors(mask: np.ndarray) -> dict:
        if not mask.any():
            return {"n": 0, "mae": float("nan"), "rmse": float("nan")}
        residual = prediction[mask] - target[mask]
        return {
            "n": int(mask.sum()),
            "mae": float(np.mean(np.abs(residual))),
            "rmse": float(np.sqrt(np.mean(residual**2))),
        }

    return {
        "all": errors(np.ones_like(target, dtype=bool)),
        "f_lt_0.01": errors(target < 0.01),
        "f_ge_0.05": errors(target >= 0.05),
        "f_ge_0.10": errors(target >= 0.10),
    }


def _summary(arrays: dict[str, np.ndarray]) -> dict:
    mean_energy = arrays["energy_prediction"].mean(axis=0)
    mean_logf = arrays["logf_prediction"].mean(axis=0)
    result = {
        "energy": _energy_summary(mean_energy, arrays["energy_target"]),
        "secondary": _neural_secondary(arrays),
        "raw_f": {},
    }
    for solvent_index, solvent in enumerate(("gasphase", "acetone")):
        result["raw_f"][solvent] = _raw_f_metrics(
            mean_logf[:, solvent_index],
            arrays["logf_target"][:, solvent_index],
        )
    result["raw_f"]["joint"] = _raw_f_metrics(
        mean_logf,
        arrays["logf_target"],
    )
    return result


def _numeric_delta(followup, baseline):
    if isinstance(followup, dict) and isinstance(baseline, dict):
        return {
            key: _numeric_delta(followup[key], baseline[key])
            for key in followup.keys() & baseline.keys()
        }
    if (
        isinstance(followup, (int, float))
        and not isinstance(followup, bool)
        and isinstance(baseline, (int, float))
        and not isinstance(baseline, bool)
    ):
        return float(followup - baseline)
    return None


def compare_validation_only(
    baseline_runs_root: Path,
    followup_runs_root: Path,
    development_table_path: Path,
    development_split_path: Path,
    data_fingerprint_path: Path,
    selected_output_audit_path: Path,
    output_path: Path,
) -> dict:
    if output_path.exists():
        raise RuntimeError(f"refusing to overwrite follow-up report: {output_path}")
    fingerprint = json.loads(data_fingerprint_path.read_text())
    if sha256_file(development_table_path) != fingerprint["development_table_sha256"]:
        raise RuntimeError("development table hash mismatch")
    if sha256_file(development_split_path) != fingerprint["development_split_sha256"]:
        raise RuntimeError("development split hash mismatch")
    split = json.loads(development_split_path.read_text())
    if "test" in split:
        raise RuntimeError("development split unexpectedly contains test IDs")
    cleaned = pd.read_parquet(development_table_path)
    expected_ids = set(split["train"]) | set(split["val"])
    if set(cleaned["id"]) != expected_ids:
        raise RuntimeError("development table IDs do not match split IDs")

    selected_audit = json.loads(selected_output_audit_path.read_text())
    if selected_audit.get("scope") != "selected_checkpoint_validation_outputs_only":
        raise RuntimeError("selected-output audit has the wrong scope")
    if selected_audit.get("test_information_used") is not False:
        raise RuntimeError("selected-output audit is not validation-only")
    if selected_audit.get("valid_seeds") != list(FROZEN_SEEDS):
        raise RuntimeError("selected-output audit does not contain all fixed seeds")

    source_fingerprint = object_sha256(fingerprint)
    baseline_members = _members(baseline_runs_root)
    followup_members = _members(followup_runs_root)
    baseline_arrays = _predict_neural(
        baseline_members,
        cleaned,
        split["val"],
        source_fingerprint,
        dataset_tag="oscillator_followup_baseline_validation",
    )
    followup_arrays = _predict_neural(
        followup_members,
        cleaned,
        split["val"],
        source_fingerprint,
        dataset_tag="oscillator_followup_candidate_validation",
    )
    _assert_neural_constraints(baseline_arrays, "baseline_painn_3d")
    _assert_neural_constraints(followup_arrays, "followup_painn_3d")
    for key in baseline_arrays:
        if key.endswith("_target") or key.endswith("_mask"):
            if not np.array_equal(
                baseline_arrays[key], followup_arrays[key], equal_nan=True
            ):
                raise RuntimeError(f"validation target mismatch for {key}")

    baseline_summary = _summary(baseline_arrays)
    followup_summary = _summary(followup_arrays)
    result = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "post_confirmatory_exploratory_validation_only",
        "test_information_loaded": False,
        "model_id": MODEL_ID,
        "n_validation_molecules": len(split["val"]),
        "fixed_seeds": list(FROZEN_SEEDS),
        "protocol": str(PROTOCOL),
        "protocol_sha256": sha256_file(PROTOCOL),
        "development_table_sha256": sha256_file(development_table_path),
        "development_split_sha256": sha256_file(development_split_path),
        "data_fingerprint_sha256": source_fingerprint,
        "selected_output_audit_sha256": sha256_file(selected_output_audit_path),
        "baseline": baseline_summary,
        "followup": followup_summary,
        "delta_followup_minus_baseline": _numeric_delta(
            followup_summary, baseline_summary
        ),
        "interpretation_rule": (
            "Metric deltas are follow-up minus baseline. Lower is favorable for "
            "MAE, RMSE, IAE, and Brier-type errors; higher is favorable for "
            "correlations, cosine similarity, AUROC, F1, recall, precision, "
            "specificity, and accuracy. No automatic replacement decision is made."
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        "[oscillator-followup] validation comparison written; "
        "locked test was not loaded"
    )
    return result
