"""Post-confirmatory audit and evaluation for the MACE-MP-0 stability follow-up."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C
from ..provenance import git_commit, git_is_dirty, object_sha256, sha256_file
from . import metrics as M
from .ensemble_manifest import _load_valid_member, _validation_calibration
from .locked_eval import (
    _energy_summary,
    _json_safe,
    _neural_secondary,
    _predict_neural,
    _uncertainty_summary,
    _validate_prediction_arrays,
)
from .selected_output_audit import _assert_neural_constraints
from .trainer import FROZEN_SEEDS

MODEL_ID = "mace_mp0_stable_finetune"
PROTOCOL_PATH = C.REPO_ROOT / "protocol/followups/MACE_MP0_STABILITY_PROTOCOL.md"
AMENDMENT_PATH = (
    C.REPO_ROOT / "protocol/followups/amendments/0001_walltime_extension.md"
)
ORIGINAL_UNLOCK_PATH = C.REPO_ROOT / "protocol/TEST_UNLOCKED.json"
VOVZOV_ID = "VOVZOV"


def _write_new_json(path: Path, value: dict) -> None:
    if path.exists():
        raise RuntimeError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(value), indent=2, allow_nan=False) + "\n")


def _members(runs_root: Path) -> list[dict]:
    members = [
        _load_valid_member(
            runs_root / f"{MODEL_ID}_seed{seed}",
            MODEL_ID,
            seed,
        )
        for seed in FROZEN_SEEDS
    ]
    if [member["seed"] for member in members] != list(FROZEN_SEEDS):
        raise RuntimeError("follow-up seed order differs from the frozen order")
    if any(member["status"] != "valid" for member in members):
        raise RuntimeError("the follow-up requires all five fixed seeds to be valid")
    return members


def _load_validation_member(member: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(member["validation_predictions"], allow_pickle=False) as values:
        ids = values["molecule_ids"].astype(str)
        prediction = np.stack(
            [values["gasphase_prediction"], values["acetone_prediction"]], axis=1
        )
        target = np.stack(
            [values["gasphase_target"], values["acetone_target"]], axis=1
        )
    return ids, prediction, target


def audit_followup_runs(runs_root: Path, output_path: Path) -> dict:
    """Verify all selected checkpoints and their stored validation predictions."""
    members = _members(runs_root)
    reference_ids = None
    reference_target = None
    predictions = []
    rows = []
    fingerprints = set()

    for member in members:
        run_dir = Path(member["run_dir"])
        report = json.loads((run_dir / "report.json").read_text())
        run_manifest = json.loads((run_dir / "run_manifest.json").read_text())
        config = report["config"]
        checks = {
            "report_status_valid": report["status"] == "valid",
            "validation_only_scope": report["scope"]
            == "training_and_validation_only",
            "nonconfirmatory_config": config["confirmatory"] is False,
            "range_valid_checkpoint_required": config["require_valid_checkpoint"]
            is True,
            "exact_pretrained_backbone": config["backbone"]
            == "mace_mp_exact_pretrained",
            "checkpoint_selection_rule": report["checkpoint_selection"]
            == "lowest_validation_mae_among_finite_range_valid_checkpoints",
            "run_manifest_status_valid": run_manifest["status"] == "valid",
            "run_manifest_checkpoint_hash": run_manifest["checkpoint_sha256"]
            == member["artifact_sha256"],
            "run_manifest_selected_epoch": int(run_manifest["best_epoch"])
            == int(report["best_epoch"]),
        }
        if not all(checks.values()):
            failed = [name for name, passed in checks.items() if not passed]
            raise RuntimeError(f"{run_dir} failed checks: {failed}")

        ids, prediction, target = _load_validation_member(member)
        if prediction.shape != (len(ids), len(C.SOLVENTS), C.N_STATES):
            raise RuntimeError(f"unexpected validation shape in {run_dir}")
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"duplicate validation molecule ID in {run_dir}")
        if not np.isfinite(prediction).all():
            raise RuntimeError(f"nonfinite selected validation output in {run_dir}")
        if np.any(prediction <= 0.0) or np.any(prediction > 15.0):
            raise RuntimeError(f"selected validation output outside (0, 15] in {run_dir}")
        if reference_ids is None:
            reference_ids = ids
            reference_target = target
        elif not np.array_equal(ids, reference_ids) or not np.array_equal(
            target, reference_target, equal_nan=True
        ):
            raise RuntimeError("validation IDs or targets differ between seeds")

        measured_mae = M.joint_molecule_energy_mae(prediction, target)
        reported_mae = float(report["final_validation"]["joint_molecule_mae_eV"])
        if not np.isclose(measured_mae, reported_mae, atol=1e-7):
            raise RuntimeError(f"validation MAE mismatch in {run_dir}")
        vovzov_index = np.flatnonzero(ids == VOVZOV_ID)
        if len(vovzov_index) != 1:
            raise RuntimeError(f"{VOVZOV_ID} is missing or duplicated in validation")
        vovzov_prediction = prediction[vovzov_index[0]]
        fingerprints.add(member["data_fingerprint_sha256"])
        predictions.append(prediction)
        rows.append(
            {
                "seed": member["seed"],
                "status": "valid",
                "selected_epoch": int(report["best_epoch"]),
                "validation_joint_molecule_mae_eV": measured_mae,
                "validation_prediction_min_eV": float(prediction.min()),
                "validation_prediction_max_eV": float(prediction.max()),
                "vovzov_prediction_min_eV": float(vovzov_prediction.min()),
                "vovzov_prediction_max_eV": float(vovzov_prediction.max()),
                "vovzov_passes_range_rule": bool(
                    np.all((vovzov_prediction > 0.0) & (vovzov_prediction <= 15.0))
                ),
                "checkpoint_sha256": member["artifact_sha256"],
                "report_sha256": member["report_sha256"],
                "run_manifest_sha256": sha256_file(run_dir / "run_manifest.json"),
                "validation_predictions_sha256": member[
                    "validation_predictions_sha256"
                ],
                "config_sha256": member["config_sha256"],
                "checks": checks,
            }
        )

    if len(fingerprints) != 1:
        raise RuntimeError("follow-up seeds used different data fingerprints")
    ensemble_prediction = np.mean(predictions, axis=0)
    result = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "post_confirmatory_training_and_validation_only",
        "test_information_used_for_run_audit": False,
        "model_id": MODEL_ID,
        "fixed_seeds": list(FROZEN_SEEDS),
        "valid_seed_count": len(rows),
        "all_fixed_seeds_valid": len(rows) == len(FROZEN_SEEDS),
        "data_fingerprint_sha256": next(iter(fingerprints)),
        "n_validation_molecules": int(len(reference_ids)),
        "validation_ensemble_joint_molecule_mae_eV": (
            M.joint_molecule_energy_mae(ensemble_prediction, reference_target)
        ),
        "all_vovzov_predictions_pass_range_rule": all(
            row["vovzov_passes_range_rule"] for row in rows
        ),
        "members": rows,
    }
    _write_new_json(output_path, result)
    print(f"[followup-audit] {len(rows)} valid fixed seeds -> {output_path}")
    return result


def audit_followup_selected_outputs(
    runs_root: Path,
    development_table_path: Path,
    development_split_path: Path,
    data_fingerprint_path: Path,
    output_path: Path,
) -> dict:
    """Reproduce and constrain every selected-checkpoint validation output."""
    fingerprint = json.loads(data_fingerprint_path.read_text())
    if sha256_file(development_table_path) != fingerprint["development_table_sha256"]:
        raise RuntimeError("development table hash mismatch")
    if sha256_file(development_split_path) != fingerprint["development_split_sha256"]:
        raise RuntimeError("development split hash mismatch")
    split = json.loads(development_split_path.read_text())
    if "test" in split:
        raise RuntimeError("development split unexpectedly contains test IDs")
    cleaned = pd.read_parquet(development_table_path)
    if set(cleaned["id"]) != set(split["train"]) | set(split["val"]):
        raise RuntimeError("development table IDs do not match development split")

    members = _members(runs_root)
    arrays = _predict_neural(
        members,
        cleaned,
        split["val"],
        object_sha256(fingerprint),
        dataset_tag="followup_selected_validation_full_output",
    )
    _validate_prediction_arrays(arrays, MODEL_ID, len(members), len(split["val"]))
    _assert_neural_constraints(arrays, MODEL_ID)

    reproduction = []
    for member_index, member in enumerate(members):
        stored_ids, stored_energy, _ = _load_validation_member(member)
        if not np.array_equal(stored_ids, np.asarray(split["val"], dtype=str)):
            raise RuntimeError("stored validation IDs are misaligned")
        difference = np.abs(arrays["energy_prediction"][member_index] - stored_energy)
        maximum = float(difference.max())
        if not np.allclose(
            arrays["energy_prediction"][member_index],
            stored_energy,
            rtol=1e-5,
            atol=1e-5,
        ):
            raise RuntimeError(
                f"seed {member['seed']} does not reproduce; max difference={maximum}"
            )
        reproduction.append(
            {
                "seed": member["seed"],
                "checkpoint_sha256": member["artifact_sha256"],
                "stored_validation_predictions_sha256": member[
                    "validation_predictions_sha256"
                ],
                "max_abs_energy_reproduction_difference_eV": maximum,
            }
        )

    result = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "post_confirmatory_selected_checkpoint_validation_outputs_only",
        "test_information_used": False,
        "model_id": MODEL_ID,
        "valid_seeds": list(FROZEN_SEEDS),
        "n_validation_molecules": len(split["val"]),
        "data_fingerprint_sha256": object_sha256(fingerprint),
        "checks": {
            "all_prediction_shapes_exact": True,
            "all_predictions_finite": True,
            "all_probabilities_in_unit_interval": True,
            "all_state_energies_in_selected_checkpoint_interval": True,
            "all_regional_peak_energies_in_region": True,
            "all_nonnegative_heads_nonnegative": True,
            "stored_energy_predictions_reproduced": True,
        },
        "members": reproduction,
    }
    _write_new_json(output_path, result)
    print(f"[followup-output-audit] {len(members)} valid members -> {output_path}")
    return result


def freeze_followup_ensemble(
    runs_root: Path,
    run_audit_path: Path,
    selected_output_audit_path: Path,
    output_path: Path,
) -> dict:
    """Freeze all five valid seeds and validation-only variance calibration."""
    if git_is_dirty(C.REPO_ROOT):
        raise RuntimeError("follow-up ensemble freeze requires a clean Git worktree")
    run_audit = json.loads(run_audit_path.read_text())
    output_audit = json.loads(selected_output_audit_path.read_text())
    if (
        run_audit["model_id"] != MODEL_ID
        or run_audit["fixed_seeds"] != list(FROZEN_SEEDS)
        or run_audit["valid_seed_count"] != len(FROZEN_SEEDS)
        or not run_audit["all_fixed_seeds_valid"]
        or not run_audit["all_vovzov_predictions_pass_range_rule"]
    ):
        raise RuntimeError("run audit does not establish a valid five-seed ensemble")
    if (
        output_audit["model_id"] != MODEL_ID
        or output_audit["valid_seeds"] != list(FROZEN_SEEDS)
        or not all(output_audit["checks"].values())
    ):
        raise RuntimeError("selected-output audit is incomplete or invalid")

    members = _members(runs_root)
    fingerprints = {member["data_fingerprint_sha256"] for member in members}
    if len(fingerprints) != 1:
        raise RuntimeError("follow-up members used different data fingerprints")
    original_unlock = json.loads(ORIGINAL_UNLOCK_PATH.read_text())
    model_entry = {
        "members": members,
        "valid_seeds": list(FROZEN_SEEDS),
        "aggregation": "arithmetic_mean_of_all_valid_fixed_seeds",
        "technical_ensemble_complete": True,
        "confirmatory_eligible": False,
        "reporting_status": "post_confirmatory_exploratory_only",
        "validation_calibration": _validation_calibration(members),
    }
    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(C.REPO_ROOT),
        "status": "post_confirmatory_exploratory_stability_followup",
        "model_id": MODEL_ID,
        "fixed_seeds": list(FROZEN_SEEDS),
        "model": model_entry,
        "data_fingerprint_sha256": next(iter(fingerprints)),
        "followup_protocol_sha256": sha256_file(PROTOCOL_PATH),
        "walltime_amendment_sha256": sha256_file(AMENDMENT_PATH),
        "run_audit_sha256": sha256_file(run_audit_path),
        "selected_output_audit_sha256": sha256_file(selected_output_audit_path),
        "test_information_used_for_training": False,
        "test_information_used_for_checkpoint_selection": False,
        "test_information_used_for_seed_membership": False,
        "original_v2_test_was_already_unlocked": True,
        "original_v2_unlock_utc": original_unlock["unlocked_utc"],
        "original_v2_unlock_record_sha256": sha256_file(ORIGINAL_UNLOCK_PATH),
    }
    manifest["content_sha256"] = object_sha256(manifest)
    _write_new_json(output_path, manifest)
    print(f"[followup-freeze] five-seed ensemble -> {output_path}")
    return manifest


def create_followup_evaluation_record(
    ensemble_manifest_path: Path,
    data_fingerprint_path: Path,
    locked_ids_path: Path,
    output_path: Path,
) -> dict:
    """Authorize one exploratory follow-up evaluation after validation freeze."""
    if git_is_dirty(C.REPO_ROOT):
        raise RuntimeError("evaluation authorization requires a clean Git worktree")
    manifest = json.loads(ensemble_manifest_path.read_text())
    fingerprint = json.loads(data_fingerprint_path.read_text())
    locked = json.loads(locked_ids_path.read_text())
    original_unlock = json.loads(ORIGINAL_UNLOCK_PATH.read_text())
    if manifest["model_id"] != MODEL_ID:
        raise RuntimeError("follow-up manifest model identity mismatch")
    if manifest["model"]["valid_seeds"] != list(FROZEN_SEEDS):
        raise RuntimeError("follow-up manifest seed membership mismatch")
    if manifest["data_fingerprint_sha256"] != object_sha256(fingerprint):
        raise RuntimeError("follow-up manifest/data fingerprint mismatch")
    if fingerprint["locked_test_ids_sha256"] != sha256_file(locked_ids_path):
        raise RuntimeError("locked test ID hash mismatch")
    if original_unlock["locked_test_ids_sha256"] != sha256_file(locked_ids_path):
        raise RuntimeError("follow-up test IDs differ from the original revised test IDs")

    record = {
        "schema_version": 1,
        "authorized_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_before_authorization_record": git_commit(C.REPO_ROOT),
        "status": "post_confirmatory_exploratory_evaluation_authorized",
        "model_id": MODEL_ID,
        "ensemble_manifest_sha256": sha256_file(ensemble_manifest_path),
        "ensemble_manifest_content_sha256": manifest["content_sha256"],
        "data_fingerprint_sha256": object_sha256(fingerprint),
        "locked_test_ids_sha256": sha256_file(locked_ids_path),
        "n_test_molecules": int(locked["size"]),
        "followup_protocol_sha256": sha256_file(PROTOCOL_PATH),
        "original_v2_test_was_already_unlocked": True,
        "original_v2_unlock_utc": original_unlock["unlocked_utc"],
        "original_v2_unlock_record_sha256": sha256_file(ORIGINAL_UNLOCK_PATH),
        "selection_completed_before_this_record": True,
        "test_information_used_for_ensemble_selection": False,
        "authorized_scope": (
            "one post-confirmatory exploratory prediction and metric pass for "
            "the frozen five-seed MACE-MP-0 stability ensemble"
        ),
    }
    _write_new_json(output_path, record)
    print(f"[followup-authorize] exploratory test evaluation -> {output_path}")
    return record


def _verify_followup_evaluation_inputs(
    ensemble_manifest_path: Path,
    authorization_path: Path,
    data_fingerprint_path: Path,
    locked_ids_path: Path,
    cleaned_table_path: Path,
) -> tuple[dict, dict, list[str], pd.DataFrame]:
    if git_is_dirty(C.REPO_ROOT):
        raise RuntimeError("follow-up prediction requires a clean Git worktree")
    manifest = json.loads(ensemble_manifest_path.read_text())
    authorization = json.loads(authorization_path.read_text())
    fingerprint = json.loads(data_fingerprint_path.read_text())
    locked = json.loads(locked_ids_path.read_text())
    if sha256_file(ensemble_manifest_path) != authorization[
        "ensemble_manifest_sha256"
    ]:
        raise RuntimeError("follow-up manifest changed after evaluation authorization")
    if manifest["content_sha256"] != authorization[
        "ensemble_manifest_content_sha256"
    ]:
        raise RuntimeError("follow-up manifest content hash mismatch")
    if object_sha256(fingerprint) != authorization["data_fingerprint_sha256"]:
        raise RuntimeError("data fingerprint changed after evaluation authorization")
    if sha256_file(locked_ids_path) != authorization["locked_test_ids_sha256"]:
        raise RuntimeError("test IDs changed after evaluation authorization")
    if sha256_file(cleaned_table_path) != fingerprint["cleaned_table_sha256"]:
        raise RuntimeError("cleaned table hash mismatch")
    test_ids = locked["test"]
    if len(test_ids) != locked["size"] or len(set(test_ids)) != len(test_ids):
        raise RuntimeError("test IDs are malformed")
    return manifest, fingerprint, test_ids, pd.read_parquet(cleaned_table_path)


def predict_followup_test(
    ensemble_manifest_path: Path,
    authorization_path: Path,
    data_fingerprint_path: Path,
    locked_ids_path: Path,
    cleaned_table_path: Path,
    output_dir: Path,
) -> dict:
    """Generate one post-confirmatory follow-up prediction archive."""
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / f"{MODEL_ID}.npz"
    metadata_path = output_dir / f"{MODEL_ID}.metadata.json"
    if prediction_path.exists() or metadata_path.exists():
        raise RuntimeError("follow-up test prediction already exists")
    manifest, fingerprint, test_ids, cleaned = _verify_followup_evaluation_inputs(
        ensemble_manifest_path,
        authorization_path,
        data_fingerprint_path,
        locked_ids_path,
        cleaned_table_path,
    )
    members = manifest["model"]["members"]
    if [member["seed"] for member in members] != list(FROZEN_SEEDS):
        raise RuntimeError("prediction membership differs from frozen membership")
    arrays = _predict_neural(
        members,
        cleaned,
        test_ids,
        object_sha256(fingerprint),
        dataset_tag="postconfirmatory_followup_test",
    )
    _validate_prediction_arrays(arrays, MODEL_ID, len(members), len(test_ids))
    np.savez_compressed(
        prediction_path,
        molecule_ids=np.asarray(test_ids, dtype=str),
        member_seeds=np.asarray(FROZEN_SEEDS),
        **arrays,
    )
    metadata = {
        "schema_version": 1,
        "model_id": MODEL_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(C.REPO_ROOT),
        "status": "post_confirmatory_exploratory_prediction_only",
        "ensemble_manifest_sha256": sha256_file(ensemble_manifest_path),
        "authorization_record_sha256": sha256_file(authorization_path),
        "prediction_sha256": sha256_file(prediction_path),
        "n_members": len(members),
        "member_seeds": list(FROZEN_SEEDS),
        "metrics_computed": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"[followup-predict] five-seed predictions saved -> {prediction_path}")
    return metadata


def summarize_followup_test(
    prediction_dir: Path,
    ensemble_manifest_path: Path,
    authorization_path: Path,
    output_dir: Path,
) -> dict:
    """Compute descriptive exploratory metrics for the frozen follow-up ensemble."""
    ledger_path = output_dir / "evaluation_ledger.json"
    if ledger_path.exists():
        raise RuntimeError("follow-up test metrics have already been summarized")
    manifest = json.loads(ensemble_manifest_path.read_text())
    authorization = json.loads(authorization_path.read_text())
    prediction_path = prediction_dir / f"{MODEL_ID}.npz"
    metadata_path = prediction_dir / f"{MODEL_ID}.metadata.json"
    metadata = json.loads(metadata_path.read_text())
    manifest_hash = sha256_file(ensemble_manifest_path)
    authorization_hash = sha256_file(authorization_path)
    if authorization["ensemble_manifest_sha256"] != manifest_hash:
        raise RuntimeError("authorization/manifest mismatch")
    if metadata["ensemble_manifest_sha256"] != manifest_hash:
        raise RuntimeError("prediction/manifest mismatch")
    if metadata["authorization_record_sha256"] != authorization_hash:
        raise RuntimeError("prediction/authorization mismatch")
    if sha256_file(prediction_path) != metadata["prediction_sha256"]:
        raise RuntimeError("prediction archive hash mismatch")
    if metadata["metrics_computed"] is not False:
        raise RuntimeError("prediction metadata contains premature metrics")

    with np.load(prediction_path, allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    ids = values["molecule_ids"].astype(str)
    if values["member_seeds"].tolist() != list(FROZEN_SEEDS):
        raise RuntimeError("prediction archive seed membership mismatch")
    _validate_prediction_arrays(values, MODEL_ID, len(FROZEN_SEEDS), len(ids))
    ensemble_energy = values["energy_prediction"].mean(axis=0)
    energy = _energy_summary(ensemble_energy, values["energy_target"])
    member_ranges = []
    for index, seed in enumerate(FROZEN_SEEDS):
        member_prediction = values["energy_prediction"][index]
        outside = (member_prediction <= 0.0) | (member_prediction > 15.0)
        member_ranges.append(
            {
                "seed": seed,
                "test_prediction_min_eV": float(member_prediction.min()),
                "test_prediction_max_eV": float(member_prediction.max()),
                "n_test_predictions_outside_validation_range_rule": int(
                    outside.sum()
                ),
            }
        )
    results = {
        "schema_version": 1,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "post_confirmatory_exploratory_result",
        "model_id": MODEL_ID,
        "original_v2_confirmatory_results_unchanged": True,
        "n_test_molecules": len(ids),
        "n_fixed_seed_members": len(FROZEN_SEEDS),
        "energy": energy,
        "uncertainty": _uncertainty_summary(
            values["energy_prediction"],
            values["energy_target"],
            manifest["model"]["validation_calibration"][
                "epistemic_variance_scale"
            ],
        ),
        "secondary": _neural_secondary(values),
        "test_prediction_range_audit": member_ranges,
        "interpretation_rule": (
            "descriptive post-confirmatory result; it cannot replace or revise "
            "the original revised confirmatory comparison"
        ),
    }
    results = _json_safe(results)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "test_results.json"
    results_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    per_molecule = pd.DataFrame(
        {
            "id": ids,
            "joint_energy_mae_eV": M.molecule_energy_errors(
                ensemble_energy, values["energy_target"]
            ),
        }
    )
    per_molecule_path = output_dir / "test_per_molecule_errors.csv"
    per_molecule.to_csv(per_molecule_path, index=False)
    ledger = {
        "schema_version": 1,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(C.REPO_ROOT),
        "status": "post_confirmatory_exploratory_evaluation_complete",
        "model_id": MODEL_ID,
        "ensemble_manifest_sha256": manifest_hash,
        "authorization_record_sha256": authorization_hash,
        "prediction_sha256": sha256_file(prediction_path),
        "prediction_metadata_sha256": sha256_file(metadata_path),
        "results_sha256": sha256_file(results_path),
        "per_molecule_errors_sha256": sha256_file(per_molecule_path),
        "n_test_molecules": len(ids),
        "member_seeds": list(FROZEN_SEEDS),
        "evaluation_number_for_this_followup": 1,
        "original_v2_confirmatory_results_unchanged": True,
    }
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    print(f"[followup-summary] exploratory metrics -> {results_path}")
    return results


def audit_followup_release(
    prediction_dir: Path,
    results_dir: Path,
    ensemble_manifest_path: Path,
    authorization_path: Path,
    output_path: Path,
) -> dict:
    """Recompute primary quantities and verify every follow-up release hash."""
    manifest = json.loads(ensemble_manifest_path.read_text())
    authorization = json.loads(authorization_path.read_text())
    ledger = json.loads((results_dir / "evaluation_ledger.json").read_text())
    results = json.loads((results_dir / "test_results.json").read_text())
    prediction_path = prediction_dir / f"{MODEL_ID}.npz"
    metadata_path = prediction_dir / f"{MODEL_ID}.metadata.json"
    metadata = json.loads(metadata_path.read_text())
    checks = {
        "manifest_hash": sha256_file(ensemble_manifest_path)
        == authorization["ensemble_manifest_sha256"]
        == ledger["ensemble_manifest_sha256"],
        "authorization_hash": sha256_file(authorization_path)
        == metadata["authorization_record_sha256"]
        == ledger["authorization_record_sha256"],
        "prediction_hash": sha256_file(prediction_path)
        == metadata["prediction_sha256"]
        == ledger["prediction_sha256"],
        "prediction_metadata_hash": sha256_file(metadata_path)
        == ledger["prediction_metadata_sha256"],
        "results_hash": sha256_file(results_dir / "test_results.json")
        == ledger["results_sha256"],
        "per_molecule_hash": sha256_file(
            results_dir / "test_per_molecule_errors.csv"
        )
        == ledger["per_molecule_errors_sha256"],
        "exact_fixed_seeds": metadata["member_seeds"]
        == ledger["member_seeds"]
        == list(FROZEN_SEEDS),
        "original_v2_unchanged": results[
            "original_v2_confirmatory_results_unchanged"
        ]
        is True,
    }
    with np.load(prediction_path, allow_pickle=False) as archive:
        ids = archive["molecule_ids"].astype(str)
        member_energy = archive["energy_prediction"]
        target = archive["energy_target"]
    direct_mae = M.joint_molecule_energy_mae(member_energy.mean(axis=0), target)
    checks["prediction_shape"] = member_energy.shape == (
        len(FROZEN_SEEDS),
        len(ids),
        len(C.SOLVENTS),
        C.N_STATES,
    )
    checks["finite_predictions"] = bool(np.isfinite(member_energy).all())
    checks["direct_primary_mae"] = (
        direct_mae == results["energy"]["primary_joint_molecule_mae_eV"]
    )
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"follow-up release audit failed: {failed}")
    audit = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "verified",
        "model_id": MODEL_ID,
        "checks": checks,
        "checks_passed": len(checks),
        "direct_primary_joint_molecule_mae_eV": direct_mae,
        "manifest_content_sha256": manifest["content_sha256"],
        "release_artifact_sha256": {
            "ensemble_manifest": sha256_file(ensemble_manifest_path),
            "authorization_record": sha256_file(authorization_path),
            "prediction": sha256_file(prediction_path),
            "prediction_metadata": sha256_file(metadata_path),
            "test_results": sha256_file(results_dir / "test_results.json"),
            "test_per_molecule_errors": sha256_file(
                results_dir / "test_per_molecule_errors.csv"
            ),
            "evaluation_ledger": sha256_file(results_dir / "evaluation_ledger.json"),
        },
    }
    _write_new_json(output_path, audit)
    print(f"[followup-release-audit] {len(checks)} checks passed -> {output_path}")
    return audit
