"""Freeze audited architecture members and evaluate saved validation outputs."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

import numpy as np

from revision.audit_neural_validation import check_arrays
from revision.audit_xtb_ensemble import close, validate_raw_reference
from revision.descriptor_baselines import target_arrays
from revision.evaluation import evaluate_arrays, finite_json, state_metrics
from revision.freeze_descriptor_ensembles import energy_calibration, verify_snapshot
from revision.freeze_xtb_ensemble import combine_members
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.metrics import spectrum_metrics

PROTOCOL = "revision/protocol_architecture.json"
PROTOCOL_SHA = "89ff0b316d0b5d7ab5d67ae58dfc4d485f8dd8614ab89d9e6cdadad0e7c0de26"
TRAIN_EXECUTION = "architecture_training_20261014"
TRAIN_SOURCE = "9d68c2f5eb84161c0dab6fa8066acb343e8bdb6d395d11871708d1bc06024412"
AUDIT_EXECUTION = "architecture_validation_20261014"
AUDIT_SOURCE = "c5b18443097469f59b12ce6d5c9266749950903229e74ec0d7124224fb4e0cfb"
ARTIFACTS = ("best.pt", "report.json", "run_manifest.json", "revision_initialization.json", "validation_energy_predictions.npz")


def load_context(root, condition):
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or sha256_file(root / PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("Isolated project and unchanged architecture protocol required")
    protocol = json.loads((root / PROTOCOL).read_text())
    candidate = next((r for r in protocol["conditions"] if r["condition"]["name"] == condition), None)
    if candidate is None or protocol["test_inference_authorized"] or protocol["scope"] != "training_validation_only":
        raise ValueError("Unknown condition or wrong scope")
    for name, source in ((TRAIN_EXECUTION, TRAIN_SOURCE), (AUDIT_EXECUTION, AUDIT_SOURCE)):
        verify_snapshot(root, name, source)
    # Verify that the inputs are the same files used to define this calculation.
    for relative, digest in protocol["input_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Frozen architecture input changed")
    table, split = load_development(root)
    if ({p: object_sha256(split[p]) for p in ("train", "val")} != protocol["ids_sha256"]
            or {p: len(split[p]) for p in ("train", "val")} != protocol["counts"]):
        raise ValueError("Development partition changed")
    return protocol, candidate, table, split


def check_receipts(native, local, protocol, candidate, seed, native_hash, prediction_hash, script_hash, audit_commit):
    common = {"scope": "validation_only", "condition": candidate["condition"]["name"], "seed": seed,
              "test_data_used": False, "test_inference_authorized": False, "state_count": 30,
              "validation_molecules": protocol["counts"]["val"], "ids_sha256": protocol["ids_sha256"],
              "capacity": candidate["capacity"], "all_head_inference_complete": True,
              "protocol_sha256": PROTOCOL_SHA, "training_source_manifest_sha256": TRAIN_SOURCE,
              "prediction_sha256": prediction_hash, "audit_script_sha256": script_hash}
    for record in (native, local):
        if any(record.get(k) != v for k, v in common.items()):
            raise ValueError("Wrong member identity, protocol, source or scope")
        if set(record["artifact_sha256"]) != set(ARTIFACTS):
            raise ValueError("Incomplete selected-checkpoint artifact binding")
    if (native["status"] != "passed_native_all_head_export" or not native["cache_hashes_reverified"]
            or native["audit_execution_sha256"] != AUDIT_SOURCE or native["audit_runtime"]["git_dirty"]
            or native["audit_runtime"]["git_commit"] != audit_commit):
        raise ValueError("Native checkpoint/cache audit invalid")
    if local["status"] != "passed_independent_all_head_audit" or local["native_receipt_sha256"] != native_hash:
        raise ValueError("Independent all-head audit missing or changed")
    for key in ("artifact_sha256", "best_epoch", "epochs_completed", "readiness_sha256", "cache_audit",
                "runtime", "energy_logf_native_replay_max_difference"):
        if native[key] != local[key]:
            raise ValueError("Native/local member provenance differs: " + key)
    close(local["metrics"], native["metrics"])
    close(local["families"], native["families"])


def canonical_raw_target(log_target):
    if log_target.dtype != np.float32 or not np.isfinite(log_target).all() or np.any(log_target < 0):
        raise ValueError("Finite nonnegative stored float32 log-f targets required")
    raw = np.array([math.expm1(float(x)) for x in log_target.ravel()], dtype=np.float32).reshape(log_target.shape)
    validate_raw_reference(log_target, raw)
    return raw


def ensemble_metrics(arrays, scale, raw_reference):
    validate_raw_reference(arrays["logf_target"], raw_reference)
    metrics = evaluate_arrays(arrays, scale)
    for s, solvent in enumerate(C.SOLVENTS):
        block = metrics["solvents"][solvent]
        uncertainty = block["uncertainty"]
        uncertainty["own_validation_scaled"] = uncertainty.pop("original_validation_scaled")
        # Undo the log(1 + x) transform before working in the original units.
        f_pred = np.expm1(arrays["logf_prediction"].mean(0)[:, s])
        block["raw_f_by_state"] = state_metrics(raw_reference[:, s], f_pred)
        metrics["secondary_legacy_definitions"]["solvents"][solvent]["spectrum"] = spectrum_metrics(
            arrays["energy_prediction"].mean(0)[:, s], f_pred, arrays["energy_target"][:, s], raw_reference[:, s])
    return finite_json(metrics)


def load_members(root, condition, protocol, candidate, table, split, bind):
    audit_source = root / "revision/executions" / AUDIT_EXECUTION
    script_hash = sha256_file(audit_source / "revision/audit_architecture_training.py")
    audit_commit = git_commit(audit_source)
    members, records = [], []
    for seed in protocol["seeds"]:
        name = f"{condition}_seed{seed}"
        folder = root / "revision/results/architecture_validation" / name
        local_path = root / "revision/results/architecture_local_audit" / (name + ".json")
        native_path, prediction_path = folder / "audit.json", folder / "predictions.npz"
        native, local = (json.loads(path.read_text()) for path in (native_path, local_path))
        check_receipts(native, local, protocol, candidate, seed, bind(native_path), bind(prediction_path), script_hash, audit_commit)
        bind(local_path)
        run_folder = root / "revision/results/architecture_training" / name
        for filename, digest in local["artifact_sha256"].items():
            if bind(run_folder / filename) != digest:
                raise ValueError("Previously audited artifact changed")
        if bind(root / "revision/results/architecture_training_readiness.json") != local["readiness_sha256"]:
            raise ValueError("Training readiness binding changed")
        kind = local["cache_audit"]["kind"]
        if bind(root / "revision/results/architecture_cache_audit" / f"{kind}.json") != local["cache_audit"]["receipt_sha256"]:
            raise ValueError("Native cache audit binding changed")
        with np.load(prediction_path, allow_pickle=False) as data:
            close(finite_json(check_arrays(data, table, split["val"])), local["families"])
            if np.any((data["energy_prediction"] <= 0) | (data["energy_prediction"] > 15)):
                raise ValueError("Energy violates frozen numerical validity bounds")
            members.append({"seed": seed, "arrays": {k: data[k].copy() for k in data.files}})
        records.append({"seed": seed, "best_epoch": local["best_epoch"], "epochs_completed": local["epochs_completed"],
                        "run_directory": str(run_folder.relative_to(root)), "validation_prediction": str(prediction_path.relative_to(root)),
                        "artifact_sha256": local["artifact_sha256"], "validation_metrics": local["metrics"],
                        "training_epoch_seconds": local["training_epoch_seconds"], "runtime": local["runtime"]})
    # The existing helper checks the shared all-head neural schema, not a specific encoder.
    return combine_members(members, protocol["seeds"], split["val"]), records


def main(args):
    root = args.project_root.resolve()
    protocol, candidate, table, split = load_context(root, args.condition)
    out = root / f"revision/protocol_architecture_ensemble_{args.condition}.json"
    reference_path = root / f"revision/results/architecture_ensemble_{args.condition}_raw_f_reference.npz"
    if out.exists() or reference_path.exists():
        raise ValueError("Refusing to replace ensemble or transformed-target evidence")
    source = C.REPO_ROOT / "source_manifest.json"
    verify_snapshot(root, C.REPO_ROOT.name, sha256_file(source))
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if git_is_dirty(C.REPO_ROOT) or sha256_file(C.REPO_ROOT / PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("Clean frozen ensemble execution required")
    files = {}

    def bind(path):
        path = path.resolve()
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if not path.is_relative_to(root):
            raise ValueError("Evidence outside V3")
        digest = sha256_file(path)
        files[str(path.relative_to(root))] = digest
        return digest

    arrays, members = load_members(root, args.condition, protocol, candidate, table, split, bind)
    energy, mask = target_arrays(table.loc[split["val"]], "energy")
    calibration = energy_calibration(arrays["energy_prediction"], energy, mask)
    raw_reference = canonical_raw_target(arrays["logf_target"])
    metrics = ensemble_metrics(arrays, calibration["epistemic_variance_scale"], raw_reference)
    for relative in (PROTOCOL, *protocol["input_sha256"]):
        bind(root / relative)
    readiness = json.loads((root / "revision/results/architecture_training_readiness.json").read_text())
    for relative, digest in readiness["verified_receipt_and_source_records_sha256"].items():
        if bind(root / relative) != digest:
            raise ValueError("Readiness input changed")
    np.savez_compressed(reference_path, logf_target=arrays["logf_target"], raw_f_target=raw_reference)
    bind(reference_path)
    result = {"status": "frozen_validation_ensemble", "created_utc": datetime.now(timezone.utc).isoformat(),
              "condition": args.condition, "model": candidate["condition"]["model"], "architecture": candidate,
              "fixed_seeds": protocol["seeds"], "members": members, "scope": "Original development training and validation only",
              "test_data_used": False, "test_inference_authorized": False, "held_domain_inference_authorized": False,
              "historical_test_exposure": True, "state_count": 30, "solvents": list(C.SOLVENTS),
              "label_scope": protocol["targets"], "train_ids_sha256": object_sha256(split["train"]),
              "validation_ids_sha256": object_sha256(split["val"]), "energy_uncertainty_calibration": calibration,
              "validation_metrics": metrics, "verified_files_sha256": files, "raw_f_reference": str(reference_path.relative_to(root)),
              "execution": C.REPO_ROOT.name, "source_manifest_sha256": sha256_file(source),
              "script_sha256": sha256_file(Path(__file__)), "runtime": runtime_manifest(C.REPO_ROOT),
              "aggregation": "All five fixed members, arithmetic mean of predictions/probabilities; expm1 after mean logf, CT argmax and band threshold0.5 after averaging. No favorable-seed exclusion.",
              "precision": "Float64 means and population variances. Metrics use stored float32 targets; energy calibration uses master float64 targets. Raw-f reference is scalar float64 math.expm1 of stored logf, rounded once to float32 and pinned. Original published metrics untouched.",
              "validation_bias": "Checkpoint selection and variance scaling used the same validation molecules; no unbiased test estimate or guarantee of OOD coverage.",
              "comparison_limits": protocol["comparisons"], "limitations": protocol["limitations"]}
    result = finite_json(result)
    result["content_sha256"] = object_sha256(result)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "condition": args.condition, "members": len(members),
                      "variance_scale": calibration["epistemic_variance_scale"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--condition", required=True)
    main(parser.parse_args())
