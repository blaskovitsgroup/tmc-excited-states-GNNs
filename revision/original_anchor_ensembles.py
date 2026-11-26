"""Freeze original graph/hybrid members using audited validation evidence only."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision.audit_neural_validation import check_arrays
from revision.audit_original_selection import MODELS
from revision.descriptor_baselines import target_arrays
from revision.freeze_descriptor_ensembles import energy_calibration, verify_snapshot
from revision.freeze_xtb_ensemble import combine_members
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, sha256_file

EXPORT = "original_anchor_validation_20261016"
EXPORT_SHA = "a196e4e4e202acc27f1024bb33fcbd58a989c64d996c5950c556cf74d358d34e"
PROTOCOL = "revision/protocol_original_anchor_validation.json"
PROTOCOL_SHA = "4fea12e5d34129dd809ee89de2d979d8a541e8fddda4a2ce3987bc89ce843ee5"


def check_receipts(native, local, model, seed, ids_hash, native_hash, prediction_hash, checkpoint_hash):
    common = {"model": model, "seed": seed, "scope": "original_validation_only",
              "protocol_sha256": PROTOCOL_SHA, "source_manifest_sha256": EXPORT_SHA,
              "checkpoint_sha256": checkpoint_hash, "validation_molecules": 7431,
              "state_count": 30, "ids_sha256": ids_hash,
              "test_or_held_domain_data_used": False, "prediction_sha256": prediction_hash}
    for record in (native, local):
        if any(record.get(k) != v for k, v in common.items()):
            raise ValueError("Original member scope/provenance mismatch")
    if (native["status"] != "passed_native_all_head_export" or native["runtime"]["git_dirty"]
            or local["status"] != "passed_independent_local_all_head_audit"
            or local["native_receipt_sha256"] != native_hash):
        raise ValueError("Missing successful native/local audits")
    for key in ("configuration_reconciliation", "saved_energy_metrics", "energy_replay_max_difference"):
        if native[key] != local[key]:
            raise ValueError("Native/local audit disagreement: " + key)


def main(args):
    root = args.project_root.resolve()
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or args.model not in MODELS:
        raise ValueError("Unexpected project or model")
    destination = root / f"revision/protocol_original_ensemble_{args.model}.json"
    if destination.exists():
        raise FileExistsError(destination)
    snapshot = C.REPO_ROOT
    if snapshot.parent != root / "revision/executions" or git_is_dirty(snapshot):
        raise ValueError("Clean isolated execution required")
    source_sha = sha256_file(snapshot / "source_manifest.json")
    verify_snapshot(root, snapshot.name, source_sha)
    verify_snapshot(root, EXPORT, EXPORT_SHA)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / PROTOCOL) != PROTOCOL_SHA or sha256_file(snapshot / PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("Export protocol changed")
    protocol = json.loads((root / PROTOCOL).read_text())
    table, split = load_development(root)
    if {p: object_sha256(split[p]) for p in ("train", "val")} != protocol["ids_sha256"]:
        raise ValueError("Development IDs changed")
    files = {}

    def bind(relative):
        path = root / relative
        files[relative] = sha256_file(path)
        return files[relative]

    for relative, digest in protocol["bound_files_sha256"].items():
        if bind(relative) != digest:
            raise ValueError("Bound original artifact changed")
    bind(PROTOCOL)
    manifest = json.loads((root / "manifests/final_ensemble_manifest.json").read_text())
    members = manifest["models"][args.model]["members"]
    if [m["seed"] for m in members] != protocol["seeds"]:
        raise ValueError("Fixed original seeds changed")
    arrays_by_seed, records = [], []
    for member in members:
        seed = member["seed"]
        folder = f"revision/results/original_anchor_validation/{args.model}_seed{seed}"
        local_path = f"revision/results/original_anchor_local_audit/{args.model}_seed{seed}.json"
        native_path, prediction_path = folder + "/audit.json", folder + "/predictions.npz"
        native_hash, prediction_hash = bind(native_path), bind(prediction_path)
        local_hash = bind(local_path)
        native = json.loads((root / native_path).read_text())
        local = json.loads((root / local_path).read_text())
        check_receipts(native, local, args.model, seed, protocol["ids_sha256"],
                       native_hash, prediction_hash, member["artifact_sha256"])
        with np.load(root / prediction_path, allow_pickle=False) as saved:
            arrays = {k: saved[k].copy() for k in saved.files}
        check_arrays(arrays, table, split["val"])
        arrays_by_seed.append({"seed": seed, "arrays": arrays})
        records.append({"seed": seed, "checkpoint": member["artifact"],
                        "checkpoint_sha256": member["artifact_sha256"],
                        "prediction_path": prediction_path, "prediction_sha256": prediction_hash,
                        "native_receipt_sha256": native_hash, "local_receipt_sha256": local_hash,
                        "configuration_reconciliation": local["configuration_reconciliation"]})
    combined = combine_members(arrays_by_seed, protocol["seeds"], split["val"])
    target, mask = target_arrays(table.loc[split["val"]], "energy")
    calibration = energy_calibration(combined["energy_prediction"], target, mask)
    result = {"status": "frozen_original_validation_ensemble", "model": args.model,
              "scope": "original_validation_only", "fixed_seeds": protocol["seeds"],
              "members": records, "ids_sha256": protocol["ids_sha256"], "state_count": 30,
              "solvents": list(C.SOLVENTS), "aggregation": "arithmetic_mean_all_five_fixed_members",
              "energy_calibration": calibration, "input_sha256": files,
              "source_manifest_sha256": source_sha, "execution": snapshot.name,
              "test_inference_authorized": False, "held_domain_inference_authorized": False,
              "test_data_used": False, "new_model_inference": False,
              "limitations": "Validation-fitted uncertainty scaling is in-sample. Historically examined data are not a fresh holdout. Original and revision training implementations differ; comparisons are descriptive."}
    result["content_sha256"] = object_sha256(result)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.model, calibration["epistemic_variance_scale"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    main(parser.parse_args())
