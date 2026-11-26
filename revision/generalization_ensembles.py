"""Freeze five audited inner-validation members without opening held domains."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from revision.audit_generalization_training import ARTIFACTS, check_inner_arrays
from revision.audit_xtb_ensemble import close
from revision.descriptor_baselines import target_arrays
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import energy_calibration, verify_snapshot
from revision.freeze_xtb_ensemble import combine_members
from revision.generalization_inputs import PROTOCOL_HASH, load_inner, load_protocol, write_json
from revision.predict_geometry import PREDICTION_HEADS
from revision.train_generalization import training_gate
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, object_sha256, runtime_manifest, sha256_file

PROTOCOL = "revision/protocol_generalization.json"
TRAIN_EXECUTION = "generalization_training_20261014"
TRAIN_SOURCE = "771a6231befbf24919a4af20869cf7d280944aea9b0dfdaba6086004eb75d1da"


def context(root, study, condition):
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or sha256_file(root / PROTOCOL) != PROTOCOL_HASH:
        raise ValueError("Isolated V3 and frozen protocol required")
    protocol, _, _ = load_protocol(root)
    if (study not in protocol["studies"] or not protocol["studies"][study]["new_training_required"]
            or condition not in protocol["neural_models"]):
        raise ValueError("Unknown new inner study/model")
    readiness = training_gate(root, require_current_execution=False)
    if readiness["training_execution"] != TRAIN_EXECUTION or readiness["training_source_manifest_sha256"] != TRAIN_SOURCE:
        raise ValueError("Training execution changed")
    verify_snapshot(root, TRAIN_EXECUTION, TRAIN_SOURCE)
    table, split, fingerprint, _ = load_inner(root, study)
    return protocol, readiness, table, split, fingerprint


def check_receipts(native, local, study, condition, seed, split, native_hash, prediction_hash, script_hash, execution_commit):
    common = {"study": study, "condition": condition, "seed": seed,
        "scope": "inner_validation_only", "state_count": 30, "validation_molecules": len(split["val"]),
        "ids_sha256": {p: object_sha256(v) for p, v in split.items()}, "protocol_sha256": PROTOCOL_HASH,
        "training_execution": TRAIN_EXECUTION, "training_source_manifest_sha256": TRAIN_SOURCE,
        "all_head_inference_complete": True, "test_data_used": False, "held_domain_targets_used": False,
        "test_inference_authorized": False, "held_domain_inference_authorized": False,
        "prediction_sha256": prediction_hash, "audit_script_sha256": script_hash}
    for record in (native, local):
        if any(record.get(k) != v for k, v in common.items()) or set(record["artifact_sha256"]) != set(ARTIFACTS):
            raise ValueError("Wrong member scope, identity or artifact binding")
    if (native["status"] != "passed_native_all_head_export" or not native["cache_hashes_reverified"]
            or native["audit_execution"] != TRAIN_EXECUTION or native["audit_execution_sha256"] != TRAIN_SOURCE
            or native["audit_runtime"]["git_dirty"] or native["audit_runtime"]["git_commit"] != execution_commit):
        raise ValueError("Wrong native audit execution")
    if local["status"] != "passed_independent_all_head_audit" or local["native_receipt_sha256"] != native_hash:
        raise ValueError("Missing independent audit")
    for key in ("artifact_sha256", "best_epoch", "epochs_completed", "capacity", "runtime", "cache_audit",
            "readiness_sha256", "label_support_sha256", "training_epoch_seconds", "energy_logf_native_replay_max_difference"):
        if local[key] != native[key]:
            raise ValueError("Changed member record: " + key)
    close(local["families"], native["families"])
    close(local["metrics"], native["metrics"])


def load_members(root, study, condition, protocol, readiness, table, split, bind):
    snapshot = root / "revision/executions" / TRAIN_EXECUTION
    script = sha256_file(snapshot / "revision/audit_generalization_training.py")
    commit = git_commit(snapshot)
    members, records = [], []
    for seed in protocol["seeds"]:
        name = f"{condition}_seed{seed}"
        folder = root / "revision/results/generalization_validation" / study / name
        native_path, pred = folder / "audit.json", folder / "predictions.npz"
        local_path = root / "revision/results/generalization_local_audit" / study / (name + ".json")
        native, local = (json.loads(p.read_text()) for p in (native_path, local_path))
        check_receipts(native, local, study, condition, seed, split, bind(native_path), bind(pred), script, commit)
        bind(local_path)
        run = root / "revision/results/generalization_training" / study / name
        for filename, h in local["artifact_sha256"].items():
            if bind(run / filename) != h:
                raise ValueError("Audited selected artifact changed")
        if (bind(root / "revision/results/generalization_training_readiness.json") != local["readiness_sha256"]
                or bind(root / "revision/data/generalization" / study / "label_support.json") != local["label_support_sha256"]):
            raise ValueError("Readiness/support changed")
        cache = root / "revision/results/generalization_cache_audit" / study / (local["cache_audit"]["kind"] + ".json")
        if bind(cache) != local["cache_audit"]["receipt_sha256"]:
            raise ValueError("Native cache audit changed")
        with np.load(pred, allow_pickle=False) as data:
            close(finite_json(check_inner_arrays(data, table, split)), local["families"])
            members.append({"seed": seed, "arrays": {k: data[k].copy() for k in data.files}})
        records.append({"seed": seed, "best_epoch": local["best_epoch"], "epochs_completed": local["epochs_completed"],
            "training_epoch_seconds": local["training_epoch_seconds"], "runtime": local["runtime"],
            "run_directory": str(run.relative_to(root)), "validation_prediction": str(pred.relative_to(root)),
            "artifact_sha256": local["artifact_sha256"]})
    for relative, h in readiness["verified_files_sha256"].items():
        if bind(root / relative) != h:
            raise ValueError("Readiness evidence changed")
    for name in ("development.parquet", "split.json", "data_fingerprint.json", "preparation.json", "audit.json"):
        bind(root / "revision/data/generalization" / study / name)
    return combine_members(members, protocol["seeds"], split["val"]), records


def aggregate(arrays):
    return {k: v.mean(0, keepdims=True, dtype=np.float64) if k in PREDICTION_HEADS else v.copy()
            for k, v in arrays.items()}


def destination(root, study, condition):
    return root / f"revision/protocol_generalization_ensemble_{study}_{condition}.json"


def main(args):
    root = args.project_root.resolve()
    protocol, readiness, table, split, fingerprint = context(root, args.study, args.condition)
    out = destination(root, args.study, args.condition)
    if out.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("Clean source and no ensemble overwrite required")
    source_hash = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source_hash)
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

    arrays, records = load_members(root, args.study, args.condition, protocol, readiness, table, split, bind)
    target, mask = target_arrays(table.loc[split["val"]], "energy")
    calibration = energy_calibration(arrays["energy_prediction"], target, mask)
    metrics = check_inner_arrays(aggregate(arrays), table, split)
    bind(root / PROTOCOL)
    result = finite_json({"status": "frozen_inner_validation_ensemble", "scope": "inner_validation_only",
        "created_utc": datetime.now(timezone.utc).isoformat(), "study": args.study, "condition": args.condition,
        "protocol_sha256": PROTOCOL_HASH, "fixed_seeds": protocol["seeds"], "members": records,
        "state_count": 30, "solvents": list(C.SOLVENTS), "label_scope": protocol["label_scope"],
        "ids_sha256": {p: object_sha256(v) for p, v in split.items()}, "fingerprint_sha256": object_sha256(fingerprint),
        "energy_uncertainty_calibration": calibration, "family_metrics": metrics,
        "test_data_used": False, "held_domain_targets_used": False, "test_inference_authorized": False,
        "held_domain_inference_authorized": False, "new_model_inference": False, "historical_pool_exposure": True,
        "verified_files_sha256": files, "execution": C.REPO_ROOT.name, "source_manifest_sha256": source_hash,
        "runtime": runtime_manifest(C.REPO_ROOT), "script_sha256": sha256_file(Path(__file__)),
        "aggregation": "All five fixed seeds, float64 arithmetic prediction/probability means; CT argmax and band threshold0.5 after averaging. Population energy variance ddof0 and one scalar fit using only inner validation.",
        "failure_policy": "This freezer requires all five audited members. Missing/failed seeds cannot be replaced or silently omitted; a separately audited failure record is required before implementing the protocol's minimum-four fallback.",
        "mask_policy": "Canonical inner target metrics, exact original per-label masks, training-label support applied by solvent/output. Unsupported computed neural outputs are not scored as learned predictions. State-f scores here are log1p(f) errors; raw-f and spectral analyses require separate bound downstream analysis.",
        "limits": "Inner validation selected checkpoints and variance calibration; neither unbiased held-domain performance nor OOD coverage. No outer results used. All original input-cost, metal-embedding and exact-ligand limitations remain."})
    result["content_sha256"] = object_sha256(result)
    write_json(out, result)
    print(json.dumps({"status": result["status"], "study": args.study, "condition": args.condition,
        "variance_scale": calibration["epistemic_variance_scale"]}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--study", required=True)
    p.add_argument("--condition", required=True)
    main(p.parse_args())
