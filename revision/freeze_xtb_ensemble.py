"""Freeze all five audited xTB members and validation-only variance scaling."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from revision.audit_neural_validation import check_arrays
from revision.audit_xtb_training import audit_run
from revision.descriptor_baselines import target_arrays
from revision.evaluation import evaluate_arrays, finite_json
from revision.freeze_descriptor_ensembles import energy_calibration, verify_snapshot
from revision.predict_geometry import PREDICTION_HEADS
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.locked_eval import _validate_prediction_arrays

AUDIT_EXECUTION = "xtb_validation_20261014"
AUDIT_SOURCE = "ad615722e6b6d6d7ed65f97b6d0b206e3863a9bd6f169a3c6da0d65ef54d4a29"


def combine_members(members, expected_seeds, ids):
    if len(members) != 5 or [m["seed"] for m in members] != expected_seeds or len(set(expected_seeds)) != 5:
        raise ValueError("All five fixed seeds, in protocol order, are required")
    first = members[0]["arrays"]
    combined = {}
    for member in members:
        arrays = member["arrays"]
        _validate_prediction_arrays(arrays, "painn_3d", 1, len(ids))
        # Check the requested molecule IDs against the recorded IDs before using positions to match
        # the rows.
        if arrays["molecule_ids"].tolist() != ids or set(arrays) != set(first):
            raise ValueError("Member IDs/order/schema differ")
        if any(not np.isfinite(arrays[key]).all() for key in PREDICTION_HEADS):
            raise ValueError("Nonfinite member output")
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(arrays["ct_probability"].sum(-1), 1., rtol=1e-6, atol=1e-6)
        for key in first:
            if key not in PREDICTION_HEADS:
                np.testing.assert_equal(arrays[key], first[key])
    for key, values in first.items():
        # Join the pieces in their existing order. The resulting row or column positions follow that
        # order.
        combined[key] = (np.concatenate([m["arrays"][key].astype(np.float64) for m in members], axis=0)
                         if key in PREDICTION_HEADS else values.copy())
    _validate_prediction_arrays(combined, "painn_3d", 5, len(ids))
    return combined


def check_receipts(native, local, run, condition, seed, native_hash, prediction_hash, local_script_hash):
    common = {"condition": condition, "seed": seed, "test_data_used": False, "test_inference_authorized": False}
    for record in (native, local):
        if any(record.get(k) != v for k, v in common.items()):
            raise ValueError("Wrong member identity or evaluation scope")
    if (native["status"] != "passed_native_all_head_export" or not native["all_head_inference_complete"]
            or not native["validation_cache_rebuilt_and_verified"] or native["scope"] != "validation_only"
            or native["artifact_sha256"] != run["artifact_sha256"]
            or native["protocol_sha256"] != run["protocol_sha256"]
            or native["audit_execution_sha256"] != AUDIT_SOURCE
            or native["prediction_sha256"] != prediction_hash):
        raise ValueError("Native receipt does not verify this selected checkpoint")
    if (local["status"] != "passed" or local["scope"] != "selected_checkpoint_validation_all_families"
            or local["native_receipt_sha256"] != native_hash or local["prediction_sha256"] != prediction_hash
            or local["script_sha256"] != local_script_hash or local["state_count"] != 30
            or local["validation_molecules"] != run["validation_molecules"]
            or local["native_replay_max_difference"] != native["energy_logf_native_replay_max_difference"]):
        raise ValueError("Independent receipt is missing or differs from native evidence")


def main(args):
    root = args.project_root.resolve()
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or args.condition not in ("scratch", "fine_tune"):
        raise ValueError("Isolated project and frozen xTB condition required")
    out = root / f"revision/protocol_xtb_ensemble_{args.condition}.json"
    if out.exists():
        raise RuntimeError("Refusing to replace a frozen xTB ensemble")
    source = C.REPO_ROOT / "source_manifest.json"
    verify_snapshot(root, C.REPO_ROOT.name, sha256_file(source))
    if git_is_dirty(C.REPO_ROOT):
        raise ValueError("Clean frozen ensemble implementation required")
    verify_snapshot(root, AUDIT_EXECUTION, AUDIT_SOURCE)
    native_source = root / "revision/executions" / AUDIT_EXECUTION
    protocol_path = root / "revision/protocol_xtb_training.json"
    protocol = json.loads(protocol_path.read_text())
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(protocol_path) != sha256_file(C.REPO_ROOT / "revision/protocol_xtb_training.json"):
        raise ValueError("Training protocol changed")
    files, members, records = {}, [], []

    def bind(path):
        path = path.resolve()
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if not path.is_relative_to(root):
            raise ValueError("Evidence outside isolated revision")
        files[str(path.relative_to(root))] = sha256_file(path)
        return files[str(path.relative_to(root))]

    for seed in protocol["seeds"]:
        run, _, _, table, split, _, _ = audit_run(root, args.condition, seed)
        name = f"{args.condition}_seed{seed}"
        folder = root / "revision/results/xtb_training_validation" / name
        native_path = folder / "audit.json"
        local_path = root / "revision/results/xtb_training_local_all_head_audit" / (name + ".json")
        native, local = (json.loads(p.read_text()) for p in (native_path, local_path))
        prediction = folder / "predictions.npz"
        check_receipts(native, local, run, args.condition, seed, bind(native_path), bind(prediction),
                       sha256_file(C.REPO_ROOT / "revision/audit_neural_validation.py"))
        if (native["audit_runtime"]["git_dirty"]
                or native["audit_runtime"]["git_commit"] != git_commit(native_source)
                or native["audit_script_sha256"] != sha256_file(native_source / "revision/audit_xtb_training.py")):
            raise ValueError("Wrong native audit source/runtime")
        bind(local_path)
        for filename, digest in run["artifact_sha256"].items():
            if bind(root / "revision/results/xtb_training" / name / filename) != digest:
                raise ValueError("Member artifact changed during freeze")
        initialization = json.loads((root / "revision/results/xtb_training" / name / "revision_initialization.json").read_text())
        if args.condition == "fine_tune":
            checkpoint = root / "outputs/runs" / f"painn_3d_seed{seed}" / "best.pt"
            if bind(checkpoint) != initialization["initial_checkpoint_sha256"]:
                raise ValueError("Fine-tuning source checkpoint changed")
        elif initialization["initial_checkpoint"] is not None or initialization["initial_checkpoint_sha256"] is not None:
            raise ValueError("Scratch member used a pretrained checkpoint")
        with np.load(prediction, allow_pickle=False) as saved:
            rows = check_arrays(saved, table, split["val"])
            if finite_json(rows) != local["families"]:
                raise ValueError("Independent all-family scores changed")
            members.append({"seed": seed, "arrays": {k: saved[k].copy() for k in saved.files}})
        records.append({"seed": seed, "best_epoch": run["best_epoch"], "epochs_completed": run["epochs_completed"],
                        "run_directory": f"revision/results/xtb_training/{name}",
                        "validation_prediction": str(prediction.relative_to(root)),
                        "artifact_sha256": run["artifact_sha256"], "validation_metrics": run["metrics"],
                        "training_epoch_seconds": run["training_epoch_seconds"], "runtime": run["runtime"]})
    arrays = combine_members(members, protocol["seeds"], split["val"])
    y, mask = target_arrays(table.loc[split["val"]], "energy")
    calibration = energy_calibration(arrays["energy_prediction"], y, mask)
    metrics = evaluate_arrays(arrays, calibration["epistemic_variance_scale"])
    for solvent in C.SOLVENTS:
        uncertainty = metrics["solvents"][solvent]["uncertainty"]
        uncertainty["own_validation_scaled"] = uncertainty.pop("original_validation_scaled")
    for relative in ("revision/protocol_xtb_training.json", "revision/data/xtb_training_fingerprint.json",
                     "outputs/phase1/data_fingerprint.json", "outputs/phase1/development_cleaned.parquet",
                     "outputs/phase1/splits/development.json"):
        bind(root / relative)
    result = {"status": "frozen_validation_ensemble", "created_utc": datetime.now(timezone.utc).isoformat(),
              "condition": args.condition, "model": "painn_3d", "fixed_seeds": protocol["seeds"], "members": records,
              "scope": "Original development training and validation only", "test_data_used": False,
              "test_inference_authorized": False, "held_domain_inference_authorized": False,
              "historical_test_exposure": True, "state_count": 30, "solvents": list(C.SOLVENTS),
              "label_scope": "All 30 energies and f; all regional outputs; CT/NTO for the qualifying visible transition only.",
              "aggregation": "Arithmetic mean of all five predictions/probabilities. CT argmax and band threshold0.5 follow averaging. Raw f is expm1(mean logf), not mean raw f.",
              "member_selection": "All five prescribed technically valid seeds retained; no score-based exclusions or replacements.",
              "validation_bias": "Checkpoint selection and variance scaling use these same validation molecules; these scores and coverage are not unbiased test estimates or OOD guarantees.",
              "precision": "Ensemble means/variances use float64. Metrics use audited stored float32 targets; variance calibration uses original float64 master energy targets.",
              "target_interpretation": "Recover original DFT-geometry TD-DFT targets from xTB coordinates, not TD-DFT properties recalculated at xTB geometries.",
              "train_ids_sha256": object_sha256(split["train"]), "validation_ids_sha256": object_sha256(split["val"]),
              "energy_uncertainty_calibration": calibration, "validation_metrics": metrics,
              "verified_files_sha256": files, "execution": C.REPO_ROOT.name,
              "source_manifest_sha256": sha256_file(source), "script_sha256": sha256_file(Path(__file__)),
              "runtime": runtime_manifest(C.REPO_ROOT)}
    result = finite_json(result)
    result["content_sha256"] = object_sha256(result)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "condition": args.condition, "members": len(records),
                      "variance_scale": calibration["epistemic_variance_scale"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--condition", choices=["scratch", "fine_tune"], required=True)
    main(parser.parse_args())
