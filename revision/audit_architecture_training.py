"""Selected-run provenance, native validation replay and independent local audit."""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from revision.architecture_controls import load_protocol, make_config
from revision.audit_architecture_readiness import TRAIN_EXECUTION, TRAIN_SOURCE
from revision.audit_model_capacity import capacity
from revision.audit_neural_validation import check_arrays
from revision.audit_xtb_training import selected_epoch
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development, predict
from revision.train_architecture import cache_gate
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.trainer import TrainConfig, build_model, make_datasets, set_reproducible_seed

AUDIT_EXECUTION = "architecture_validation_20261014"
REMOTE_ROOT = Path("/scratch/ismael/V3_After_Rev")
ARTIFACTS = ("best.pt", "report.json", "run_manifest.json", "revision_initialization.json",
             "validation_energy_predictions.npz")


def check_records(report, run, checkpoint, initialization, candidate, seed,
                  protocol_hash, fingerprint_hash, cache_audit, training_commit):
    expected = asdict(make_config(REMOTE_ROOT, candidate["condition"], seed))
    if (report["status"] != "valid" or run["status"] != "valid"
            or report["scope"] != "training_and_validation_only"
            or report["study_status"] != "revision_r1_architecture"
            or run["study_status"] != "revision_r1_architecture"):
        raise ValueError("Invalid or unfinished architecture run")
    if checkpoint["cfg"] != expected or any(r["config"] != expected for r in (report, run, initialization)):
        raise ValueError("Architecture configuration differs from frozen protocol")
    for record in (report, run, checkpoint):
        if (record["config_sha256"] != object_sha256(expected)
                or record["data_fingerprint_sha256"] != fingerprint_hash):
            raise ValueError("Configuration or development fingerprint mismatch")
    if (initialization["protocol_sha256"] != protocol_hash
            or initialization["condition"] != candidate["condition"]
            or initialization["initialization"] != "scratch" or initialization["test_data_used"]
            or initialization["cache_audit"] != cache_audit):
        raise ValueError("Architecture initialization or input provenance changed")
    for runtime in (run["runtime"], run["completed_runtime"]):
        if runtime["git_dirty"] or runtime["git_commit"] != training_commit:
            raise ValueError("Run used an unexpected or dirty execution snapshot")
    cfg = TrainConfig(**expected)
    epoch, score = selected_epoch(report["history"], cfg.min_delta, cfg.patience, cfg.epochs)
    if any(record["best_epoch"] != epoch for record in (report, run, checkpoint)):
        raise ValueError("Selected epoch violates the frozen validation rule")
    if checkpoint["best_validation_score"] != score:
        raise ValueError("Selected checkpoint score differs from history")
    for row in report["history"]:
        values = [row[f"val_{s}_{suffix}"] for s in C.SOLVENTS for suffix in ("mae_eV", "logf_mae")]
        if not np.isfinite(values).all() or row["seconds"] < 0:
            raise ValueError("Invalid solvent-resolved history or elapsed time")
    return cfg, epoch


def check_saved_predictions(saved, table, ids, report):
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if saved["molecule_ids"].tolist() != ids:
        raise ValueError("Selected validation IDs/order changed")
    metrics, predictions = {}, {}
    for solvent in C.SOLVENTS:
        for family, suffix, columns in (
            ("energy", "", [f"E_{i}_{solvent}_eV" for i in range(1, 31)]),
            ("logf", "_logf", [f"logf_{i}_{solvent}" for i in range(1, 31)]),
        ):
            target = table.loc[ids, columns].to_numpy(np.float32)
            p, y = saved[f"{solvent}{suffix}_prediction"], saved[f"{solvent}{suffix}_target"]
            np.testing.assert_equal(y, target)
            if p.shape != (len(ids), 30) or not np.isfinite(p).all() or not np.isfinite(y).all():
                raise ValueError("Invalid state-resolved validation arrays")
            if (family == "energy" and np.any((p <= 0) | (p > 15))) or (family == "logf" and np.any(p < 0)):
                raise ValueError("Selected output range violates validity rule")
            key = f"{solvent}{suffix}_mae" + ("_eV" if family == "energy" else "")
            metrics[key] = float(np.abs(p.astype(np.float64) - target.astype(np.float64)).mean())
            # Compare the recomputed numbers with their reference values, allowing the stated
            # numerical tolerance.
            np.testing.assert_allclose(metrics[key], report["final_validation"][key], atol=1e-12, rtol=1e-12)
            predictions[f"{solvent}{suffix}"] = p.copy()
    metrics["joint_molecule_mae_eV"] = float(np.mean([metrics[f"{s}_mae_eV"] for s in C.SOLVENTS]))
    metrics["joint_logf_mae"] = float(np.mean([metrics[f"{s}_logf_mae"] for s in C.SOLVENTS]))
    for field in ("best_validation_score", "best_val_joint_molecule_mae_eV"):
        np.testing.assert_allclose(metrics["joint_molecule_mae_eV"], report[field], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(metrics["joint_logf_mae"], report["best_val_joint_logf_mae"], atol=1e-12, rtol=1e-12)
    return metrics, predictions


def check_replay(arrays, saved):
    maxima = {}
    for i, solvent in enumerate(C.SOLVENTS):
        for family, suffix in (("energy", ""), ("logf", "_logf")):
            replay, expected = arrays[f"{family}_prediction"][0, :, i], saved[f"{solvent}{suffix}"]
            np.testing.assert_allclose(replay, expected, atol=1e-5, rtol=1e-5)
            maxima[f"{solvent}{suffix}"] = float(np.abs(replay - expected).max())
    return maxima


def audit_run(root, condition, seed):
    protocol = load_protocol(root)
    candidate = next((r for r in protocol["conditions"] if r["condition"]["name"] == condition), None)
    if candidate is None or seed not in protocol["seeds"]:
        raise ValueError("Unspecified architecture condition or seed")
    table, split = load_development(root)
    if ({p: object_sha256(split[p]) for p in ("train", "val")} != protocol["ids_sha256"]
            or {p: len(split[p]) for p in ("train", "val")} != protocol["counts"]):
        raise ValueError("Frozen development cohort changed")
    verify_snapshot(root, TRAIN_EXECUTION, TRAIN_SOURCE)
    snapshot = root / "revision/executions" / TRAIN_EXECUTION
    # The audit may add modules, but cannot silently substitute a new trained architecture.
    for item in json.loads((snapshot / "source_manifest.json").read_text())["files"]:
        if item["path"].startswith("tmqmg_es/") or item["path"] in (
            "revision/readout_models.py", "revision/architecture_controls.py",
        ):
            # Compare the file contents with the recorded fingerprint before relying on this input.
            if sha256_file(C.REPO_ROOT / item["path"]) != item["sha256"]:
                raise ValueError("Audit model implementation differs from frozen training source")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=snapshot, text=True).strip()
    folder = root / "revision/results/architecture_training" / f"{condition}_seed{seed}"
    hashes = {name: sha256_file(folder / name) for name in ARTIFACTS}
    report, run, initialization = (json.loads((folder / name).read_text()) for name in ARTIFACTS[1:4])
    if (hashes["best.pt"] != report["checkpoint_sha256"] or hashes["best.pt"] != run["checkpoint_sha256"]
            or hashes["validation_energy_predictions.npz"] != report["validation_predictions_sha256"]):
        raise ValueError("Trained artifact checksum mismatch")
    checkpoint = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    fingerprint = json.loads((root / "outputs/phase1/data_fingerprint.json").read_text())
    kind = "xyz" if candidate["condition"]["model"] in ("schnet_3d", "painn_3d") else checkpoint["cfg"]["natqg_type"]
    receipt_path = root / "revision/results/architecture_cache_audit" / f"{kind}.json"
    receipt = json.loads(receipt_path.read_text())
    readiness_path = root / "revision/results/architecture_training_readiness.json"
    readiness = json.loads(readiness_path.read_text())
    if (readiness["status"] != "passed" or readiness["test_data_used"] or readiness["test_inference_authorized"]
            or readiness["training_source_manifest_sha256"] != TRAIN_SOURCE
            or readiness["protocol_sha256"] != sha256_file(root / "revision/protocol_architecture.json")):
        raise ValueError("Architecture readiness audit invalid")
    for relative, digest in readiness["verified_receipt_and_source_records_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Architecture readiness input changed")
    checked = {"kind": kind, "receipt_sha256": sha256_file(receipt_path), "cache_files_sha256": receipt["cache_files_sha256"]}
    cfg, epoch = check_records(report, run, checkpoint, initialization, candidate, seed,
                               sha256_file(root / "revision/protocol_architecture.json"),
                               object_sha256(fingerprint), checked, commit)
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    if capacity(model) != candidate["capacity"]:
        raise ValueError("Model parameter/buffer counts differ from frozen architecture")
    if any(torch.is_floating_point(v) and not torch.isfinite(v).all() for v in checkpoint["model"].values()):
        raise ValueError("Nonfinite model parameter/buffer")
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(folder / "validation_energy_predictions.npz", allow_pickle=False) as saved:
        metrics, predictions = check_saved_predictions(saved, table, split["val"], report)
    record = {"status": "passed_saved_energy_logf_audit", "scope": "validation_only",
              "condition": condition, "seed": seed, "best_epoch": epoch,
              "epochs_completed": len(report["history"]), "state_count": 30,
              "validation_molecules": len(split["val"]), "metrics": metrics,
              "training_epoch_seconds": sum(r["seconds"] for r in report["history"]),
              "protocol_sha256": sha256_file(root / "revision/protocol_architecture.json"),
              "ids_sha256": protocol["ids_sha256"], "capacity": candidate["capacity"],
              "artifact_sha256": hashes, "training_source_manifest_sha256": TRAIN_SOURCE,
              "readiness_sha256": sha256_file(readiness_path), "cache_audit": checked,
              "all_head_inference_complete": False, "test_data_used": False,
              "test_inference_authorized": False, "ensemble_membership_frozen": False,
              "runtime": run["completed_runtime"]}
    return record, model, cfg, table, split, fingerprint, predictions


def main(args):
    root = args.project_root.resolve()
    out = revision_output(args.out, root=root)
    if out.exists():
        raise RuntimeError("Refusing to overwrite an architecture validation audit")
    record, model, cfg, table, split, fingerprint, saved = audit_run(root, args.condition, args.seed)
    if args.predict:
        if root != REMOTE_ROOT or C.XYZ_DIR.resolve() != Path("/scratch/ismael/tmqmg_es_data/xyz"):
            raise ValueError("Native replay requires the original audited DFT geometry location")
        manifest = C.REPO_ROOT / "source_manifest.json"
        verify_snapshot(root, AUDIT_EXECUTION, sha256_file(manifest))
        if C.REPO_ROOT != root / "revision/executions" / AUDIT_EXECUTION:
            raise ValueError("Unexpected architecture audit execution location")
        if cache_gate(root, cfg, load_protocol(root)) != record["cache_audit"]:
            raise ValueError("Training cache changed before replay")
        datasets = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
        if any(len(datasets[p]) != len(split[p]) for p in ("train", "val")):
            raise ValueError("Audited cache lost development IDs")
        set_reproducible_seed(cfg.seed)
        device = torch.device(args.device)
        arrays = predict([model.to(device).eval()], datasets["val"], cfg.batch_size, device)
        rows = check_arrays(arrays, table, split["val"])
        maxima = check_replay(arrays, saved)
        runtime = runtime_manifest(C.REPO_ROOT)
        if runtime["git_dirty"]:
            raise ValueError("Dirty native audit execution")
        out.mkdir(parents=True)
        np.savez_compressed(out / "predictions.npz", **arrays)
        record.update(status="passed_native_all_head_export", all_head_inference_complete=True,
                      prediction_sha256=sha256_file(out / "predictions.npz"), families=rows,
                      cache_hashes_reverified=True, energy_logf_native_replay_max_difference=maxima,
                      audit_execution_sha256=sha256_file(manifest), audit_runtime=runtime,
                      independent_local_audit_pending=True)
        destination = out / "audit.json"
    else:
        folder = root / "revision/results/architecture_validation" / f"{args.condition}_seed{args.seed}"
        receipt_path, prediction_path = folder / "audit.json", folder / "predictions.npz"
        receipt = json.loads(receipt_path.read_text())
        for key, value in record.items():
            if key not in ("status", "all_head_inference_complete", "metrics") and receipt.get(key) != value:
                raise ValueError(f"Native selected-run provenance differs: {key}")
        for key, value in record["metrics"].items():
            np.testing.assert_allclose(receipt["metrics"][key], value, rtol=1e-12, atol=1e-12)
        if (receipt["status"] != "passed_native_all_head_export" or not receipt["all_head_inference_complete"]
                or not receipt["cache_hashes_reverified"] or sha256_file(prediction_path) != receipt["prediction_sha256"]):
            raise ValueError("Invalid native architecture prediction receipt")
        verify_snapshot(root, AUDIT_EXECUTION, receipt["audit_execution_sha256"])
        execution = root / "revision/executions" / AUDIT_EXECUTION
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=execution, text=True).strip()
        if (receipt["audit_runtime"]["git_dirty"] or receipt["audit_runtime"]["git_commit"] != commit
                or receipt["audit_script_sha256"] != sha256_file(execution / "revision/audit_architecture_training.py")):
            raise ValueError("Unexpected native audit implementation/runtime")
        with np.load(prediction_path, allow_pickle=False) as arrays:
            rows = check_arrays(arrays, table, split["val"])
            maxima = check_replay(arrays, saved)
        if maxima != receipt["energy_logf_native_replay_max_difference"]:
            raise ValueError("Recomputed native replay differences disagree")
        record.update(status="passed_independent_all_head_audit", all_head_inference_complete=True,
                      families=rows, native_receipt_sha256=sha256_file(receipt_path),
                      prediction_sha256=receipt["prediction_sha256"],
                      energy_logf_native_replay_max_difference=receipt["energy_logf_native_replay_max_difference"])
        out.parent.mkdir(parents=True, exist_ok=True)
        destination = out
    record["audit_script_sha256"] = sha256_file(Path(__file__))
    record["label_scope"] = "S1-S30 energies/f in both solvents; CT/NTO only for the qualifying visible transition, not all states. Undefined labels remain masked."
    destination.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: record[k] for k in ("status", "condition", "seed", "best_epoch")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
