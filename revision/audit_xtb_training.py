"""Audit fixed-seed xTB training and export every selected validation head."""

import argparse
import json
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.geometry_inputs import revision_output
from revision.predict_geometry import PREDICTION_HEADS, load_development, predict
from revision.train_xtb import make_config
from tmqmg_es import config as C
from tmqmg_es.data.dataset import build_data
from tmqmg_es.provenance import object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.trainer import TrainConfig, build_model, make_datasets, set_reproducible_seed


def selected_epoch(history, min_delta, patience, epochs):
    best, epoch, stale = float("inf"), -1, 0
    if not history or [r["epoch"] for r in history] != list(range(len(history))):
        raise ValueError("Incomplete or reordered epoch history")
    for row in history:
        if stale >= patience or row["epoch"] >= epochs:
            raise ValueError("Training continued beyond its frozen stopping rule")
        numeric = [row["val_checkpoint_score"], row["val_joint_molecule_mae_eV"],
                   row["val_joint_logf_mae"], row["learning_rate"], row["seconds"], *row["train_components"].values()]
        if not np.isfinite(numeric).all() or row["val_checkpoint_score"] != row["val_joint_molecule_mae_eV"]:
            raise ValueError("Nonfinite or mismatched training/selection history")
        score = row["val_checkpoint_score"]
        if score < best - min_delta:
            best, epoch, stale = score, row["epoch"], 0
        else:
            stale += 1
    if len(history) != epochs and stale != patience:
        raise ValueError("Run did not reach the budget or early-stopping condition")
    return epoch, best


def audit_run(root, condition, seed):
    protocol_path = root / "revision/protocol_xtb_training.json"
    protocol = json.loads(protocol_path.read_text())
    table, split = load_development(root)
    folder = root / "revision/results/xtb_training" / f"{condition}_seed{seed}"
    report = json.loads((folder / "report.json").read_text())
    run = json.loads((folder / "run_manifest.json").read_text())
    initialization = json.loads((folder / "revision_initialization.json").read_text())
    if (report["status"] != "valid" or run["status"] != "valid"
            or report["scope"] != "training_and_validation_only"
            or initialization["test_data_used"] or initialization["condition"] != condition
            or initialization["protocol_sha256"] != sha256_file(protocol_path)):
        raise ValueError("Unfinished/invalid run or initialization record")
    checkpoint_path = folder / "best.pt"
    prediction_path = folder / "validation_energy_predictions.npz"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if (sha256_file(checkpoint_path) != report["checkpoint_sha256"]
            or sha256_file(checkpoint_path) != run["checkpoint_sha256"]
            or sha256_file(prediction_path) != report["validation_predictions_sha256"]):
        raise ValueError("Training artifact checksum mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw_cfg = checkpoint["cfg"]
    for record in (report, run, checkpoint):
        if record["config_sha256"] != object_sha256(raw_cfg):
            raise ValueError("Training configuration checksum mismatch")
    if report["config"] != raw_cfg or run["config"] != raw_cfg or initialization["config"] != raw_cfg:
        raise ValueError("Training configurations disagree")
    expected = asdict(make_config(root, condition, seed, protocol))
    # Audit the immutable training schema before later optional fields existed.
    expected.pop("revision_readout")
    for key in ("cache_dir", "development_table", "development_split", "data_fingerprint_file", "out_dir", "initial_checkpoint"):
        if expected[key] is not None:
            expected[key] = expected[key].replace(str(root), "/scratch/ismael/V3_After_Rev")
    if expected != raw_cfg:
        raise ValueError("Run differs from the frozen xTB configuration")
    fingerprint_path = root / "revision/data/xtb_training_fingerprint.json"
    fingerprint = json.loads(fingerprint_path.read_text())
    if any(r["data_fingerprint_sha256"] != object_sha256(fingerprint) for r in (report, run, checkpoint)):
        raise ValueError("Geometry training fingerprint changed")
    if (fingerprint["xyz_matching_sha256"] != protocol["xyz_matching_sha256"]
            or fingerprint["original_fingerprint_sha256"] != sha256_file(root / "outputs/phase1/data_fingerprint.json")):
        raise ValueError("Geometry/source fingerprint differs from protocol")
    snapshot = root / "revision/executions/xtb_training_20261013"
    verify_snapshot(root, snapshot.name, sha256_file(snapshot / "source_manifest.json"))
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=snapshot, text=True).strip()
    for runtime in (run["runtime"], run["completed_runtime"]):
        if runtime["git_dirty"] or runtime["git_commit"] != commit:
            raise ValueError("Training used an unverified execution snapshot")
    cfg = TrainConfig(**raw_cfg)
    epoch, score = selected_epoch(report["history"], cfg.min_delta, cfg.patience, cfg.epochs)
    if any(epoch != r["best_epoch"] for r in (report, run, checkpoint)) or score != checkpoint["best_validation_score"]:
        raise ValueError("Selected checkpoint violates the validation stopping/selection rule")
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    if any(torch.is_floating_point(v) and not torch.isfinite(v).all() for v in checkpoint["model"].values()):
        raise ValueError("Nonfinite checkpoint parameter/buffer")
    metrics, predictions = {}, {}
    with np.load(prediction_path, allow_pickle=False) as saved:
        if saved["molecule_ids"].tolist() != split["val"]:
            raise ValueError("Selected validation IDs differ")
        for solvent in C.SOLVENTS:
            for family, suffix, columns in (
                ("energy", "", [f"E_{i}_{solvent}_eV" for i in range(1, 31)]),
                ("logf", "_logf", [f"logf_{i}_{solvent}" for i in range(1, 31)]),
            ):
                target = table.loc[split["val"], columns].to_numpy(np.float32)
                observed, truth = saved[f"{solvent}{suffix}_prediction"], saved[f"{solvent}{suffix}_target"]
                np.testing.assert_equal(truth, target)
                if observed.shape != (7431, 30) or not np.isfinite(observed).all() or not np.isfinite(target).all():
                    raise ValueError("Missing or invalid state output")
                if (family == "energy" and np.any((observed <= 0) | (observed > 15))) or (family == "logf" and np.any(observed < 0)):
                    raise ValueError("Selected validation output outside frozen validity bounds")
                mae = float(np.abs(observed.astype(float) - target.astype(float)).mean())
                key = f"{solvent}_mae_eV" if family == "energy" else f"{solvent}_logf_mae"
                # Compare the recomputed numbers with their reference values, allowing the stated
                # numerical tolerance.
                np.testing.assert_allclose(mae, report["final_validation"][key], atol=1e-12, rtol=1e-12)
                metrics[key] = mae
                predictions[f"{solvent}{suffix}"] = observed.copy()
    metrics["joint_molecule_mae_eV"] = np.mean([metrics[f"{s}_mae_eV"] for s in C.SOLVENTS])
    metrics["joint_logf_mae"] = np.mean([metrics[f"{s}_logf_mae"] for s in C.SOLVENTS])
    np.testing.assert_allclose(metrics["joint_molecule_mae_eV"], report["best_validation_score"], atol=1e-12, rtol=1e-12)
    record = {"status": "passed_saved_energy_logf_audit", "test_data_used": False,
              "scope": "validation_only", "condition": condition, "seed": seed, "best_epoch": epoch,
              "epochs_completed": len(report["history"]), "state_count": 30, "validation_molecules": 7431,
              "training_epoch_seconds": sum(r["seconds"] for r in report["history"]),
              "metrics": metrics, "protocol_sha256": sha256_file(protocol_path),
              "train_ids_sha256": object_sha256(split["train"]), "validation_ids_sha256": object_sha256(split["val"]),
              "training_source_manifest_sha256": sha256_file(snapshot / "source_manifest.json"),
              "artifact_sha256": {n: sha256_file(folder / n) for n in ["best.pt", "report.json", "run_manifest.json", "revision_initialization.json", "validation_energy_predictions.npz"]},
              "all_head_inference_complete": False, "ensemble_membership_frozen": False,
              "test_inference_authorized": False, "runtime": run["completed_runtime"]}
    return record, model, cfg, table, split, fingerprint, predictions


def verify_validation_cache(dataset, table, ids, root, matching_hash):
    matching_path = root / "revision/data/tmQM_2024/matched_geometries.csv"
    if sha256_file(matching_path) != matching_hash:
        raise ValueError("Matched geometry inventory changed")
    matching = pd.read_csv(matching_path).set_index("id", verify_integrity=True)
    xyz = root / "revision/data/tmQM_2024/xyz"
    for index, molecule_id in enumerate(ids):
        if sha256_file(xyz / f"{molecule_id}.xyz") != matching.loc[molecule_id, "xtb_sha256"]:
            raise ValueError("Validation xTB coordinates changed")
        expected = build_data(table.loc[molecule_id], xyz, 5.)
        cached = dataset[index]
        if cached.mol_id != molecule_id or expected is None:
            raise ValueError("Validation graph order/input changed")
        for key in expected.keys():
            value = expected[key]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(cached[key], value, rtol=0, atol=0, equal_nan=True)
            elif cached[key] != value:
                raise ValueError(f"Cached graph field differs: {key}")


def main(args):
    root = args.project_root.resolve()
    out = revision_output(args.out, root=root)
    if out.exists():
        raise RuntimeError("Refusing to overwrite a training audit")
    record, model, cfg, table, split, fingerprint, saved = audit_run(root, args.condition, args.seed)
    if args.predict:
        # This entry point expects the historical study directory name, even when the same files are
        # available elsewhere.
        if root.name != "V3_After_Rev" or C.XYZ_DIR.resolve() != root / "revision/data/tmQM_2024/xyz":
            raise ValueError("Native inference requires the isolated xTB coordinates")
        manifest = C.REPO_ROOT / "source_manifest.json"
        verify_snapshot(root, C.REPO_ROOT.name, sha256_file(manifest))
        datasets = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
        if len(datasets["train"]) != 59417 or len(datasets["val"]) != 7431:
            raise ValueError("Geometry cache lost molecules")
        verify_validation_cache(datasets["val"], table, split["val"], root, fingerprint["xyz_matching_sha256"])
        set_reproducible_seed(cfg.seed)
        device = torch.device(args.device)
        arrays = predict([model.to(device).eval()], datasets["val"], cfg.batch_size, device)
        if arrays["molecule_ids"].tolist() != split["val"]:
            raise ValueError("All-head validation order changed")
        for key in PREDICTION_HEADS:
            if not np.isfinite(arrays[key]).all():
                raise ValueError(f"Nonfinite selected {key}")
        maxima = {}
        for i, solvent in enumerate(C.SOLVENTS):
            for family, suffix in (("energy", ""), ("logf", "_logf")):
                replay = arrays[f"{family}_prediction"][0, :, i]
                expected = saved[f"{solvent}{suffix}"]
                np.testing.assert_allclose(replay, expected, atol=1e-5, rtol=1e-5)
                maxima[f"{solvent}{suffix}"] = float(np.abs(replay - expected).max())
        out.mkdir(parents=True)
        np.savez_compressed(out / "predictions.npz", **arrays)
        record.update(status="passed_native_all_head_export", all_head_inference_complete=True,
                      validation_cache_rebuilt_and_verified=True,
                      prediction_sha256=sha256_file(out / "predictions.npz"),
                      energy_logf_native_replay_max_difference=maxima,
                      audit_execution_sha256=sha256_file(manifest), audit_runtime=runtime_manifest(C.REPO_ROOT),
                      independent_all_head_target_mask_audit_pending=True)
        destination = out / "audit.json"
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        destination = out
    record["audit_script_sha256"] = sha256_file(Path(__file__))
    destination.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: record[k] for k in ("status", "condition", "seed", "best_epoch", "metrics")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--condition", choices=["scratch", "fine_tune"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
