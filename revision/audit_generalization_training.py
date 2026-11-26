"""Selected-checkpoint and all-head audits for frozen inner-only studies."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from revision.audit_architecture_training import ARTIFACTS, check_replay, check_saved_predictions
from revision.audit_generalization_descriptors import independent_metrics
from revision.audit_model_capacity import capacity
from revision.audit_xtb_training import selected_epoch
from revision.descriptor_baselines import target_arrays
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_inputs import PROTOCOL_HASH, load_inner, write_json
from revision.generalization_neural import cache_gate, make_config, protocol_config
from revision.geometry_inputs import revision_output
from revision.predict_geometry import predict
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.locked_eval import _validate_prediction_arrays
from tmqmg_es.train.trainer import TrainConfig, build_model, make_datasets, set_reproducible_seed

REMOTE_ROOT = Path("/scratch/ismael/V3_After_Rev")
FAMILIES = ("energy", "logf", "band", "peak_energy", "peak_logf", "peak_logwidth", "ct", "nto")


def check_records(report, run, checkpoint, initialization, expected, fingerprint_hash,
                  study, condition, cache, readiness_hash, training_commit, source_hash, support_hash):
    if (report["status"] != "valid" or run["status"] != "valid"
            or report["scope"] != "training_and_validation_only"
            or report["study_status"] != "revision_r1_generalization"
            or run["study_status"] != "revision_r1_generalization"):
        raise ValueError("Invalid or unfinished generalization run")
    if checkpoint["cfg"] != expected or any(r["config"] != expected for r in (report, run, initialization)):
        raise ValueError("Generalization configuration differs from frozen inner-only protocol")
    for r in (report, run, checkpoint):
        if r["config_sha256"] != object_sha256(expected) or r["data_fingerprint_sha256"] != fingerprint_hash:
            raise ValueError("Changed config or inner fingerprint")
    required = {"study": study, "condition": condition, "seed": expected["seed"],
                "protocol_sha256": PROTOCOL_HASH, "initialization": "scratch",
                "test_data_used": False, "held_domain_targets_used": False, "cache_audit": cache,
                "readiness_sha256": readiness_hash, "training_source_manifest_sha256": source_hash,
                "label_support_sha256": support_hash}
    if any(initialization.get(k) != v for k, v in required.items()):
        raise ValueError("Initialization or release/cache/support provenance changed")
    if expected["initial_checkpoint"] is not None or expected["resume"]:
        raise ValueError("Generalization cannot inherit previously fitted weights")
    for runtime in (initialization["runtime"], run["runtime"], run["completed_runtime"]):
        if (runtime["git_dirty"] or runtime["git_commit"] != training_commit
                or not runtime["slurm_job_id"] or not runtime["torch"]["cuda_available"]):
            raise ValueError("Wrong training execution/runtime")
    cfg = TrainConfig(**expected)
    epoch, score = selected_epoch(report["history"], cfg.min_delta, cfg.patience, cfg.epochs)
    if any(r["best_epoch"] != epoch for r in (report, run, checkpoint)) or checkpoint["best_validation_score"] != score:
        raise ValueError("Selected checkpoint violates the frozen stopping/selection rule")
    for row in report["history"]:
        values = [row[f"val_{s}_{suffix}"] for s in C.SOLVENTS for suffix in ("mae_eV", "logf_mae")]
        if not np.isfinite(values + [row["seconds"]]).all() or row["seconds"] < 0:
            raise ValueError("Nonfinite solvent history/runtime")
    return cfg, epoch


def check_inner_arrays(arrays, table, split):
    ids = split["val"]
    _validate_prediction_arrays(arrays, "painn_3d", 1, len(ids))
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if arrays["molecule_ids"].tolist() != ids:
        raise ValueError("Inner validation IDs changed")
    rows = {}
    for family in FAMILIES:
        y, mask = target_arrays(table.loc[ids], family)
        yt, mt = target_arrays(table.loc[split["train"]], family)
        supported = mt.any(0)
        observed = arrays[f"{family}_target"]
        if family == "ct":
            observed = observed[..., None]
            expected = np.nan_to_num(y, nan=-1).astype(int)
        else:
            expected = y.astype(np.float32)
        if family == "peak_logwidth":
            epsilon = 8 * np.finfo(np.float32).eps
            # Compare the recomputed numbers with their reference values, allowing the stated
            # numerical tolerance.
            np.testing.assert_allclose(observed, expected, rtol=epsilon, atol=epsilon, equal_nan=True)
        else:
            np.testing.assert_equal(observed, expected)
        if family.startswith("peak_"):
            observed_mask = arrays["peak_mask"].astype(bool) & np.isfinite(observed)
        elif family == "ct":
            observed_mask = arrays["ct_mask"][..., None].astype(bool)
        elif family == "nto":
            # Reuse the same values across the requested dimensions so they line up with the entries
            # being compared.
            observed_mask = np.broadcast_to(arrays["nto_mask"][..., None], y.shape).astype(bool) & np.isfinite(observed)
        elif family == "band":
            observed_mask = np.ones_like(mask)
        else:
            observed_mask = np.isfinite(observed)
        np.testing.assert_equal(observed_mask, mask)
        key = family + ("_probability" if family in ("ct", "band") else "_prediction")
        p = arrays[key][0]
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite computed head, even if unsupported: " + family)
        if family in ("ct", "band", "nto") and np.any((p < 0) | (p > 1)):
            raise ValueError("Invalid probability/fraction")
        if family == "ct":
            np.testing.assert_allclose(p.sum(-1), 1., atol=1e-6, rtol=1e-6)
            p = p[..., None, :]
        elif family == "band":
            p = np.stack([1 - p, p], axis=-1)
        elif family in ("logf", "peak_logf", "peak_logwidth") and np.any(p < 0):
            raise ValueError("Negative logarithmic output")
        if family == "energy" and (np.any((p <= 0) | (p > 15)) or np.any(np.diff(p, axis=-1) < 0)):
            raise ValueError("Invalid/unordered state energies")
        eligible = mask & supported[None]
        score, per_output, n = independent_metrics(y, eligible, p, family, np.ones(y.shape[-1], bool))
        by_solvent = {}
        for i, solvent in enumerate(C.SOLVENTS):
            value, outputs, count = independent_metrics(y[:, i:i+1], eligible[:, i:i+1], p[:, i:i+1],
                                                       family, np.ones(y.shape[-1], bool))
            by_solvent[solvent] = {"score": value, "per_output_metric": outputs, "scored_labels": count}
        row = {"training_valid_labels_by_solvent_output": mt.sum(0).tolist(),
               "valid_labels_by_solvent_output": mask.sum(0).tolist(),
               "unsupported_solvent_outputs": (~supported).tolist(),
               "scored_labels_by_solvent_output": eligible.sum(0).tolist(),
               "scored_labels": n, "score": score, "per_output_metric": per_output,
               "metric": "negative_macro_f1" if family == "ct" else "negative_mean_regional_f1" if family == "band" else "pooled_valid_label_mae",
               "score_by_solvent": by_solvent,
               "max_valid_target_roundoff": float(np.abs(observed[mask] - y[mask]).max()) if mask.any() else None}
        if family in ("ct", "band"):
            row["training_class_counts_by_solvent_output"] = np.stack([
                ((yt == k) & mt).sum(0) for k in range(4 if family == "ct" else 2)], axis=-1).tolist()
        rows[family] = row
    return rows


def audit_run(root, study, condition, seed):
    from revision.train_generalization import training_gate
    protocol = protocol_config(root)
    table, split, fingerprint, _ = load_inner(root, study)
    readiness = training_gate(root, require_current_execution=False)
    training = root / "revision/executions" / readiness["training_execution"]
    files = json.loads((training / "source_manifest.json").read_text())["files"]
    for item in files:
        if item["path"].startswith("tmqmg_es/") or item["path"] in (
                "revision/generalization_neural.py", "revision/readout_models.py"):
            # Compare the file contents with the recorded fingerprint before relying on this input.
            if sha256_file(C.REPO_ROOT / item["path"]) != item["sha256"]:
                raise ValueError("Audit model implementation differs from training")
    expected = asdict(make_config(REMOTE_ROOT, study, condition, seed, protocol))
    out = root / "revision/results/generalization_training" / study / f"{condition}_seed{seed}"
    hashes = {name: sha256_file(out / name) for name in ARTIFACTS}
    report, run, initialization = (json.loads((out / name).read_text()) for name in ARTIFACTS[1:4])
    if (hashes["best.pt"] != report["checkpoint_sha256"] or hashes["best.pt"] != run["checkpoint_sha256"]
            or hashes["validation_energy_predictions.npz"] != report["validation_predictions_sha256"]):
        raise ValueError("Selected artifacts changed")
    checkpoint = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    kind = "xyz" if expected["regime"] == "A" else expected["natqg_type"]
    cache_path = root / "revision/results/generalization_cache_audit" / study / f"{kind}.json"
    cache = json.loads(cache_path.read_text())
    independent_cache = cache_path.parent / "local_receipt_audit.json"
    if not independent_cache.exists():
        independent_cache = cache_path.parent / "local_tensor_audit.json"
    checked = {"kind": kind, "receipt_sha256": sha256_file(cache_path),
               "independent_audit_sha256": sha256_file(independent_cache), "cache_files_sha256": cache["cache_files_sha256"]}
    support_path = root / "revision/data/generalization" / study / "label_support.json"
    cfg, epoch = check_records(report, run, checkpoint, initialization, expected, object_sha256(fingerprint),
                               study, condition, checked, sha256_file(root / "revision/results/generalization_training_readiness.json"),
                               git_commit(training), readiness["training_source_manifest_sha256"], sha256_file(support_path))
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    counts = capacity(model)
    if (counts["trainable_parameters"] != protocol["neural_models"][condition]["parameters"]
            or initialization["capacity"] != counts):
        raise ValueError("Trained model capacity changed")
    if any(torch.is_floating_point(v) and not torch.isfinite(v).all() for v in checkpoint["model"].values()):
        raise ValueError("Nonfinite model weights/buffers")
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(out / "validation_energy_predictions.npz", allow_pickle=False) as values:
        metrics, saved = check_saved_predictions(values, table, split["val"], report)
    record = {"status": "passed_saved_energy_logf_audit", "scope": "inner_validation_only", "study": study,
              "condition": condition, "seed": seed, "best_epoch": epoch, "epochs_completed": len(report["history"]),
              "state_count": 30, "validation_molecules": len(split["val"]), "metrics": metrics,
              "training_epoch_seconds": sum(r["seconds"] for r in report["history"]),
              "protocol_sha256": PROTOCOL_HASH, "ids_sha256": {p: object_sha256(v) for p, v in split.items()},
              "capacity": counts, "artifact_sha256": hashes, "training_execution": training.name,
              "training_source_manifest_sha256": readiness["training_source_manifest_sha256"],
              "readiness_sha256": initialization["readiness_sha256"], "cache_audit": checked,
              "label_support_sha256": sha256_file(support_path), "all_head_inference_complete": False,
              "test_data_used": False, "held_domain_targets_used": False,
              "test_inference_authorized": False, "held_domain_inference_authorized": False,
              "ensemble_membership_frozen": False, "runtime": run["completed_runtime"]}
    return record, model, cfg, table, split, fingerprint, saved


def main(args):
    root = args.project_root.resolve()
    out = revision_output(args.out, root=root)
    if out.exists():
        raise RuntimeError("Refusing to replace generalization checkpoint audit")
    record, model, cfg, table, split, fingerprint, saved = audit_run(root, args.study, args.condition, args.seed)
    if args.predict:
        if root != REMOTE_ROOT or C.XYZ_DIR.resolve() != Path("/scratch/ismael/tmqmg_es_data/xyz"):
            raise ValueError("Native replay requires the audited DFT input location")
        source = C.REPO_ROOT / "source_manifest.json"
        verify_snapshot(root, C.REPO_ROOT.name, sha256_file(source))
        if git_is_dirty(C.REPO_ROOT):
            raise ValueError("Dirty native replay source")
        if cache_gate(root, args.study, cfg, table, split, fingerprint) != record["cache_audit"]:
            raise ValueError("Training cache changed before replay")
        data = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
        for part in ("train", "val"):
            if len(data[part]) != len(split[part]) or [d.mol_id for d in data[part]] != split[part]:
                raise ValueError("Inner cache retained/lost/reordered molecules")
        set_reproducible_seed(cfg.seed)
        device = torch.device(args.device)
        arrays = predict([model.to(device).eval()], data["val"], cfg.batch_size, device)
        rows = check_inner_arrays(arrays, table, split)
        maxima = check_replay(arrays, saved)
        out.mkdir(parents=True)
        np.savez_compressed(out / "predictions.npz", **arrays)
        record.update(status="passed_native_all_head_export", all_head_inference_complete=True,
                      prediction_sha256=sha256_file(out / "predictions.npz"), families=rows,
                      cache_hashes_reverified=True, energy_logf_native_replay_max_difference=maxima,
                      audit_execution=C.REPO_ROOT.name, audit_execution_sha256=sha256_file(source),
                      audit_runtime=runtime_manifest(C.REPO_ROOT), independent_local_audit_pending=True)
        destination = out / "audit.json"
    else:
        folder = root / "revision/results/generalization_validation" / args.study / f"{args.condition}_seed{args.seed}"
        receipt_path, arrays_path = folder / "audit.json", folder / "predictions.npz"
        receipt = json.loads(receipt_path.read_text())
        for key, value in record.items():
            if key not in ("status", "all_head_inference_complete", "metrics") and receipt.get(key) != value:
                raise ValueError("Native selected-run provenance differs: " + key)
        for key, value in record["metrics"].items():
            np.testing.assert_allclose(receipt["metrics"][key], value, rtol=1e-12, atol=1e-12)
        if (receipt["status"] != "passed_native_all_head_export" or not receipt["cache_hashes_reverified"]
                or not receipt["all_head_inference_complete"] or sha256_file(arrays_path) != receipt["prediction_sha256"]):
            raise ValueError("Invalid native selected-model export")
        verify_snapshot(root, receipt["audit_execution"], receipt["audit_execution_sha256"])
        snapshot = root / "revision/executions" / receipt["audit_execution"]
        if (receipt["audit_runtime"]["git_dirty"] or receipt["audit_runtime"]["git_commit"] != git_commit(snapshot)
                or receipt["audit_script_sha256"] != sha256_file(snapshot / "revision/audit_generalization_training.py")):
            raise ValueError("Invalid native audit source")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            rows = check_inner_arrays(arrays, table, split)
            maxima = check_replay(arrays, saved)
        if maxima != receipt["energy_logf_native_replay_max_difference"]:
            raise ValueError("Replay differences changed")
        record.update(status="passed_independent_all_head_audit", all_head_inference_complete=True,
                      families=rows, native_receipt_sha256=sha256_file(receipt_path),
                      prediction_sha256=receipt["prediction_sha256"], energy_logf_native_replay_max_difference=maxima)
        out.parent.mkdir(parents=True, exist_ok=True)
        destination = out
    record["audit_script_sha256"] = sha256_file(Path(__file__))
    write_json(destination, finite_json(record))
    print(json.dumps({k: record[k] for k in ("status", "study", "condition", "seed", "best_epoch")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--study", required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--predict", action="store_true")
    p.add_argument("--device", default="cuda")
    main(p.parse_args())
