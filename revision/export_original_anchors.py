"""Export original graph/hybrid validation heads, or audit a retrieved export."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from revision.architecture_controls import load_protocol
from revision.audit_model_capacity import verify_configuration
from revision.audit_neural_validation import check_arrays
from revision.audit_original_energy import check_saved
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.predict_geometry import load_development, predict
from revision.prepare_original_anchors import runtime_configuration
from revision.train_architecture import cache_gate
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.trainer import TrainConfig, build_model, make_datasets, set_reproducible_seed

EXECUTION = "original_anchor_validation_20261016"
REMOTE = Path("/scratch/ismael/V3_After_Rev")
PROTOCOL = "revision/protocol_original_anchor_validation.json"


def select_member(protocol, model, seed):
    if (protocol["scope"] != "original_validation_only" or protocol["test_inference_authorized"]
            or protocol["held_domain_inference_authorized"] or protocol["training_authorized"]):
        raise ValueError("Invalid export scope")
    matches = [r for r in protocol["members"] if r["model"] == model and r["seed"] == seed]
    if len(matches) != 1:
        raise ValueError("Unspecified or duplicate original anchor")
    return matches[0]


def energy_replay(arrays, saved):
    maxima = {}
    for i, solvent in enumerate(C.SOLVENTS):
        expected = saved[f"{solvent}_prediction"]
        observed = arrays["energy_prediction"][0, :, i]
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(observed, expected, atol=1e-5, rtol=1e-5)
        maxima[solvent] = float(np.abs(observed - expected).max())
    return maxima


def main(args):
    root = args.project_root.resolve()
    protocol_path = root / PROTOCOL
    protocol = json.loads(protocol_path.read_text())
    selected = select_member(protocol, args.model, args.seed)
    folder = root / "revision/results/original_anchor_validation" / f"{args.model}_seed{args.seed}"
    audit_path = root / "revision/results/original_anchor_local_audit" / f"{args.model}_seed{args.seed}.json"
    if (args.predict and folder.exists()) or (not args.predict and audit_path.exists()):
        raise FileExistsError("Refusing to overwrite an original-anchor export/audit")
    snapshot = root / "revision/executions" / EXECUTION
    source_hash = sha256_file(snapshot / "source_manifest.json")
    verify_snapshot(root, EXECUTION, source_hash)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(snapshot / PROTOCOL) != sha256_file(protocol_path):
        raise ValueError("Live protocol differs from immutable snapshot")
    if C.REPO_ROOT.resolve() != snapshot.resolve():
        raise ValueError("Run only from frozen original-anchor execution")
    for relative, digest in protocol["bound_files_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError(f"Bound input changed: {relative}")
    table, split = load_development(root)
    if ({k: object_sha256(split[k]) for k in ("train", "val")} != protocol["ids_sha256"]
            or {k: len(split[k]) for k in ("train", "val")} != protocol["counts"]):
        raise ValueError("Frozen development IDs/counts changed")
    manifest = json.loads((root / "manifests/final_ensemble_manifest.json").read_text())
    member = next(m for m in manifest["models"][args.model]["members"] if m["seed"] == args.seed)
    checkpoint = torch.load(root / member["artifact"], map_location="cpu", weights_only=False)
    report = json.loads((root / member["run_dir"] / "report.json").read_text())
    reconciliation = verify_configuration(checkpoint, report, member)
    if (reconciliation != selected["configuration_reconciliation"]
            or object_sha256(checkpoint["cfg"]) != selected["canonical_config_sha256"]):
        raise ValueError("Original configuration reconciliation changed")
    cfg = TrainConfig(**runtime_configuration(checkpoint["cfg"], root))
    with np.load(root / member["validation_predictions"], allow_pickle=False) as file:
        saved = {k: file[k].copy() for k in file.files}
    metrics = check_saved(saved, table, split["val"], report)
    record = {"model": args.model, "seed": args.seed, "scope": "original_validation_only",
              "protocol_sha256": sha256_file(protocol_path), "source_manifest_sha256": source_hash,
              "checkpoint_sha256": sha256_file(root / member["artifact"]),
              "configuration_reconciliation": reconciliation, "saved_energy_metrics": metrics,
              "validation_molecules": len(split["val"]), "state_count": 30,
              "ids_sha256": protocol["ids_sha256"], "test_or_held_domain_data_used": False}
    if args.predict:
        if root != REMOTE or C.XYZ_DIR.resolve() != Path("/scratch/ismael/tmqmg_es_data/xyz"):
            raise ValueError("Native export requires audited Vulcan input locations")
        runtime = runtime_manifest(snapshot)
        if runtime["git_dirty"]:
            raise ValueError("Dirty execution snapshot")
        for relative, digest in protocol["native_cache_files_sha256"].items():
            if sha256_file(root / relative) != digest:
                raise ValueError("Native graph cache changed")
        checked_cache = cache_gate(root, cfg, load_protocol(root))
        fingerprint = json.loads((root / "outputs/phase1/data_fingerprint.json").read_text())
        datasets = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
        if len(datasets["val"]) != len(split["val"]):
            raise ValueError("Validation cache missing molecules")
        set_reproducible_seed(cfg.seed)
        model = build_model(cfg)
        model.load_state_dict(checkpoint["model"], strict=True)
        if any(torch.is_floating_point(v) and not torch.isfinite(v).all() for v in model.state_dict().values()):
            raise ValueError("Nonfinite checkpoint tensors")
        device = torch.device(args.device)
        arrays = predict([model.to(device).eval()], datasets["val"], cfg.batch_size, device)
        families = check_arrays(arrays, table, split["val"])
        maxima = energy_replay(arrays, saved)
        if checked_cache != cache_gate(root, cfg, load_protocol(root)):
            raise ValueError("Cache changed during export")
        folder.mkdir(parents=True)
        np.savez_compressed(folder / "predictions.npz", **arrays)
        record.update(status="passed_native_all_head_export", families=families,
                      energy_replay_max_difference=maxima, cache_audit=checked_cache,
                      prediction_sha256=sha256_file(folder / "predictions.npz"), runtime=runtime,
                      independent_local_audit_pending=True)
        destination = folder / "audit.json"
    else:
        receipt = json.loads((folder / "audit.json").read_text())
        if any(receipt.get(k) != v for k, v in record.items()):
            raise ValueError("Native export provenance differs")
        if (receipt["status"] != "passed_native_all_head_export" or receipt["runtime"]["git_dirty"]
                or receipt["prediction_sha256"] != sha256_file(folder / "predictions.npz")):
            raise ValueError("Incomplete or modified native export")
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=snapshot, text=True).strip()
        if receipt["runtime"]["git_commit"] != commit:
            raise ValueError("Native runtime commit differs from frozen execution")
        cache_path = root / "revision/results/architecture_cache_audit" / f"{cfg.natqg_type}.json"
        cached = json.loads(cache_path.read_text())
        expected_cache = {"kind": cfg.natqg_type, "receipt_sha256": sha256_file(cache_path),
                          "cache_files_sha256": cached["cache_files_sha256"]}
        if receipt["cache_audit"] != expected_cache:
            raise ValueError("Native cache receipt differs from frozen input audit")
        # Read the saved predictions for this calculation. The model need not be trained again to
        # check its scores.
        with np.load(folder / "predictions.npz", allow_pickle=False) as file:
            arrays = {k: file[k].copy() for k in file.files}
        families = check_arrays(arrays, table, split["val"])
        maxima = energy_replay(arrays, saved)
        if maxima != receipt["energy_replay_max_difference"]:
            raise ValueError("Native energy replay receipt differs")
        record.update(status="passed_independent_local_all_head_audit", families=families,
                      energy_replay_max_difference=maxima,
                      native_receipt_sha256=sha256_file(folder / "audit.json"),
                      prediction_sha256=sha256_file(folder / "predictions.npz"))
        destination = audit_path
        destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(record["status"], args.model, args.seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--predict", action="store_true")
    parser.add_argument("--device", default="cuda")
    main(parser.parse_args())
