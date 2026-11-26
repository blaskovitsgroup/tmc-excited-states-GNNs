"""Frozen-model validation inference with isolated, explicitly supplied geometry."""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from tmqmg_es import config as C
from tmqmg_es.data.dataset import build_data
from tmqmg_es.data.geometry import parse_xyz, radius_graph
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.locked_eval import _validate_prediction_arrays
from tmqmg_es.train.trainer import TrainConfig, build_model
from revision.evaluation import evaluate_arrays
from revision.geometry_inputs import noise_positions, rigid_positions, revision_output

PREDICTION_HEADS = {
    "energy_prediction": "E", "logf_prediction": "logf", "band_probability": "band_logits",
    "peak_energy_prediction": "peak_E", "peak_logf_prediction": "peak_f",
    "peak_logwidth_prediction": "sigma", "ct_probability": "ct_logits", "nto_prediction": "mfrac"}
TARGET_HEADS = {"energy_target": "E", "logf_target": "logf", "band_target": "band",
                "peak_energy_target": "peak_E", "peak_logf_target": "peak_f",
                "peak_mask": "peak_mask", "ct_target": "ct", "ct_mask": "ct_mask",
                "nto_target": "mfrac", "nto_mask": "nto_mask", "peak_logwidth_target": "sigma"}


# Verify the development data and its split before building the inputs used in this comparison.
def load_development(root):
    split_path = root / "outputs/phase1/splits/development.json"
    table_path = root / "outputs/phase1/development_cleaned.parquet"
    fingerprint = json.loads((root / "outputs/phase1/data_fingerprint.json").read_text())
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(split_path) != fingerprint["development_split_sha256"] or sha256_file(table_path) != fingerprint["development_table_sha256"]:
        raise ValueError("Development inputs differ from inherited frozen hashes")
    split = json.loads(split_path.read_text())
    if "test" in split or set(split["train"]) & set(split["val"]):
        raise ValueError("Invalid development partition")
    table = pd.read_parquet(table_path).set_index("id", verify_integrity=True, drop=False)
    if set(table.index) != set(split["train"]) | set(split["val"]):
        raise ValueError("Development table/split mismatch")
    return table, split


# Start from the reference molecular example. Load xTB coordinates or apply the requested geometry
# change while preserving the molecule's identity.
def condition_data(table, ids, dft_dir, xtb_dir, condition, replicate):
    data, digest = [], hashlib.sha256()
    for molecule_id in ids:
        row = table.loc[molecule_id]
        graph = build_data(row, dft_dir, 5.0)
        if graph is None:
            raise ValueError(f"Missing DFT geometry: {molecule_id}")
        z, pos = graph.z.numpy(), graph.pos.numpy()
        if condition == "xtb":
            z, pos = parse_xyz(xtb_dir / f"{molecule_id}.xyz")
            if not np.array_equal(np.sort(z), np.sort(graph.z.numpy())):
                raise ValueError(f"Composition mismatch at inference: {molecule_id}")
        elif condition == "rigid":
            pos = rigid_positions(pos)
        elif condition == "permuted":
            order = np.arange(len(z))[::-1]
            z, pos = z[order].copy(), pos[order].copy()
        elif condition.startswith("noise_"):
            pos = noise_positions(pos, molecule_id, float(condition.split("_", 1)[1]), replicate)
        # Rebuild the coordinate-dependent inputs and update their fingerprint so the run can
        # identify the geometry actually used.
        elif condition != "dft":
            raise ValueError(condition)
        metal_indices = np.flatnonzero(np.isin(z, [C.SYMBOL_TO_Z[s] for s in C.TRANSITION_METALS]))
        if len(metal_indices) != 1 or not np.isfinite(pos).all():
            raise ValueError(f"Invalid coordinate input: {molecule_id}")
        index = int(metal_indices[0])
        graph.z = torch.as_tensor(z, dtype=torch.long)
        graph.pos = torch.as_tensor(pos, dtype=torch.float32)
        graph.edge_index = torch.as_tensor(radius_graph(pos, 5.0), dtype=torch.long)
        graph.metal_idx = torch.tensor([index], dtype=torch.long)
        graph.metal_z = torch.tensor([int(z[index])], dtype=torch.long)
        digest.update(molecule_id.encode("ascii"))
        digest.update(z.tobytes())
        digest.update(pos.tobytes())
        data.append(graph)
    return data, digest.hexdigest()


@torch.inference_mode()
# Run one model on batches in a stable order and collect predictions for each property and solvent.
def predict(models, data, batch_size, device):
    chunks = {name: [] for name in [*PREDICTION_HEADS, *TARGET_HEADS]}
    observed = []
    for batch in DataLoader(data, batch_size=batch_size, shuffle=False):
        observed.extend(batch.mol_id)
        batch = batch.to(device)
        outputs = [model(batch) for model in models]
        for name, head in PREDICTION_HEADS.items():
            values = torch.stack([torch.stack([out[s][head] for s in C.SOLVENTS], dim=1) for out in outputs])
            if name == "band_probability":
                values = values.sigmoid()
            elif name == "ct_probability":
                values = values.softmax(-1)
            chunks[name].append(values.cpu().numpy())
        for name, head in TARGET_HEADS.items():
            # Join the batches into arrays that can later be aligned to the reference values.
            values = getattr(batch, head)
            if name == "peak_logwidth_target":
                values = torch.log1p(values.clamp(min=0))
            chunks[name].append(values.cpu().numpy())
    # Join the pieces in their existing order. The resulting row or column positions follow that
    # order.
    arrays = {name: np.concatenate(parts, axis=1 if name in PREDICTION_HEADS else 0) for name, parts in chunks.items()}
    arrays["molecule_ids"] = np.asarray(observed, dtype=str)
    return arrays


# Verify the requested condition, replicate and protocol. A run must match one of the planned
# geometry experiments.
def main(args):
    root = Path(args.baseline_root).resolve()
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError(f"Refusing to overwrite a revision run: {out}")
    protocol_path = C.REPO_ROOT / "revision/protocol_geometry.json"
    protocol = json.loads(protocol_path.read_text())
    if args.model not in protocol["models"] or args.condition not in [*protocol["geometry_conditions"], *protocol["negative_controls"]]:
        raise ValueError("Condition/model not in protocol")
    if args.replicate not in protocol["noise_replicates"] or (not args.condition.startswith("noise_") and args.replicate != 0):
        raise ValueError("Unspecified replicate")
    if args.limit is not None and args.limit < 1:
        raise ValueError("Invalid smoke limit")
    table, split = load_development(root)
    ids = list(split["val"])
    matched_path = Path(args.geometry_root) / "matched_geometries.csv"
    # Select the matched molecules and verify their source structures before assembling graphs for
    # prediction.
    matching = json.loads((Path(args.geometry_root) / "matching.json").read_text())
    if sha256_file(matched_path) != matching["matched_table_sha256"]:
        raise ValueError("Geometry match manifest changed")
    matching_rows = pd.read_csv(matched_path).set_index("id", verify_integrity=True)
    matched = set(matching_rows.index)
    ids = [m for m in ids if m in matched]
    if args.limit:
        ids = ids[:args.limit]
    if not ids:
        raise ValueError("No matching validation molecules")
    # DFT and xTB controls use the same eligible subset, without error-based filtering.
    for mol in ids:
        if sha256_file(Path(args.dft_dir) / f"{mol}.xyz") != matching_rows.loc[mol, "dft_sha256"]:
            raise ValueError(f"DFT source changed: {mol}")
        if args.condition == "xtb" and sha256_file(Path(args.geometry_root) / "xyz" / f"{mol}.xyz") != matching_rows.loc[mol, "xtb_sha256"]:
            raise ValueError(f"xTB source changed: {mol}")
    ensemble_path = root / "manifests/final_ensemble_manifest.json"
    entry = json.loads(ensemble_path.read_text())["models"][args.model]
    members = entry["members"]
    if len(members) != 5 or any(m["status"] != "valid" for m in members):
        raise ValueError("Expected all five original fixed-seed members")
    device = torch.device(args.device)
    # Load the prescribed coordinate-model checkpoints. Other model types cannot be substituted into
    # this particular experiment.
    torch.set_num_threads(max(1, min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))))
    models = []
    for member in members:
        path = root / member["artifact"]
        if sha256_file(path) != member["artifact_sha256"]:
            raise ValueError(f"Checkpoint changed: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if object_sha256(checkpoint["cfg"]) != member["config_sha256"]:
            raise ValueError("Frozen configuration mismatch")
        cfg = TrainConfig(**checkpoint["cfg"])
        if cfg.regime != "A" or cfg.cutoff != 5.0:
            raise ValueError("Initial study only authorizes coordinate-only models")
        model = build_model(cfg)
        model.load_state_dict(checkpoint["model"], strict=True)
        models.append(model.to(device).eval())
    out.mkdir(parents=True)
    start = time.monotonic()
    data, geometry_hash = condition_data(table, ids, Path(args.dft_dir), Path(args.geometry_root) / "xyz", args.condition, args.replicate)
    preprocessing_seconds = time.monotonic() - start
    if device.type == "cuda":
        # Time the member predictions and examine the numerical outputs before calculating the
        # comparison metrics.
        torch.cuda.synchronize()
    start = time.monotonic()
    arrays = predict(models, data, args.batch_size, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    _validate_prediction_arrays(arrays, args.model, 5, len(ids))
    for key in PREDICTION_HEADS:
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"Nonfinite {key}")
    if not np.allclose(arrays["ct_probability"].sum(-1), 1.0, atol=1e-6):
        raise ValueError("CT probabilities do not sum to one")
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if arrays["molecule_ids"].tolist() != ids:
        raise ValueError("Prediction ID ordering changed")
    reproduction = []
    if args.condition in ("dft", *protocol["negative_controls"]):
        for i, member in enumerate(members):
            path = root / member["validation_predictions"]
            # Align the stored predictions by molecule ID to check the reference condition and write
            # the resulting metrics.
            if sha256_file(path) != member["validation_predictions_sha256"]:
                raise ValueError("Stored validation output changed")
            with np.load(path, allow_pickle=False) as saved:
                lookup = {name: j for j, name in enumerate(saved["molecule_ids"].astype(str))}
                ix = [lookup[m] for m in ids]
                expected = np.stack([saved[f"{s}_prediction"][ix] for s in C.SOLVENTS], axis=1)
            observed = arrays["energy_prediction"][i]
            difference = float(np.max(np.abs(expected - observed)))
            reproduction.append({"seed": member["seed"], "max_difference_eV": difference})
            if not np.allclose(expected, observed, atol=1e-5, rtol=1e-5):
                raise RuntimeError(f"Baseline/rigid-motion reproduction failed: {difference}")
    np.savez_compressed(out / "predictions.npz", **arrays)
    metrics = evaluate_arrays(arrays, entry["validation_calibration"]["epistemic_variance_scale"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    # Save the configuration, geometry fingerprints and timing scope. The inference time here
    # excludes the cost of preparing the coordinates.
    record = {"status": "complete", "scope": "validation_only", "test_information_used": False,
              "created_utc": datetime.now(timezone.utc).isoformat(), "model": args.model,
              "condition": args.condition, "replicate": args.replicate, "smoke_limit": args.limit,
              "batch_size": args.batch_size,
              "n": len(ids), "excluded_unmatched_validation": len(split["val"]) - len(set(split["val"]) & matched),
              "protocol_sha256": sha256_file(protocol_path), "ensemble_sha256": sha256_file(ensemble_path),
              "geometry_sha256": geometry_hash, "geometry_matching_sha256": sha256_file(matched_path),
              "predictions_sha256": sha256_file(out / "predictions.npz"),
              "preprocessing_seconds": preprocessing_seconds, "ensemble_inference_seconds": elapsed,
              "timing_scope": "Five-member inference; excludes checkpoint loading and geometry optimization; not a complete screening cost benchmark.",
              "energy_reproduction": reproduction, "torch": torch.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name() if device.type == "cuda" else str(device),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "code_hashes": {str(p.relative_to(C.REPO_ROOT)): sha256_file(p) for folder in ("revision", "tmqmg_es") for p in (C.REPO_ROOT / folder).rglob("*.py") if "baseline" not in p.parts}}
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"model": args.model, "condition": args.condition, "n": len(ids), "seconds": elapsed, "energy_reproduction": reproduction}, indent=2), flush=True)


if __name__ == "__main__":
    # Read the paths, condition and replicate for the requested run.
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--dft-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["painn_3d", "schnet_3d"], required=True)
    parser.add_argument("--condition", default="dft")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
