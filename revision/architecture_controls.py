"""Frozen readout/capacity controls, separate from geometry and tuning studies."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from revision.audit_model_capacity import capacity
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.losses import DEFAULT_WEIGHTS
from tmqmg_es.train.trainer import FROZEN_SEEDS, MODEL_SPECS, TrainConfig, _validate_config, build_model


# Enumerate the readout and capacity controls. These are explicit alternatives the experiment will
# fit and compare.
def conditions():
    rows = []
    # Compare two ways of pooling atom features at the same graph width and depth.
    for model in ("graph_baseline", "graph_unatq", "graph_dnatq"):
        for readout in ("mean", "metal_attention"):
            rows.append(dict(name=f"{model}_{readout}", model=model, readout=readout, hidden=192, graph_layers=3))
    for model in ("schnet_3d", "painn_3d"):
        rows.append(dict(name=f"{model}_mean", model=model, readout="mean", hidden=192, graph_layers=3))
    # The capacity comparison uses different widths for the graph models and SchNet.
    for model, hidden in (("graph_baseline", 308), ("graph_unatq", 308), ("graph_dnatq", 308), ("schnet_3d", 301)):
        rows.append(dict(name=f"{model}_matched_capacity", model=model, readout="metal_attention", hidden=hidden, graph_layers=5))
    for kind in ("baseline", "unatq", "dnatq"):
        model = f"painn_{kind}_fusion"
        rows.append(dict(name=f"{model}_metal_attention", model=model, readout="metal_attention", hidden=192, graph_layers=3))
    return rows


# Translate one allowed condition into the trainer's settings, including its hidden width, graph
# layers, input cache and output directory.
def make_config(root, condition, seed):
    # Require a model and seed that belong to the planned comparison.
    if condition not in conditions() or seed not in FROZEN_SEEDS:
        raise ValueError("Unspecified architecture condition/seed")
    model = condition["model"]
    # Translate the named experiment into the model settings and development split the trainer will use.
    cfg = TrainConfig(model_id=model, **MODEL_SPECS[model], seed=seed, confirmatory=False,
                      study_status="revision_r1_architecture", resume=False,
                      hidden=condition["hidden"], natqg_layers=condition["graph_layers"],
                      revision_readout=condition["readout"],
                      cache_dir=str(root / "revision/cache/architecture"),
                      development_table=str(root / "outputs/phase1/development_cleaned.parquet"),
                      development_split=str(root / "outputs/phase1/splits/development.json"),
                      data_fingerprint_file=str(root / "outputs/phase1/data_fingerprint.json"),
                      out_dir=str(root / "revision/results/architecture_training" / f"{condition['name']}_seed{seed}"))
    _validate_config(cfg)
    return cfg


# Load the frozen specification and check that its settings and files still agree with the code used
# to launch the run.
def load_protocol(root):
    path = root / "revision/protocol_architecture.json"
    protocol = json.loads(path.read_text())
    if (protocol["status"] != "frozen_before_training" or protocol["test_inference_authorized"]
            or protocol["seeds"] != list(FROZEN_SEEDS)
            or [r["condition"] for r in protocol["conditions"]] != conditions()):
        raise ValueError("Invalid architecture protocol")
    # Verify that the inputs are the same files used to define this calculation.
    for relative, expected in protocol["input_sha256"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"Changed architecture input: {relative}")
    for record in protocol["conditions"]:
        cfg = asdict(make_config(root, record["condition"], FROZEN_SEEDS[0]))
        for key in ("cache_dir", "development_table", "development_split", "data_fingerprint_file", "out_dir"):
            cfg[key] = str(Path(cfg[key]).relative_to(root))
        if cfg != record["configuration_first_seed_relative_paths"]:
            raise ValueError("Training configuration differs from frozen architecture protocol")
    snapshot = C.REPO_ROOT / "source_manifest.json"
    if snapshot.exists():
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(path) != sha256_file(C.REPO_ROOT / "revision/protocol_architecture.json"):
            raise ValueError("Execution snapshot protocol mismatch")
        for item in json.loads(snapshot.read_text())["files"]:
            if sha256_file(C.REPO_ROOT / item["path"]) != item["sha256"]:
                raise ValueError("Immutable architecture execution source changed")
    return protocol


# Build the protocol by walking through each condition, recording its training configuration and the
# evidence used for the comparison.
def freeze(root):
    out = root / "revision/protocol_architecture.json"
    if root.name != "V3_After_Rev" or out.exists():
        raise ValueError("Wrong root or architecture protocol already frozen")
    _, split = load_development(root)
    records = []
    # Build each candidate before training to record its actual parameter count.
    for condition in conditions():
        cfg = make_config(root, condition, FROZEN_SEEDS[0])
        counts = capacity(build_model(cfg))
        config = asdict(cfg)
        for key in ("cache_dir", "development_table", "development_split", "data_fingerprint_file", "out_dir"):
            config[key] = str(Path(config[key]).relative_to(root))
        records.append({"condition": condition, "configuration_first_seed_relative_paths": config, "capacity": counts})
    files = ["outputs/phase1/data_fingerprint.json", "outputs/phase1/development_cleaned.parquet",
             "outputs/phase1/splits/development.json", "revision/protocol_test_eligibility.json",
             "revision/data/tmQM_2024/matched_geometries.csv", "manifests/final_ensemble_manifest.json",
             "revision/results/original_model_capacity.json"]
    # Record the validity rules and source fingerprints alongside the designs. These tell later
    # stages what counts as an acceptable completed fit.
    record = {"status": "frozen_before_training", "created_utc": datetime.now(timezone.utc).isoformat(),
              "study": "revision_r1_architecture", "scope": "training_validation_only", "test_inference_authorized": False,
              "seeds": list(FROZEN_SEEDS), "conditions": records, "new_fits": len(records) * len(FROZEN_SEEDS),
              "input_sha256": {p: sha256_file(root / p) for p in files},
              "ids_sha256": {p: object_sha256(split[p]) for p in ("train", "val")},
              "counts": {p: len(split[p]) for p in ("train", "val")},
              "targets": "All 30 energies and log(1+f) values in both environments; all original regional, band, visible-CT and visible-NTO labels with unchanged masks. CT/NTO are not state-resolved.",
              "effective_loss_weights": DEFAULT_WEIGHTS,
              "training": "Original AdamW, batch 256, lr 0.0002, weight decay 0.00001, maximum 300 epochs, warmup 5, early-stopping patience 40/min_delta 0.0001, scheduler patience 10, gradient clipping 5.0. Same energy-only validation checkpoint rule; no new tuning.",
              "validity": "Audit every completed fixed seed and every selected validation head. Selected energy predictions must be finite and in (0,15] eV. Preserve failures; no seed replacement or error-based exclusion. Freeze membership/calibration after all five seeds terminate; require at least four technically valid members before test evaluation.",
              "anchors": "Reuse original five-seed checkpoints as documented anchors, with the verified historical configuration-hash mapping where needed. No retraining of unchanged anchors. No previous checkpoint initializes a new condition.",
              "inputs": "Original DFT XYZ and original Connectivity/u-NatQ/d-NatQ features; new development-only caches. Attributed metal indices come from graph atomic numbers, not assumed XYZ order. Exclude root GML target_* fields from model inputs.",
              "cache_gate": "Rebuild and independently audit all 66848 development records for each input type: XYZ hashes/composition/metal, NetworkX versus parser node and directed-edge features, IDs/charge, all labels/masks and cache tensors. No test IDs. Native optimizer/all-head smoke for every condition before training.",
              "comparisons": [
                  "Common mean pooling across graph and coordinate models at original widths/depths; graph mean+sum versus mean isolates removal of size-dependent pooling together with its conditioning dimension.",
                  "Common mean+metal+attention pooling across graph and coordinate models at original widths/depths; not yet depth/capacity matched.",
                  "Five-layer common-attention models with total parameter counts nearest the original PaiNN 2922446 anchor. Widths chosen from parameter counts only, never validation/test scores; depth and capacity change together.",
                  "Hybrid graph mean+sum replaced by intensive metal-attention; coordinate branch retained. This changes readout information and parameter count, so it does not isolate sum pooling alone."],
              "limitations": "Equal counts do not imply equal expressiveness, equal optimization difficulty or equal wall time. Same seeds do not imply identical random draws for layers of different shapes. Earlier benchmark exposure remains disclosed; new comparisons are revision experiments, not a fresh confirmatory benchmark.",
              "source_sha256": {str(p.relative_to(root)): sha256_file(p) for p in [Path(__file__), root / "revision/readout_models.py", root / "tmqmg_es/train/trainer.py"]}}
    out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"path": str(out), "sha256": sha256_file(out), "conditions": len(records), "fits": record["new_fits"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", required=True)
    freeze(C.REPO_ROOT)
