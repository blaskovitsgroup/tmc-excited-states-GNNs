"""Explicit revision wrapper around the tested original training loop."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.losses import MultiTaskLoss
from tmqmg_es.train.trainer import (TrainConfig, _ct_class_weights, build_model, initialize_revision_weights,
                                   make_datasets, pick_device, set_reproducible_seed, train)


# The small optimizer trial builds a seeded model and checks that a training batch can produce a
# usable loss and gradient update.
def optimizer_smoke(root, table, split, fingerprint, cfg, condition):
    set_reproducible_seed(cfg.seed)
    device = pick_device()
    datasets = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
    model = build_model(cfg)
    initialize_revision_weights(model, cfg)
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = MultiTaskLoss(cfg.loss_weights, ct_class_weights=_ct_class_weights(table, split["train"]).to(device)).to(device)
    losses = []
    # Try optimizer updates on a small slice of training molecules before the full run.
    for batch in DataLoader(datasets["train"][:512], batch_size=cfg.batch_size, shuffle=False):
        batch = batch.to(device)
        # Clear gradients left by the previous batch so that this update uses only the current batch.
        optimizer.zero_grad(set_to_none=True)
        loss, _ = loss_fn(model(batch), batch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite smoke loss")
        # Differentiate the batch loss with respect to the trainable weights. The optimizer uses
        # these gradients for the next update.
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError("Nonfinite smoke gradient")
        # Limit the size of the combined gradient before the optimizer step so a single batch cannot
        # produce an arbitrarily large gradient.
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    # Record the trial's numerical results so the full fit can verify that this configuration worked
    # on the compute system.
    batch = next(iter(DataLoader(datasets["val"][:32], batch_size=32))).to(device)
    with torch.inference_mode():
        outputs = model(batch)
    if any(not torch.isfinite(value).all() for heads in outputs.values() for value in heads.values()):
        raise ValueError("Nonfinite smoke output")
    record = {"status": "passed", "condition": condition, "losses": losses, "n_steps": len(losses),
              "all_heads_finite": True, "n_states": outputs["acetone"]["E"].shape[-1],
              "trained_weights_discarded": True, "test_data_used": False}
    path = root / "revision/results" / f"xtb_optimizer_smoke_{condition}.json"
    if path.exists():
        raise RuntimeError("Smoke record already exists")
    path.write_text(json.dumps(record, indent=2) + "\n")


# Resolve the requested seed and training condition into a configuration with the prescribed xTB data
# paths.
def make_config(root, condition, seed, protocol):
    ensemble_path = root / "manifests/final_ensemble_manifest.json"
    entry = json.loads(ensemble_path.read_text())["models"]["painn_3d"]
    # Find the original PaiNN ensemble member that used this seed.
    members = [m for m in entry["members"] if m["seed"] == seed]
    if len(members) != 1 or condition not in protocol["conditions"] or seed not in protocol["seeds"]:
        raise ValueError("Unspecified initialization or seed")
    member = members[0]
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if member["status"] != "valid" or sha256_file(root / member["artifact"]) != member["artifact_sha256"]:
        raise ValueError("Original checkpoint provenance mismatch")
    # Both conditions use xTB geometries. Fine-tuning uses a learning rate ten times smaller than training from scratch.
    cfg = TrainConfig(model_id="painn_3d", backbone="painn", regime="A", seed=seed,
                      confirmatory=False, study_status="revision_r1_geometry", resume=False,
                      lr=2e-4 if condition == "scratch" else 2e-5,
                      cache_dir=str(root / "revision/cache/xtb_training"),
                      development_table=str(root / "outputs/phase1/development_cleaned.parquet"),
                      development_split=str(root / "outputs/phase1/splits/development.json"),
                      data_fingerprint_file=str(root / "revision/data/xtb_training_fingerprint.json"),
                      out_dir=str(root / "revision/results/xtb_training" / f"{condition}_seed{seed}"))
    # Only fine-tuning starts from the weights of the matching original model.
    if condition == "fine_tune":
        cfg.initial_checkpoint = str(root / member["artifact"])
        cfg.initial_checkpoint_sha256 = member["artifact_sha256"]
    for key, value in protocol["budget"].items():
        field = "grad_clip" if key == "gradient_clip" else key
        if getattr(cfg, field) != value:
            raise ValueError(f"Training budget mismatch: {field}")
    return cfg


# Verify the matched geometry records and prepare the development inputs expected by this experiment.
def inputs(root, protocol):
    table, split = load_development(root)
    xyz = root / "revision/data/tmQM_2024/xyz"
    if C.XYZ_DIR.resolve() != xyz.resolve():
        raise ValueError("TMQMG_XYZ_DIR must point to the isolated matched xTB coordinates before Python starts")
    matched_path = xyz.parent / "matched_geometries.csv"
    if sha256_file(matched_path) != protocol["xyz_matching_sha256"]:
        raise ValueError("Matched geometry manifest changed")
    matched = pd.read_csv(matched_path).set_index("id", verify_integrity=True)
    # Check each development molecule against the record of matched xTB geometries.
    for molecule_id in table.index:
        if sha256_file(xyz / f"{molecule_id}.xyz") != matched.loc[molecule_id, "xtb_sha256"]:
            raise ValueError(f"xTB coordinate changed: {molecule_id}")
    fingerprint = json.loads((root / "outputs/phase1/data_fingerprint.json").read_text())
    fingerprint.update(revision_geometry="matched_GFN2_xTB", xyz_matching_sha256=sha256_file(matched_path),
                       original_fingerprint_sha256=sha256_file(root / "outputs/phase1/data_fingerprint.json"))
    return table, split, fingerprint


# Choose whether this invocation prepares the cache, checks the optimizer on a small trial or starts
# a full training run.
def main(args):
    root = args.project_root.resolve()
    if root.name != "V3_After_Rev":
        raise ValueError("Revision output root must be V3_After_Rev")
    protocol_path = root / "revision/protocol_xtb_training.json"
    protocol = json.loads(protocol_path.read_text())
    if sha256_file(protocol_path) != sha256_file(C.REPO_ROOT / "revision/protocol_xtb_training.json"):
        raise ValueError("Execution snapshot protocol differs from project protocol")
    table, split, fingerprint = inputs(root, protocol)
    cfg = make_config(root, "scratch" if args.prepare else args.condition,
                      protocol["seeds"][0] if args.prepare else args.seed, protocol)
    fingerprint_path = Path(cfg.data_fingerprint_file)
    # Build the inputs that subsequent training jobs will reuse.
    if args.prepare:
        if fingerprint_path.exists():
            raise RuntimeError("Geometry training cache has already been prepared")
        fingerprint_path.write_text(json.dumps(fingerprint, indent=2) + "\n")
        # Record the prepared dataset sizes and fingerprints, or run the requested short optimizer
        # check.
        datasets = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
        if len(datasets["train"]) != 59417 or len(datasets["val"]) != 7431:
            raise ValueError("xTB cache lost development molecules")
        record = {"status": "complete", "n_train": 59417, "n_validation": 7431, "test_data_used": False,
                  "fingerprint_sha256": sha256_file(fingerprint_path), "protocol_sha256": sha256_file(protocol_path)}
        (root / "revision/data/xtb_cache_ready.json").write_text(json.dumps(record, indent=2) + "\n")
        return
    if json.loads(fingerprint_path.read_text()) != fingerprint:
        raise ValueError("xTB training fingerprint changed")
    ready = json.loads((root / "revision/data/xtb_cache_ready.json").read_text())
    if ready["status"] != "complete" or ready["fingerprint_sha256"] != sha256_file(fingerprint_path):
        raise ValueError("xTB training cache is not ready")
    if args.smoke:
        optimizer_smoke(root, table, split, fingerprint, cfg, args.condition)
        return
    # Require the short optimizer checks before the full fit.
    for condition in protocol["conditions"]:
        smoke = json.loads((root / "revision/results" / f"xtb_optimizer_smoke_{condition}.json").read_text())
        if smoke["status"] != "passed" or smoke["n_states"] != 30:
            raise ValueError("Geometry training optimizer controls have not passed")
    out = Path(cfg.out_dir)
    if out.exists():
        raise RuntimeError("Refusing to overwrite a geometry training run")
    out.mkdir(parents=True)
    initialization = {"protocol_sha256": sha256_file(protocol_path), "condition": args.condition,
                      "test_data_used": False, "initial_checkpoint": cfg.initial_checkpoint,
                      "initial_checkpoint_sha256": cfg.initial_checkpoint_sha256, "config": asdict(cfg)}
    (out / "revision_initialization.json").write_text(json.dumps(initialization, indent=2) + "\n")
    # Fit one ensemble member using the xTB configuration checked above.
    train(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--condition", choices=["scratch", "fine_tune"])
    parser.add_argument("--seed", type=int)
    main(parser.parse_args())
