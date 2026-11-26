"""Guarded matched-topology training using the unchanged original trainer."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from revision.audit_model_capacity import capacity
from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file, object_sha256
from tmqmg_es.train import trainer
from tmqmg_es.train.losses import MultiTaskLoss


# Turn a permitted graph condition and seed into a training configuration with its own cache and run
# directory.
def configuration(root, protocol, condition, seed):
    if condition not in protocol["conditions"] or seed not in protocol["seeds"]:
        raise ValueError("Unspecified topology condition or seed")
    cache = root / "revision/data/cheap_topology_training"
    # Start from the common settings so each graph condition uses the planned training recipe.
    payload = dict(protocol["configuration_template"])
    payload.update(seed=seed, cache_dir=str(cache), natqg_root=str(cache),
                   development_table=str(cache / "development.parquet"),
                   development_split=str(cache / "split.json"),
                   data_fingerprint_file=str(cache / "fingerprint.json"),
                   out_dir=str(root / "revision/results/cheap_topology_training" / f"{condition}_seed{seed}"))
    cfg = trainer.TrainConfig(**payload)
    trainer._validate_config(cfg)
    return cfg


@contextmanager
# Supply a replacement dataset loader that returns the audited graph examples. Check the requested
# split before it can use those examples.
def cached_factory(datasets, protocol):
    original = trainer.make_datasets

    # Check molecule membership and ordering before returning the cached graphs.
    def factory(cleaned, split, cfg, root, source_fingerprint):
        if split != protocol["partition_ids"] or cfg.subset is not None:
            raise ValueError("Trainer requested a different topology subset")
        if set(cleaned.id) != set(split["train"] + split["val"]):
            raise ValueError("Trainer table differs from topology subset")
        for part in ("train", "val"):
            if [g.mol_id for g in datasets[part]] != split[part]:
                raise ValueError("Cached dataset IDs differ")
        return datasets

    # Use the matched graphs in the shared trainer. Restore its normal loader when the fit ends.
    trainer.make_datasets = factory
    # Restore the trainer's ordinary dataset loader when the temporary replacement ends.
    try:
        yield
    finally:
        trainer.make_datasets = original


# Verify the source and prescribed study configuration before reading any prepared graph files.
def main(args):
    root = args.project_root.resolve()
    if root.name != "V3_After_Rev":
        raise ValueError("Wrong root")
    snapshot = C.REPO_ROOT / "source_manifest.json"
    for item in json.loads(snapshot.read_text())["files"]:
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(C.REPO_ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Execution source changed")
    protocol_path = root / "revision/protocol_cheap_topology_design.json"
    protocol_hash = sha256_file(protocol_path)
    if protocol_hash != sha256_file(C.REPO_ROOT / "revision/protocol_cheap_topology_design.json"):
        raise ValueError("Snapshot design differs")
    protocol = json.loads(protocol_path.read_text())
    cfg = configuration(root, protocol, args.condition, args.seed)
    cache = Path(cfg.cache_dir)
    prep_path, replay_path = cache / "preparation.json", cache / "reload_audit.json"
    # Match the cache preparation and independent replay records to their fingerprints before
    # deserializing the datasets.
    prep, replay = (json.loads(p.read_text()) for p in (prep_path, replay_path))
    # Check the preparation and replay records before using these cached graphs.
    if (prep["status"] != "passed_full_matched_dataset_preparation"
            or replay["status"] != "passed_full_serialized_cache_replay"
            or prep["protocol_sha256"] != protocol_hash
            or replay["protocol_sha256"] != protocol_hash
            or replay["preparation_sha256"] != sha256_file(prep_path)
            or prep["execution_source_manifest_sha256"] != sha256_file(snapshot)
            or replay["script_sha256"] != sha256_file(C.REPO_ROOT / "revision/audit_cheap_topology_cache.py")
            or prep["test_data_used"] or replay["test_data_used"]):
        raise ValueError("Matched cache gates failed")
    for name, digest in prep["metadata_sha256"].items():
        if sha256_file(cache / name) != digest:
            raise ValueError("Prepared metadata changed")
    for name, digest in prep["cache_sha256"].items():
        if sha256_file(cache / f"{name}.pt") != digest:
            raise ValueError("Prepared cache changed")
    datasets = torch.load(cache / f"{args.condition}.pt", map_location="cpu", weights_only=False)
    gate = {"protocol_sha256": protocol_hash, "replay_sha256": sha256_file(replay_path),
            "source_sha256": sha256_file(snapshot)}
    # For a full fit, first require successful short training trials for the prescribed conditions.
    smoke_dir = root / "revision/results/cheap_topology_optimizer_smoke"
    if not args.smoke:
        capacities = []
        for condition in protocol["conditions"]:
            receipt = json.loads((smoke_dir / f"{condition}.json").read_text())
            if (receipt["status"] != "passed" or receipt["gate"] != gate
                    or receipt["steps"] != 2 or receipt["seed"] != protocol["seeds"][0]
                    or receipt["condition"] != condition
                    or receipt["config_sha256"] != object_sha256(asdict(configuration(
                        root, protocol, condition, protocol["seeds"][0])))
                    or not receipt["weights_discarded"]):
                raise ValueError("Both native optimizer smokes must pass")
            capacities.append(receipt["capacity"])
        # Record that this run starts from scratch and invoke the shared trainer using the verified
        # datasets.
        if capacities[0] != capacities[1]:
            raise ValueError("Matched conditions have different model capacities")
        out = Path(cfg.out_dir)
        if out.exists():
            raise RuntimeError("Training output exists; preserve and reconcile")
        out.mkdir(parents=True)
        (out / "topology_initialization.json").write_text(json.dumps({
            "condition": args.condition, "gate": gate, "config": asdict(cfg),
            "initialization": "scratch", "test_inference_authorized": False,
        }, indent=2) + "\n")
        with cached_factory(datasets, protocol):
            # Run the shared training loop with the matched graph loader in place.
            trainer.train(cfg)
        return
    if args.seed != protocol["seeds"][0] or not torch.cuda.is_available():
        raise ValueError("Native smoke requires fixed first seed and CUDA")
    out = smoke_dir / f"{args.condition}.json"
    if out.exists():
        # For a trial run, build the model and optimizer, run a batch through forward and backward
        # passes, and check that the model can update.
        raise RuntimeError("Optimizer smoke output exists")
    trainer.set_reproducible_seed(cfg.seed)
    model = trainer.build_model(cfg).cuda().train()
    import pandas as pd
    table = pd.read_parquet(cfg.development_table)
    loss_fn = MultiTaskLoss(cfg.loss_weights, ct_class_weights=trainer._ct_class_weights(
        table, protocol["partition_ids"]["train"]).cuda()).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    losses = []
    # Check optimizer updates on a small slice of training molecules.
    for batch in DataLoader(datasets["train"][:512], batch_size=256, shuffle=False):
        # Clear gradients left by the previous batch so that this update uses only the current batch.
        optimizer.zero_grad(set_to_none=True)
        batch = batch.cuda()
        loss, _ = loss_fn(model(batch), batch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite smoke loss")
        # Differentiate the batch loss with respect to the trainable weights. The optimizer uses
        # these gradients for the next update.
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError("Nonfinite smoke gradients")
        # Limit the size of the combined gradient before the optimizer step so a single batch cannot
        # produce an arbitrarily large gradient.
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        losses.append(float(loss.detach()))
    # Evaluate the trial outputs and write the evidence that the later full training job will check.
    model.eval()
    # Check the prediction values and shapes on one validation batch.
    batch = next(iter(DataLoader(datasets["val"][:32], batch_size=32))).cuda()
    # Produce predictions with gradient tracking switched off. This pass reads the fitted weights
    # without updating them.
    with torch.no_grad():
        outputs = model(batch)
    if any(not torch.isfinite(v).all() for heads in outputs.values() for v in heads.values()):
        raise ValueError("Nonfinite smoke heads")
    if any(outputs[s]["E"].shape != (32, 30) or outputs[s]["logf"].shape != (32, 30)
           for s in C.SOLVENTS):
        raise ValueError("Wrong state count")
    smoke_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "status": "passed", "condition": args.condition, "gate": gate,
        "steps": len(losses), "losses": losses, "seed": cfg.seed,
        "weights_discarded": True, "capacity": capacity(model),
        "config_sha256": object_sha256(asdict(cfg)), "device": torch.cuda.get_device_name(),
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
