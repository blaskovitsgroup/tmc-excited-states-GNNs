"""Native optimizer smokes and guarded training of frozen architecture controls."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from revision.architecture_controls import load_protocol, make_config
from revision.audit_model_capacity import capacity
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.losses import MultiTaskLoss
from tmqmg_es.train.trainer import (_ct_class_weights, build_model, make_datasets, pick_device,
                                   set_reproducible_seed, train)


def cache_gate(root, cfg, protocol):
    kind = "xyz" if cfg.regime == "A" else cfg.natqg_type
    path = root / "revision/results/architecture_cache_audit" / f"{kind}.json"
    receipt = json.loads(path.read_text())
    # Require an audit of the full development inputs, including target masks and coordinate sources.
    if (receipt["status"] != "passed" or receipt["smoke"] or receipt["test_data_used"]
            or receipt["counts"] != protocol["counts"] or receipt["ids_sha256"] != protocol["ids_sha256"]
            or receipt["protocol_sha256"] != sha256_file(root / "revision/protocol_architecture.json")
            or not receipt["all_cache_targets_and_masks_checked"] or not receipt["all_geometry_sources_verified"]
            or receipt["independent_networkx_replay"] != (kind != "xyz")):
        raise ValueError("Full architecture input audit has not passed")
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(path.with_suffix(".sources.json")) != receipt["source_records_sha256"]:
        raise ValueError("Input-source record changed after audit")
    for relative, digest in receipt["cache_files_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Audited training cache has changed")
    execution = root / "revision/executions/architecture_prepare_smoke_fix_20261014"
    if sha256_file(execution / "source_manifest.json") != receipt["source_manifest_sha256"]:
        raise ValueError("Cache audit execution manifest differs")
    for item in json.loads((execution / "source_manifest.json").read_text())["files"]:
        if sha256_file(execution / item["path"]) != item["sha256"]:
            raise ValueError("Cache audit execution source changed")
    return {"kind": kind, "receipt_sha256": sha256_file(path), "cache_files_sha256": receipt["cache_files_sha256"]}


def main(args):
    root = args.project_root.resolve()
    protocol = load_protocol(root)
    candidates = [r for r in protocol["conditions"] if r["condition"]["name"] == args.condition]
    if len(candidates) != 1:
        raise ValueError("Unspecified architecture control")
    record = candidates[0]
    # Load the predefined comparison and seed, then check its inputs before building the model.
    cfg = make_config(root, record["condition"], args.seed)
    checked = cache_gate(root, cfg, protocol)
    set_reproducible_seed(cfg.seed)
    model = build_model(cfg)
    # Compare the network with its own recorded parameter count. Counts can differ across conditions.
    if capacity(model) != record["capacity"]:
        raise ValueError("Native architecture differs from frozen parameter counts")
    protocol_hash = sha256_file(root / "revision/protocol_architecture.json")
    if not args.smoke:
        for candidate in protocol["conditions"]:
            # Require a successful short optimizer check for every condition before starting a full fit.
            smoke = root / "revision/results/architecture_optimizer_smoke" / f"{candidate['condition']['name']}.json"
            receipt = json.loads(smoke.read_text())
            if (receipt["status"] != "passed" or receipt["protocol_sha256"] != protocol_hash
                    or receipt["condition"] != candidate["condition"] or not receipt["all_heads_finite"]
                    or receipt["n_states"] != 30 or receipt["test_data_used"] or receipt["n_steps"] != 2
                    or receipt["seed"] != protocol["seeds"][0] or not receipt["trained_weights_discarded"]):
                raise ValueError("Every architecture condition requires a passed native optimizer smoke")
        out = Path(cfg.out_dir)
        if out.exists():
            raise RuntimeError("Refusing to overwrite an architecture training run")
        out.mkdir(parents=True)
        (out / "revision_initialization.json").write_text(json.dumps({
            "protocol_sha256": protocol_hash, "condition": record["condition"], "test_data_used": False,
            "initialization": "scratch", "cache_audit": checked, "config": asdict(cfg)}, indent=2) + "\n")
        # Discard the model used to count parameters. The shared trainer builds the model it will fit.
        del model
        train(cfg)
        return
    if args.seed != protocol["seeds"][0]:
        raise ValueError("Optimizer smoke seed is fixed")
    out = root / "revision/results/architecture_optimizer_smoke" / f"{args.condition}.json"
    if out.exists():
        raise RuntimeError("Optimizer smoke record already exists")
    table, split = load_development(root)
    fingerprint = json.loads(Path(cfg.data_fingerprint_file).read_text())
    datasets = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
    device = pick_device()
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = MultiTaskLoss(cfg.loss_weights, ct_class_weights=_ct_class_weights(table, split["train"]).to(device)).to(device)
    losses = []
    # Try optimizer steps on a small training slice. A nonfinite loss or gradient stops the run.
    for batch in DataLoader(datasets["train"][:512], batch_size=cfg.batch_size, shuffle=False):
        # Clear gradients left by the previous batch so that this update uses only the current batch.
        optimizer.zero_grad(set_to_none=True)
        batch = batch.to(device)
        loss, _ = loss_fn(model(batch), batch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite optimizer smoke loss")
        # Differentiate the batch loss with respect to the trainable weights. The optimizer uses
        # these gradients for the next update.
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
            raise ValueError("Nonfinite optimizer smoke gradient")
        # Limit the size of the combined gradient before the optimizer step so a single batch cannot
        # produce an arbitrarily large gradient.
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        losses.append(float(loss.detach()))
    model.eval()
    # Check every prediction head on validation molecules. This short run saves diagnostics and discards its weights.
    batch = next(iter(DataLoader(datasets["val"][:32], batch_size=32))).to(device)
    # Produce predictions with gradient tracking switched off. This pass reads the fitted weights
    # without updating them.
    with torch.inference_mode():
        outputs = model(batch)
    if any(not torch.isfinite(v).all() for heads in outputs.values() for v in heads.values()):
        raise ValueError("Nonfinite optimizer smoke prediction")
    if any(outputs[s]["E"].shape != (32, 30) or outputs[s]["logf"].shape != (32, 30) for s in C.SOLVENTS):
        raise ValueError("Wrong state count in optimizer smoke")
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "passed", "protocol_sha256": protocol_hash, "condition": record["condition"],
              "seed": cfg.seed, "n_steps": len(losses), "losses": losses, "all_heads_finite": True,
              "n_states": 30, "trained_weights_discarded": True, "test_data_used": False,
              "capacity": capacity(model), "cache_audit": checked, "config_sha256": object_sha256(asdict(cfg)),
              "source_manifest_sha256": sha256_file(C.REPO_ROOT / "source_manifest.json"),
              "torch": torch.__version__, "device": str(device), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"condition": args.condition, "status": "passed", "losses": losses}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
