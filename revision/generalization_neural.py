"""Frozen inner-only neural configurations and discarded optimizer smokes."""

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from revision.audit_generalization_caches import EXECUTION, SOURCE
from revision.audit_model_capacity import capacity
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_inputs import PROTOCOL, PROTOCOL_HASH, load_inner, write_json
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.losses import DEFAULT_WEIGHTS, MultiTaskLoss
from tmqmg_es.train.trainer import (MODEL_SPECS, TrainConfig, _ct_class_weights, _validate_config,
                                   build_model, make_datasets, pick_device, set_reproducible_seed)

HEAD_WIDTHS = {"E": 30, "logf": 30, "band_logits": 3, "peak_E": 3,
               "peak_f": 3, "sigma": 3, "ct_logits": 4, "mfrac": 2}


def protocol_config(root):
    path = root / PROTOCOL
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or sha256_file(path) != PROTOCOL_HASH:
        raise ValueError("Wrong project or changed generalization protocol")
    return json.loads(path.read_text())


def make_config(root, study, condition, seed, protocol=None):
    protocol = protocol if protocol is not None else protocol_config(root)
    if (study not in protocol["studies"] or not protocol["studies"][study]["new_training_required"]
            or condition not in protocol["neural_models"] or seed not in protocol["seeds"]):
        raise ValueError("Unspecified generalization study/model/seed or reused full-data anchor")
    spec = protocol["neural_models"][condition]
    training = protocol["neural_training"]
    if training["loss_weights"] != DEFAULT_WEIGHTS or training["radial_basis_functions"] != 50:
        raise ValueError("Original loss/RBF settings changed")
    inputs = root / "revision/data/generalization" / study
    # Preserve the original PaiNN initialization path; only the graph controls
    # require the alternate readout implementation used in matched-capacity fits.
    readout = None if condition == "painn_3d" else spec["readout"]
    return TrainConfig(
        model_id=spec["model_id"], **MODEL_SPECS[spec["model_id"]], seed=seed,
        confirmatory=False, study_status="revision_r1_generalization", resume=False,
        hidden=spec["hidden"], n_interactions=5,
        natqg_layers=3 if condition == "painn_3d" else spec["layers"], revision_readout=readout,
        cond_dim=training["conditioning_dimension"], cutoff=training["coordinate_cutoff_A"],
        batch_size=training["batch_size"], lr=training["learning_rate"],
        weight_decay=training["weight_decay"], epochs=training["maximum_epochs"],
        patience=training["early_stopping_patience"], min_delta=training["min_delta"],
        scheduler_patience=training["scheduler_patience"], warmup_epochs=training["warmup_epochs"],
        dropout=training["dropout"], grad_clip=training["gradient_clip"],
        cache_dir=str(root / "revision/cache/generalization" / study),
        development_table=str(inputs / "development.parquet"), development_split=str(inputs / "split.json"),
        data_fingerprint_file=str(inputs / "data_fingerprint.json"),
        out_dir=str(root / "revision/results/generalization_training" / study / f"{condition}_seed{seed}"))


def validate_frozen_config(cfg):
    path = Path(cfg.development_table)
    if not path.is_absolute() or len(path.parents) < 5:
        raise ValueError("Generalization requires its absolute inner-only input path")
    root, study = path.parents[4], path.parent.name
    protocol = protocol_config(root)
    candidates = [name for name, spec in protocol["neural_models"].items() if spec["model_id"] == cfg.model_id]
    if len(candidates) != 1:
        raise ValueError("Unspecified generalization model")
    expected = make_config(root, study, candidates[0], cfg.seed, protocol)
    if asdict(cfg) != asdict(expected):
        raise ValueError("Generalization configuration differs from frozen inner-only scratch protocol")


def cache_gate(root, study, cfg, table, split, fingerprint):
    verify_snapshot(root, EXECUTION, SOURCE)
    folder = root / "revision/results/generalization_cache_audit" / study
    audit_path = folder / "local_receipt_audit.json"
    if not audit_path.exists():
        audit_path = folder / "local_tensor_audit.json"
    audit = json.loads(audit_path.read_text())
    expected = {"status": "passed", "study": study, "protocol_sha256": PROTOCOL_HASH,
                "test_data_used": False, "held_domain_targets_used": False, "n_input_types": 4,
                "counts": {p: len(v) for p, v in split.items()}, "source_manifest_sha256": SOURCE,
                "script_sha256": sha256_file(C.REPO_ROOT / "revision/audit_generalization_caches.py")}
    if any(audit.get(k) != v for k, v in expected.items()):
        raise ValueError("Independent per-study cache audit has not passed")
    expected_receipts = {str((folder / f"{k}.json").relative_to(root))
                         for k in ("xyz", "baseline", "u-NatQ", "d-NatQ")}
    if set(audit["receipt_sha256"]) != expected_receipts:
        raise ValueError("Incomplete independent cache receipt set")
    for relative, digest in audit["receipt_sha256"].items():
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(root / relative) != digest:
            raise ValueError("Native cache receipt changed after independent audit")
    kind = "xyz" if cfg.regime == "A" else cfg.natqg_type
    receipt_path = folder / f"{kind}.json"
    receipt = json.loads(receipt_path.read_text())
    inputs = root / "revision/data/generalization" / study
    expected = {"status": "passed", "study": study, "kind": kind, "scope": "inner_only",
                "test_data_used": False, "held_domain_targets_used": False, "protocol_sha256": PROTOCOL_HASH,
                "counts": {p: len(v) for p, v in split.items()},
                "ids_sha256": {p: object_sha256(v) for p, v in split.items()},
                "cache_source_fingerprint": object_sha256(fingerprint),
                "inner_input_audit_sha256": sha256_file(inputs / "audit.json"),
                "inner_fingerprint_sha256": sha256_file(inputs / "data_fingerprint.json"),
                "all_graph_tensors_equal_parent": True, "all_targets_and_masks_audited": True,
                "physically_contains_only_inner_ids": True, "physical_atoms": int(table.n_atoms.sum()),
                "source_manifest_sha256": SOURCE}
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("Wrong inner-only cache or source provenance")
    paths = [root / rel for rel in receipt["cache_files_sha256"]]
    # Check where the resolved path points before using it. A relative path can still lead outside
    # the expected directory.
    if len(paths) != 3 or any(not p.resolve().is_relative_to((Path(cfg.cache_dir) / "processed").resolve()) for p in paths):
        raise ValueError("Cache file outside the physical inner cache")
    for relative, digest in receipt["cache_files_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Inner cache changed after audit; automatic rebuild is forbidden")
    cache = [p for p in paths if p.suffix == ".pt"]
    if len(cache) != 1:
        raise ValueError("Expected exactly one audited tensor cache")
    ids = split["train"] + split["val"]
    meta = json.loads(cache[0].with_suffix(".metadata.json").read_text())
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if (json.loads(cache[0].with_suffix(".ids.json").read_text()) != ids
            or meta["source_fingerprint"] != object_sha256(fingerprint)):
        raise ValueError("Cache contains different/reordered IDs or a foreign fingerprint")
    return {"kind": kind, "receipt_sha256": sha256_file(receipt_path),
            "independent_audit_sha256": sha256_file(audit_path),
            "cache_files_sha256": receipt["cache_files_sha256"]}


def check_outputs(outputs, n):
    if set(outputs) != {*C.SOLVENTS, "context"}:
        raise ValueError("Incorrect solvent outputs")
    for solvent in C.SOLVENTS:
        if set(outputs[solvent]) != set(HEAD_WIDTHS):
            raise ValueError("Missing/additional neural prediction head")
        for head, width in HEAD_WIDTHS.items():
            values = outputs[solvent][head]
            if values.shape != (n, width) or not torch.isfinite(values).all():
                raise ValueError("Nonfinite or incorrectly shaped neural output: " + head)
        if (not (outputs[solvent]["E"] > 0).all()
                or not (outputs[solvent]["E"].diff(dim=1) >= 0).all()
                or not (outputs[solvent]["logf"] >= 0).all()
                or not ((outputs[solvent]["mfrac"] >= 0) & (outputs[solvent]["mfrac"] <= 1)).all()):
            raise ValueError("Neural output constraint violated")
    if any(not torch.isfinite(v).all() for v in outputs["context"].values()):
        raise ValueError("Nonfinite neural context")


def smoke(root, study, condition, seed):
    started = time.monotonic()
    protocol = protocol_config(root)
    cfg = make_config(root, study, condition, seed, protocol)
    _validate_config(cfg)
    if seed != protocol["seeds"][0]:
        raise ValueError("Smoke uses only the fixed tuning seed")
    runtime = runtime_manifest(C.REPO_ROOT)
    if runtime["git_dirty"] or not (C.REPO_ROOT / "source_manifest.json").exists():
        raise ValueError("Optimizer smoke requires an immutable clean execution")
    out = root / "revision/results/generalization_optimizer_smoke" / study / f"{condition}.json"
    if out.exists():
        raise RuntimeError("Refusing to replace a generalization smoke receipt")
    table, split, fingerprint, _ = load_inner(root, study)
    checked = cache_gate(root, study, cfg, table, split, fingerprint)
    data = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
    for part in ("train", "val"):
        if len(data[part]) != len(split[part]) or [data[part][i].mol_id for i in range(len(data[part]))] != split[part]:
            raise ValueError("Trainer dataset view differs from frozen inner IDs")
    set_reproducible_seed(seed)
    model = build_model(cfg)
    counts = capacity(model)
    if counts["trainable_parameters"] != protocol["neural_models"][condition]["parameters"]:
        raise ValueError("Generalization model capacity differs from frozen design")
    device = pick_device()
    if device.type != "cuda":
        raise ValueError("Native smoke requires the intended CUDA training runtime")
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    weights = _ct_class_weights(table, split["train"])
    loss_fn = MultiTaskLoss(cfg.loss_weights, ct_class_weights=weights.to(device)).to(device)
    losses, train_ids = [], []
    for batch in DataLoader(data["train"][:2 * cfg.batch_size], batch_size=cfg.batch_size, shuffle=False):
        train_ids.extend(batch.mol_id)
        # Clear gradients left by the previous batch so that this update uses only the current batch.
        optimizer.zero_grad(set_to_none=True)
        batch = batch.to(device)
        outputs = model(batch)
        check_outputs(outputs, batch.num_graphs)
        loss, _ = loss_fn(outputs, batch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite inner optimizer loss")
        # Differentiate the batch loss with respect to the trainable weights. The optimizer uses
        # these gradients for the next update.
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or any(not torch.isfinite(g).all() for g in grads):
            raise ValueError("Missing or nonfinite inner optimizer gradients")
        # Limit the size of the combined gradient before the optimizer step so a single batch cannot
        # produce an arbitrarily large gradient.
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite inner optimizer parameters")
        losses.append(float(loss.detach()))
    if len(losses) != 2 or train_ids != split["train"][:512]:
        raise ValueError("Optimizer smoke did not use exactly two fixed inner batches")
    model.eval()
    batch = next(iter(DataLoader(data["val"][:32], batch_size=32)))
    val_ids = batch.mol_id
    if val_ids != split["val"][:32]:
        raise ValueError("Smoke validation rows differ")
    # Produce predictions with gradient tracking switched off. This pass reads the fitted weights
    # without updating them.
    with torch.inference_mode():
        check_outputs(model(batch.to(device)), 32)
    # Verify read-only cache identity again after the trainer's dataset loader.
    if cache_gate(root, study, cfg, table, split, fingerprint) != checked:
        raise ValueError("Cache gate changed during smoke")
    support_path = root / "revision/data/generalization" / study / "label_support.json"
    support = json.loads(support_path.read_text())
    result = {"status": "passed", "study": study, "condition": condition, "seed": seed,
              "scope": "inner_only_discarded_smoke", "test_data_used": False, "held_domain_targets_used": False,
              "protocol_sha256": PROTOCOL_HASH, "n_steps": 2, "losses": losses, "trained_weights_discarded": True,
              "all_heads_finite": True, "head_widths": HEAD_WIDTHS, "solvents": list(C.SOLVENTS),
              "train_ids": train_ids, "val_ids": val_ids, "capacity": counts,
              "ct_class_weights": weights.tolist(), "label_support_sha256": sha256_file(support_path),
              "unsupported_neural_outputs": support["unsupported_neural_outputs"],
              "cache_audit": checked, "config": asdict(cfg), "config_sha256": object_sha256(asdict(cfg)),
              "source_manifest_sha256": sha256_file(C.REPO_ROOT / "source_manifest.json"),
              "runtime": runtime, "device": str(device), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "elapsed_seconds": time.monotonic() - started, "script_sha256": sha256_file(Path(__file__))}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    print(json.dumps({"status": "passed", "study": study, "condition": condition, "losses": losses}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", type=int, default=2737188456)
    parser.add_argument("--smoke", action="store_true", required=True)
    args = parser.parse_args()
    smoke(args.project_root.resolve(), args.study, args.condition, args.seed)
