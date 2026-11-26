"""Count original model parameters against every frozen saved checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.trainer import FROZEN_SEEDS, TrainConfig, build_model

MODELS = ("graph_baseline", "graph_unatq", "graph_dnatq", "schnet_3d", "painn_3d",
          "painn_baseline_fusion", "painn_unatq_fusion", "painn_dnatq_fusion")
HISTORIC_RERUNS = ("graph_baseline", "graph_unatq", "painn_baseline_fusion", "painn_unatq_fusion")


def verify_configuration(checkpoint, report, member):
    cfg_hash = object_sha256(checkpoint["cfg"])
    if (cfg_hash != checkpoint["config_sha256"] or cfg_hash != report["config_sha256"]
            or checkpoint["cfg"] != report["config"]):
        raise ValueError("Checkpoint and report configurations disagree")
    if cfg_hash == member["config_sha256"]:
        return {"status": "exact_manifest_config_match", "canonical_config_sha256": cfg_hash}
    cfg = checkpoint["cfg"].copy()
    if cfg["model_id"] not in HISTORIC_RERUNS or cfg.get("study_status") != "post_confirmatory_rerun":
        raise ValueError("Unexplained manifest configuration mismatch")
    cfg.pop("study_status")
    cfg["correction_id"] = "undirected_graph_v1"
    cfg["cache_dir"] = cfg["cache_dir"].replace("/outputs/cache", "/outputs/corrections/undirected_graph_v1/cache")
    cfg["out_dir"] = cfg["out_dir"].replace("/outputs/runs/", "/outputs/corrections/undirected_graph_v1/runs/")
    if object_sha256(cfg) != member["config_sha256"]:
        raise ValueError("Historical path/status reconstruction does not reproduce manifest hash")
    digest = hashlib.sha256()
    for name, value in sorted(checkpoint["model"].items()):
        tensor = value.detach().cpu().contiguous()
        for text in (name, str(tensor.dtype), str(tuple(tensor.shape))):
            digest.update(text.encode("utf-8"))
            digest.update(b"\0")
        digest.update(tensor.numpy().tobytes())
    if digest.hexdigest() != member["model_state_sha256"]:
        raise ValueError("Historical exact model-state hash mismatch")
    return {"status": "historical_metadata_only_mismatch_explained", "canonical_config_sha256": cfg_hash,
            "manifest_historical_config_sha256": member["config_sha256"], "model_state_sha256": digest.hexdigest(),
            "changed_fields": ["cache_dir", "out_dir", "correction_id_to_study_status"],
            "history_commit": "624ffd5ac70b024aad024257b33cd23c630721d0",
            "resolution": "Original artifacts preserved. Use canonical checkpoint/report config and this verified mapping in future revision manifests; do not treat the stale metadata field as the current config hash."}


def capacity(model):
    parts = {}
    for name, module in model.named_children():
        parts[name] = {"parameters": sum(p.numel() for p in module.parameters()),
                       "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad),
                       "buffer_elements": sum(b.numel() for b in module.buffers())}
    total = sum(p.numel() for p in model.parameters())
    if total != sum(p["parameters"] for p in parts.values()):
        raise ValueError("Unexpected shared or top-level parameter allocation")
    return {"total_parameters": total, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "buffer_elements": sum(b.numel() for b in model.buffers()), "modules": parts}


def main(args):
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Capacity audit already exists")
    root = C.REPO_ROOT
    path = root / "manifests/final_ensemble_manifest.json"
    ensemble = json.loads(path.read_text())
    results = {}
    torch.set_num_threads(1)
    for name in MODELS:
        members = ensemble["models"][name]["members"]
        if [m["seed"] for m in members] != list(FROZEN_SEEDS):
            raise ValueError("Expected exact original five-seed order")
        reference = None
        records = []
        for member in members:
            artifact = root / member["artifact"]
            report_path = root / member["run_dir"] / "report.json"
            # Compare the file contents with the recorded fingerprint before relying on this input.
            if (member["status"] != "valid" or sha256_file(artifact) != member["artifact_sha256"]
                    or sha256_file(report_path) != member["report_sha256"]):
                raise ValueError("Original ensemble artifact changed")
            checkpoint = torch.load(artifact, map_location="cpu", weights_only=False)
            report = json.loads(report_path.read_text())
            config_check = verify_configuration(checkpoint, report, member)
            cfg = TrainConfig(**checkpoint["cfg"])
            if cfg.model_id != name or cfg.seed != member["seed"]:
                raise ValueError("Original model/seed identity differs")
            model = build_model(cfg)
            model.load_state_dict(checkpoint["model"], strict=True)
            for value in checkpoint["model"].values():
                if torch.is_floating_point(value) and not torch.isfinite(value).all():
                    raise ValueError("Nonfinite original model parameter/buffer")
            counts = capacity(model)
            if reference is not None and reference != counts:
                raise ValueError("Seed-dependent architecture size")
            reference = counts
            records.append({"seed": cfg.seed, "artifact": member["artifact"], "artifact_sha256": member["artifact_sha256"],
                            "report_sha256": member["report_sha256"], "configuration_audit": config_check})
        reference.update(hidden=cfg.hidden, condition_dimension=cfg.cond_dim,
                         coordinate_interaction_layers=cfg.n_interactions if cfg.regime != "G" else None,
                         attributed_graph_layers=cfg.natqg_layers if cfg.regime in ("G", "C") else None,
                         attributed_readout="mean_plus_sum" if cfg.regime in ("G", "C") else None,
                         coordinate_readout="mean_metal_and_metal_query_attention" if cfg.regime != "G" else None,
                         checked_checkpoints=records)
        results[name] = reference
        print(f"{name}: {counts['trainable_parameters']:,} trainable parameters; five checkpoint shapes verified", flush=True)
    metadata_mismatches = sum(m["configuration_audit"]["status"] != "exact_manifest_config_match"
                              for model in results.values() for m in model["checked_checkpoints"])
    result = {"status": "passed_with_documented_historical_metadata" if metadata_mismatches else "passed",
              "historical_metadata_mismatches": metadata_mismatches,
              "scope": "original_eight_neural_models_no_training_or_inference",
              "test_predictions_or_targets_read": False, "checkpoints_checked": 40,
              "definition": "Count each model parameter once; report registered buffers separately, never count buffers as trainable parameters.",
              "limitation": "Parameter counts quantify a capacity confound but do not by themselves determine accuracy or prove that capacity/readout causes observed differences.",
              "ensemble_manifest_sha256": sha256_file(path), "models": results,
              "source_sha256": {str(p.relative_to(root)): sha256_file(p) for p in [Path(__file__), root / "tmqmg_es/train/trainer.py", *sorted((root / "tmqmg_es/models").glob("*.py"))]}}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
