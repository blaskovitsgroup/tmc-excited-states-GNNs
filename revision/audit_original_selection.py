"""Replay saved original graph/hybrid selection histories without inference."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

import torch

from tmqmg_es.provenance import object_sha256


MODELS = (
    "graph_baseline", "graph_unatq", "graph_dnatq",
    "painn_baseline_fusion", "painn_unatq_fusion", "painn_dnatq_fusion",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(history, config, corrected):
    if not history or [r["epoch"] for r in history] != list(range(len(history))):
        raise ValueError("Missing, repeated, or noncontiguous history epochs")
    best, epoch, stale = math.inf, -1, 0
    # Walk through validation scores in training order to reconstruct which epoch the checkpoint rule would retain.
    for i, row in enumerate(history):
        score = row["val_joint_molecule_mae_eV"]
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation score")
        eligible = True
        if corrected and config["require_valid_checkpoint"]:
            eligible = row["validation_output_valid"]
        if eligible and score < best - config["min_delta"]:
            best, epoch, stale = score, i, 0
        else:
            stale += 1
        if stale >= config["patience"] and i != len(history) - 1:
            raise ValueError("History continues after recorded early-stop threshold")
    if epoch < 0:
        raise ValueError("No eligible checkpoint")
    if len(history) > config["epochs"]:
        raise ValueError("History exceeds training budget")
    if len(history) != config["epochs"] and stale < config["patience"]:
        raise ValueError("History ends before either stopping criterion")
    return epoch, best


def audit(root):
    manifest_path = root / "manifests/final_ensemble_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    sources = {}
    # Read both historical trainer versions to establish the selection rule in use at each commit.
    for label, commit in (("corrected", "1870031"), ("older", "9dea6c9")):
        source = subprocess.check_output(
            ["git", "show", f"{commit}:tmqmg_es/train/trainer.py"], cwd=root
        )
        sources[label] = {"commit": commit, "sha256": hashlib.sha256(source).hexdigest()}
    frozen = json.loads(subprocess.check_output(
        ["git", "show", "624ffd5^:corrections/undirected_graph_v1/PROTOCOL_FREEZE.json"], cwd=root
    ))
    assert sources["corrected"]["sha256"] == frozen["implementation_sha256"]["tmqmg_es/train/trainer.py"]
    records = []
    for model in MODELS:
        members = manifest["models"][model]["members"]
        assert [m["seed"] for m in members] == manifest["fixed_seeds"]
        for member in members:
            folder = root / member["run_dir"]
            report = json.loads((folder / "report.json").read_text())
            run = json.loads((folder / "run_manifest.json").read_text())
            checkpoint_path = root / member["artifact"]
            assert sha(checkpoint_path) == member["artifact_sha256"] == report["checkpoint_sha256"] == run["checkpoint_sha256"]
            assert sha(folder / "report.json") == member["report_sha256"]
            assert sha(root / member["validation_predictions"]) == member["validation_predictions_sha256"] == report["validation_predictions_sha256"]
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            config = report["config"]
            assert config == run["config"] == checkpoint["cfg"]
            assert object_sha256(config) == report["config_sha256"] == run["config_sha256"] == checkpoint["config_sha256"]
            assert config["seed"] == member["seed"] and config["model_id"] == model
            assert report["status"] == run["status"] == "valid"
            assert report["scope"] == "training_and_validation_only"
            assert report["data_fingerprint_sha256"] == run["data_fingerprint_sha256"] == checkpoint["data_fingerprint_sha256"] == manifest["data_fingerprint_sha256"]
            corrected = model not in ("graph_dnatq", "painn_dnatq_fusion")
            if corrected:
                assert report["study_status"] == "post_confirmatory_rerun"
                assert report["checkpoint_selection"] == "lowest_validation_mae_then_final_validity_check"
                assert config["require_valid_checkpoint"] is False
            epoch, score = replay(report["history"], config, corrected)
            assert epoch == report["best_epoch"] == run["best_epoch"] == checkpoint["best_epoch"]
            assert score == report["best_val_joint_molecule_mae_eV"] == checkpoint["best_val_joint_molecule_mae_eV"]
            records.append({
                "model": model, "seed": member["seed"], "selected_epoch": epoch,
                "epochs_completed": len(report["history"]), "score": score,
                "source_rule": "corrected" if corrected else "older",
                "require_valid_checkpoint": config.get("require_valid_checkpoint"),
                "manifest_config_sha256": member["config_sha256"],
                "artifact_config_sha256": object_sha256(config),
                "manifest_config_matches": member["config_sha256"] == object_sha256(config),
                "runtime_commit": run["runtime"].get("git_commit"),
                "report_sha256": sha(folder / "report.json"),
                "run_manifest_sha256": sha(folder / "run_manifest.json"),
                "checkpoint_sha256": sha(checkpoint_path),
            })
    return {
        "status": ("passed_saved_history_and_artifact_binding_audit" if all(r["manifest_config_matches"] for r in records)
                   else "failed_manifest_config_binding"),
        "scope": "validation_history_only_no_inference", "members": records,
        "archived_sources": sources, "manifest_sha256": sha(manifest_path),
        "audit_script_sha256": sha(Path(__file__)),
        "limitations": "Replays saved histories, not training. Corrected frozen source hash verified; unavailable corrected runtime Git commit not reconstructed. Does not validate all-head inference or establish new test authorization.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    result = audit(root)
    out = root / "revision/results/original_selection_audit.json"
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["status"], len(result["members"]), out)


if __name__ == "__main__":
    main()
