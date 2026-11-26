"""Native replay of the new target-free adapter on fixed inner-validation IDs."""

import argparse
import json
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from revision.descriptor_baselines import target_arrays
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_descriptor_adapter_smoke import write
from revision.generalization_inputs import load_inner
from revision.generalization_neural import cache_gate as inner_cache_gate
from revision.generalization_neural_predict import PLAN, PLAN_SHA, frozen_task, member_records, predict_ensemble
from revision.generalization_prediction_arrays import neural_families, support_from_counts
from revision.predict_geometry import load_development
from revision.train_architecture import cache_gate as full_cache_gate
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.trainer import TrainConfig, make_datasets, set_reproducible_seed

OUTPUT = "revision/results/generalization_neural_adapter_smoke"
REPLAY_ATOL = REPLAY_RTOL = 1e-5


def inner_table(root, task):
    if task["study"] == "learning_1.0":
        table, split = load_development(root)
        fingerprint = json.loads((root / "outputs/phase1/data_fingerprint.json").read_text())
    else:
        table, split, fingerprint, _ = load_inner(root, task["study"])
    if {k: object_sha256(split[k]) for k in ("train", "val")} != task["inner_ids_sha256"]:
        raise ValueError("Inner partitions changed")
    return table, split, fingerprint


def reference_files(root, task, plan):
    """Follow pinned ensemble/comparison metadata to the audited all-head arrays."""
    frozen_task(root, task)
    if task["kind"] == "original_neural":
        path = "revision/results/model_baseline_comparison_validation/manifest.json"
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(root / path) != plan["input_sha256"][path]:
            raise ValueError("Original comparison provenance changed")
        comparison = json.loads((root / path).read_text())
        protocol = root / "revision/protocol_model_baseline_comparison.json"
        if sha256_file(protocol) != comparison["protocol_sha256"]:
            raise ValueError("Original comparison protocol changed")
        entry = json.loads(protocol.read_text())["runs"]["painn_3d_dft_r0"]
        folder = "revision/results/geometry_validation/painn_3d_dft_r0"
        hashes = {folder + "/run.json": entry["run_sha256"], folder + "/predictions.npz": entry["prediction_sha256"]}
        paths = [folder + "/predictions.npz"] * 5
        member_indices = list(range(5))
    else:
        ensemble = json.loads((root / task["manifest"]).read_text())
        paths = [member["validation_prediction"] for member in task["selection"]["members"]]
        hashes = {path: ensemble["verified_files_sha256"][path] for path in paths}
        member_indices = [0] * 5
    for path, digest in hashes.items():
        if sha256_file(root / path) != digest:
            raise ValueError("Audited reference array changed: " + path)
    return paths, member_indices, hashes


def source_gate(root, task):
    training = root / "revision/executions/generalization_training_20261014"
    digest = "771a6231befbf24919a4af20869cf7d280944aea9b0dfdaba6086004eb75d1da"
    verify_snapshot(root, training.name, digest)
    files = json.loads((training / "source_manifest.json").read_text())["files"]
    checked = {}
    for item in files:
        path = item["path"]
        if path.startswith("tmqmg_es/") or path == "revision/readout_models.py":
            if sha256_file(C.REPO_ROOT / path) != item["sha256"]:
                raise ValueError("Neural implementation changed since audited training: " + path)
            checked[path] = item["sha256"]
    if task["kind"] == "original_neural":
        record = json.loads((root / "revision/results/geometry_validation/painn_3d_dft_r0/run.json").read_text())
        for path, digest in checked.items():
            if path.startswith("tmqmg_es/models/") and record["code_hashes"][path] != digest:
                raise ValueError("Original model implementation changed")
    return checked


def smoke(root, task, plan, output):
    table, split, fingerprint = inner_table(root, task)
    ids = split["val"][:32]
    if len(ids) != 32:
        raise ValueError("Fixed32 inner-validation prefix required")
    references, indices, reference_hashes = reference_files(root, task, plan)
    source_hashes = source_gate(root, task)
    _, report, _, _ = member_records(root, task, 0)
    cfg = TrainConfig(**report["config"])
    if task["study"] == "learning_1.0":
        cfg = replace(cfg, cache_dir=str(root / "revision/cache/architecture"))
        architecture = json.loads((root / "revision/protocol_architecture.json").read_text())
        cache = full_cache_gate(root, cfg, architecture)
    else:
        cache = inner_cache_gate(root, task["study"], cfg, table, split, fingerprint)
    data = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
    if [graph.mol_id for graph in data["val"]] != split["val"]:
        raise ValueError("Validation cache ordering changed")
    selected = [data["val"][i] for i in range(32)]
    counts, targets, masks = {}, {}, {}
    for family in plan["families"]:
        _, training_mask = target_arrays(table.loc[split["train"]], family)
        counts[family] = training_mask.sum(0)
        targets[family], masks[family] = target_arrays(table.loc[ids], family)
    support = support_from_counts(counts)
    set_reproducible_seed(plan["seeds"][0])
    result, members = predict_ensemble(root, task, selected, ids, support, torch.device("cuda"), batch_size=32)
    arrays = {"molecule_ids": np.asarray(ids)}
    maxima = {family: [] for family in plan["families"]}
    for i, (relative, member_index) in enumerate(zip(references, indices)):
        with np.load(root / relative, allow_pickle=False) as saved:
            if saved["molecule_ids"].tolist() != split["val"]:
                raise ValueError("Saved all-head reference is not the full inner-validation cohort")
            converted = neural_families(saved)
            for family in plan["families"]:
                expected = converted[family][member_index, :32]
                observed = result["families"][family]["members"][i]
                # Compare the recomputed numbers with their reference values, allowing the stated
                # numerical tolerance.
                np.testing.assert_allclose(observed, expected, rtol=REPLAY_RTOL, atol=REPLAY_ATOL)
                maxima[family].append(float(np.abs(observed - expected).max()))
    for family in plan["families"]:
        arrays.update({family + "_prediction": result["families"][family]["members"],
                       family + "_target": targets[family], family + "_mask": masks[family],
                       family + "_support": support[family]})
    np.savez_compressed(output / "predictions.npz", **arrays)
    return {"status": "passed_native_neural_adapter_smoke", "task_id": task["task_id"],
            "study": task["study"], "condition": task["condition"], "scope": "fixed_inner_validation_prefix32",
            "protocol_sha256": PLAN_SHA, "source_manifest_sha256": sha256_file(C.REPO_ROOT / "source_manifest.json"),
            "script_sha256": sha256_file(Path(__file__)), "runtime": runtime_manifest(C.REPO_ROOT),
            "n_molecules": 32, "ids_sha256": object_sha256(ids), "inner_ids_sha256": task["inner_ids_sha256"],
            "members": members, "seeds": plan["seeds"], "families": plan["families"],
            "reference_sha256": reference_hashes, "cache_audit": cache, "model_code_sha256": source_hashes,
            "predictions_sha256": sha256_file(output / "predictions.npz"), "replay_max_abs_difference": maxima,
            "replay_atol": REPLAY_ATOL, "replay_rtol": REPLAY_RTOL,
            "training_support_checked": True, "model_inputs_target_free": True, "model_state_unchanged": True,
            "new_fitting": False, "outer_targets_read": False, "test_or_held_domain_inference_performed": False,
            "limits": "Adapter smoke only, not full outer readiness. Original PaiNN reuses unchanged model modules; current trainer adds revision branches, with original default branch retained and replay checked."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True, help="Index within47 neural evaluation tasks")
    args = parser.parse_args()
    root = args.project_root.resolve()
    if root != Path("/scratch/ismael/V3_After_Rev") or sha256_file(C.REPO_ROOT / PLAN) != PLAN_SHA:
        raise ValueError("Native execution/root required")
    if git_is_dirty(C.REPO_ROOT) or not torch.cuda.is_available():
        raise ValueError("Clean frozen CUDA execution required")
    verify_snapshot(root, C.REPO_ROOT.name, sha256_file(C.REPO_ROOT / "source_manifest.json"))
    if sha256_file(root / PLAN) != PLAN_SHA:
        raise ValueError("Evaluation design changed")
    plan = json.loads((root / PLAN).read_text())
    # Verify that the inputs are the same files used to define this calculation.
    for relative, digest in plan["input_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Evaluation metadata changed: " + relative)
    tasks = [task for task in plan["tasks"] if task["kind"] != "descriptor"]
    if len(tasks) != 47 or not 0 <= args.task < len(tasks):
        raise ValueError("Unspecified neural adapter task")
    task = tasks[args.task]
    out = root / OUTPUT / f"task_{task['task_id']:03d}"
    out.mkdir(parents=True, exist_ok=False)
    write(out / "started.json", {"array_task": args.task, "task_id": task["task_id"], "runtime": runtime_manifest(C.REPO_ROOT)})
    try:
        receipt = smoke(root, task, plan, out)
        write(out / "native_audit.json", receipt)
        print(json.dumps({"task_id": task["task_id"], "status": receipt["status"]}), flush=True)
    except Exception:
        write(out / "failure.json", {"task_id": task["task_id"], "traceback": traceback.format_exc(), "runtime": runtime_manifest(C.REPO_ROOT)})
        raise


if __name__ == "__main__":
    main()
