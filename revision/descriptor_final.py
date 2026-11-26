"""Fit the four remaining seeds from an immutable validation selection."""

import argparse
import json
import os
import traceback
from itertools import product
from pathlib import Path

from revision.descriptor_baselines import main as fit
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def task_map(protocol):
    remaining = [s for s in protocol["final_seeds"] if s != protocol["tuning_seed"]]
    if len(remaining) != 4 or len(set(remaining)) != 4:
        raise ValueError("Expected exactly four remaining prespecified seeds")
    return list(product(protocol["initial_tiers"], protocol["solvent_modes"], remaining))


def main(args):
    root = args.project_root.resolve()
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev":
        raise ValueError("Final descriptor outputs must remain in V3_After_Rev")
    protocol_path = root / "revision/protocol_descriptors.json"
    selection_path = root / "revision/protocol_descriptor_selection.json"
    for relative in ("revision/protocol_descriptors.json", "revision/protocol_descriptor_selection.json"):
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(root / relative) != sha256_file(C.REPO_ROOT / relative):
            raise ValueError("Execution snapshot and project protocols differ")
    source_manifest = C.REPO_ROOT / "source_manifest.json"
    for entry in json.loads(source_manifest.read_text())["files"]:
        if sha256_file(C.REPO_ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError("Immutable execution source changed")
    protocol = json.loads(protocol_path.read_text())
    selection = json.loads(selection_path.read_text())
    if selection["status"] != "frozen_validation_selection" or selection["test_data_used"] or selection["test_inference_authorized"]:
        raise ValueError("Invalid frozen descriptor selection")
    if selection["protocol_sha256"] != sha256_file(protocol_path) or selection["final_seeds"] != protocol["final_seeds"]:
        raise ValueError("Frozen protocol or seeds changed")
    _, splits = load_development(root)
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if selection["train_ids_sha256"] != object_sha256(splits["train"]) or selection["validation_ids_sha256"] != object_sha256(splits["val"]):
        raise ValueError("Frozen development partition changed")
    parent = root / "revision/data/tmQMg_properties_and_targets.csv"
    if sha256_file(parent) != selection["source_parent_sha256"]:
        raise ValueError("Descriptor source changed")
    tasks = task_map(protocol)
    if not 0 <= args.task < len(tasks):
        raise ValueError("Unspecified final training task")
    tier, mode, seed = tasks[args.task]
    selected = [r for r in selection["selected"] if r["tier"] == tier and r["solvent_mode"] == mode]
    if [r["family"] for r in selected] != protocol["families"]:
        raise ValueError("Missing frozen task-family settings")
    out = root / "revision/results/descriptor_final" / f"{tier}_{mode}_seed{seed}"
    if out.exists():
        raise RuntimeError("Refusing to replace a final descriptor run")
    out.mkdir(parents=True)
    record = {"status": "running", "scope": "training_validation_only", "test_data_used": False,
              "tier": tier, "solvent_mode": mode, "seed": seed, "task": args.task,
              "selection_sha256": sha256_file(selection_path), "source_manifest_sha256": sha256_file(source_manifest),
              "script_sha256": sha256_file(Path(__file__)), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "settings_by_family": {r["family"]: r["setting"] for r in selected}, "completed": []}
    task_path = out / "task.json"
    task_path.write_text(json.dumps(record, indent=2) + "\n")
    try:
        for row in selected:
            if sha256_file(selection_path) != record["selection_sha256"]:
                raise ValueError("Selection changed during final training")
            fit(argparse.Namespace(project_root=root, parent=parent, tier=tier, mode=mode,
                                   family=row["family"], setting=row["setting"], seed=seed,
                                   threads=8, smoke=False, smoke_full_data=False, out=out / row["family"]))
            record["completed"].append(row["family"])
            task_path.write_text(json.dumps(record, indent=2) + "\n")
    except BaseException as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        task_path.write_text(json.dumps(record, indent=2) + "\n")
        raise
    record["status"] = "complete"
    task_path.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--task", type=int, required=True)
    main(p.parse_args())
