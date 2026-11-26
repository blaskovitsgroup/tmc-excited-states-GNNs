"""Fit remaining fixed seeds only after the complete richer search is frozen."""

import argparse
import json
import os
from pathlib import Path
import time
import traceback
from itertools import product

from revision.descriptor_baselines import main as fit
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.freeze_richer_selection import SEARCH, SEARCH_SHA, SELECTION, check_selection, verify_selection_files
from revision.predict_geometry import load_development
from revision.richer_descriptors import PROTOCOL, check_execution, load_protocol
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, sha256_file

EXECUTION = "richer_final_20261014"


def task_map(protocol):
    seeds = protocol["final_seeds"]
    if len(seeds) != 5 or len(set(seeds)) != 5 or protocol["tuning_seed"] not in seeds:
        raise ValueError("Exactly five unique fixed seeds including the tuning seed required")
    return list(product([t["name"] for t in protocol["tiers"]], protocol["solvent_modes"],
                        [s for s in seeds if s != protocol["tuning_seed"]]))


def check_gate(root):
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or C.REPO_ROOT.resolve() != root / "revision/executions" / EXECUTION:
        raise ValueError("Use the isolated frozen richer final execution")
    source_hash = check_execution(root)
    if git_is_dirty(C.REPO_ROOT):
        raise ValueError("Final execution must be clean")
    selection_path = root / SELECTION
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(selection_path) != sha256_file(C.REPO_ROOT / SELECTION):
        raise ValueError("Project selection differs from final snapshot")
    protocol = load_protocol(root)
    selection = json.loads(selection_path.read_text())
    check_selection(selection, protocol)
    if selection["protocol_sha256"] != sha256_file(root / PROTOCOL):
        raise ValueError("Selection protocol changed")
    verify_selection_files(root, selection)
    verify_snapshot(root, SEARCH, SEARCH_SHA)
    for relative in ("revision/descriptor_baselines.py", "revision/richer_descriptors.py"):
        if sha256_file(C.REPO_ROOT / relative) != sha256_file(root / "revision/executions" / SEARCH / relative):
            raise ValueError("Final fit or feature code differs from audited search")
    _, split = load_development(root)
    if (selection["train_ids_sha256"] != object_sha256(split["train"])
            or selection["validation_ids_sha256"] != object_sha256(split["val"])):
        raise ValueError("Development IDs changed after selection")
    parent = root / "revision/data/tmQMg_properties_and_targets.csv"
    if sha256_file(parent) != selection["source_parent_sha256"]:
        raise ValueError("Parent descriptor/target data changed")
    return protocol, selection, parent, source_hash


def choices_for_task(protocol, selection, index):
    tasks = task_map(protocol)
    if not 0 <= index < len(tasks):
        raise ValueError("Unspecified richer final task")
    tier, mode, seed = tasks[index]
    choices = [r for r in selection["selected"] if (r["tier"], r["solvent_mode"]) == (tier, mode)]
    if [r["family"] for r in choices] != protocol["families"]:
        raise ValueError("Missing or reordered frozen family choices")
    return (tier, mode, seed), choices


def fit_arguments(root, parent, identity, choice, out, threads):
    tier, mode, seed = identity
    return argparse.Namespace(project_root=root, parent=parent, tier=tier, mode=mode, seed=seed,
                              family=choice["family"], setting=choice["setting"], threads=threads,
                              smoke=False, smoke_full_data=False, richer_features=True, out=out / choice["family"])


def main(args):
    root = args.project_root.resolve()
    protocol, selection, parent, source_hash = check_gate(root)
    identity, choices = choices_for_task(protocol, selection, args.task)
    tier, mode, seed = identity
    out = root / "revision/results/richer_descriptor_final" / f"{tier}_{mode}_seed{seed}"
    if out.exists():
        raise RuntimeError("Refusing to replace a final run, including a failed or partial run")
    if args.threads < 1:
        raise ValueError("Positive CPU thread count required")
    out.mkdir(parents=True)
    record = {"status": "running", "scope": "training_validation_only", "test_data_used": False,
              "test_inference_authorized": False, "smoke": False, "task": args.task,
              "tier": tier, "solvent_mode": mode, "seed": seed,
              "settings_by_family": {r["family"]: r["setting"] for r in choices}, "completed": [],
              "selection_sha256": sha256_file(root / SELECTION), "protocol_sha256": sha256_file(root / PROTOCOL),
              "source_manifest_sha256": source_hash, "script_sha256": sha256_file(Path(__file__)),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")}
    task_path = out / "task.json"
    task_path.write_text(json.dumps(record, indent=2) + "\n")
    start = time.monotonic()
    try:
        for choice in choices:
            if sha256_file(root / SELECTION) != record["selection_sha256"]:
                raise ValueError("Selection changed during training")
            fit(fit_arguments(root, parent, identity, choice, out, args.threads))
            record["completed"].append(choice["family"])
            task_path.write_text(json.dumps(record, indent=2) + "\n")
        record["status"] = "fitted_pending_audit"
        task_path.write_text(json.dumps(record, indent=2) + "\n")
        from revision.audit_richer_final import audit_task
        audit = audit_task(root, protocol, selection, parent, source_hash, args.task, native=True)
        (out / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
        record.update(status="complete_audited", audit_sha256=sha256_file(out / "audit.json"))
    except BaseException as exc:
        record.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        record["elapsed_seconds"] = time.monotonic() - start
        task_path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--task", required=True, type=int)
    parser.add_argument("--threads", type=int, default=8)
    main(parser.parse_args())
