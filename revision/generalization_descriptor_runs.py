"""Frozen-budget inner descriptor search and selected remaining-seed fits."""

import argparse
import json
import math
import os
import time
import traceback
from itertools import product
from pathlib import Path

import pandas as pd
import xgboost as xgb

from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_descriptors import fit_family
from revision.generalization_inputs import PROTOCOL_HASH, load_inner, load_protocol, write_json
from revision.train_generalization import READINESS, training_gate
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, runtime_manifest, sha256_file

SELECTION = "revision/protocol_generalization_descriptor_selection.json"


# Construct the job list. Search jobs vary the candidate setting; final-fit jobs use the remaining
# ensemble seeds.
def task_map(protocol, stage):
    studies = [s for s, v in protocol["studies"].items() if v["new_training_required"]]
    tiers = [t["name"] for t in protocol["descriptor_training"]["tiers"]]
    if stage == "search":
        suffix = [s["name"] for s in protocol["descriptor_training"]["candidate_settings"]]
    elif stage == "final":
        suffix = [s for s in protocol["seeds"] if s != protocol["descriptor_training"]["tuning_seed"]]
    else:
        raise ValueError("Unknown production descriptor stage")
    return list(product(studies, tiers, suffix))


# Check that the selection record covers the prescribed studies, tiers and target families and that
# the tuning seed is the expected one.
def check_selection(record, protocol):
    required = {"status": "frozen_inner_validation_selection", "protocol_sha256": PROTOCOL_HASH,
                "test_data_used": False, "held_domain_targets_used": False,
                "test_inference_authorized": False, "held_domain_inference_authorized": False,
                "seeds": protocol["seeds"], "candidate_tasks_audited": 88, "candidate_families_audited": 704}
    if any(record.get(k) != v for k, v in required.items()):
        raise ValueError("Invalid or incomplete frozen inner selection")
    keys = [(r["study"], r["tier"], r["family"]) for r in record["selected"]]
    expected = {(s, t, f) for s, t, _ in task_map(protocol, "search") for f in protocol["families"]}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Missing or duplicate selected family")
    settings = {p["name"]: p for p in protocol["descriptor_training"]["candidate_settings"]}
    for row in record["selected"]:
        if (row["setting"] not in settings or row["parameters"] != settings[row["setting"]]
                or row["seed"] != protocol["descriptor_training"]["tuning_seed"]):
            raise ValueError("Selected setting/seed not prespecified")
        if row["score"] is None and (row["setting"] != "original_fixed" or not row["untuned_no_validation_labels"]):
            raise ValueError("Undefined family must use the frozen untuned fallback")
        if row["score"] is not None and (not math.isfinite(row["score"]) or row["untuned_no_validation_labels"]):
            raise ValueError("Invalid finite selection score/status")


# Verify the saved selection and its evidence files before accepting it for later fits.
def selection_gate(root, protocol):
    path = root / SELECTION
    record = json.loads(path.read_text())
    check_selection(record, protocol)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / READINESS) != record["readiness_sha256"]:
        raise ValueError("Training readiness changed after selection")
    for relative, digest in record["verified_files_sha256"].items():
        item = (root / relative).resolve()
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if not item.is_relative_to(root.resolve()) or sha256_file(item) != digest:
            raise ValueError("Selection evidence changed: " + relative)
    verify_snapshot(root, record["search_execution"], record["search_source_manifest_sha256"])
    return record


# Decode one job index. A search job receives a candidate setting; a final job receives the already
# selected settings and a new seed.
def specification(root, protocol, stage, task):
    tasks = task_map(protocol, stage)
    if not 0 <= task < len(tasks):
        raise ValueError("Task outside frozen descriptor budget")
    study, tier, setting_or_seed = tasks[task]
    if stage == "search":
        setting = next(p for p in protocol["descriptor_training"]["candidate_settings"] if p["name"] == setting_or_seed)
        settings = {family: setting for family in protocol["families"]}
        seed, selection_hash = protocol["descriptor_training"]["tuning_seed"], None
        leaf = setting_or_seed
    else:
        selection = selection_gate(root, protocol)
        settings = {r["family"]: r["parameters"] for r in selection["selected"] if r["study"] == study and r["tier"] == tier}
        seed, selection_hash = setting_or_seed, sha256_file(root / SELECTION)
        leaf = f"seed{seed}"
    folder = root / f"revision/results/generalization_descriptor_{stage}" / study / tier / leaf
    return study, tier, seed, settings, selection_hash, folder


# Verify the run environment and the released source for this job before loading its inputs.
def main(args):
    root = args.project_root.resolve()
    if root != Path("/scratch/ismael/V3_After_Rev") or args.threads < 1:
        raise ValueError("Native isolated project and positive thread count required")
    training_gate(root, require_current_execution=False)
    protocol, _, _ = load_protocol(root)
    study, tier, seed, settings, selection_hash, folder = specification(root, protocol, args.stage, args.task)
    if folder.exists():
        raise RuntimeError("Refusing to overwrite/restart production descriptor task")
    source = C.REPO_ROOT / "source_manifest.json"
    verify_snapshot(root, C.REPO_ROOT.name, sha256_file(source))
    runtime = runtime_manifest(C.REPO_ROOT)
    if git_is_dirty(C.REPO_ROOT) or not runtime["slurm_job_id"]:
        raise ValueError("Clean immutable source and native SLURM execution required")
    if args.stage == "final" and sha256_file(C.REPO_ROOT / SELECTION) != selection_hash:
        raise ValueError("Final source must include the frozen selection")
    # Keep the optimizer/feature implementation identical to the native smokes.
    smoke = root / "revision/executions/generalization_descriptor_smoke_20261014"
    for name in ("revision/generalization_descriptors.py", "revision/descriptor_baselines.py", "revision/generalization_inputs.py"):
        if sha256_file(C.REPO_ROOT / name) != sha256_file(smoke / name):
            # Open the isolated feature table, split and other study evidence, then record which
            # files and settings are about to be used.
            raise ValueError("Production fit path differs from passed smoke")
    table, split, fingerprint, _ = load_inner(root, study)
    inputs = root / "revision/data/generalization" / study
    features = pd.read_parquet(inputs / f"{tier}.parquet")
    info = next(t for t in protocol["descriptor_training"]["tiers"] if t["name"] == tier)
    if features.index.tolist() != split["train"] + split["val"] or features.shape[1] != info["n_molecular_features"]:
        raise ValueError("Wrong physical inner features")
    folder.mkdir(parents=True)
    start = time.monotonic()
    record = {"status": "running", "smoke": False, "stage": args.stage, "task": args.task,
              "study": study, "tier": tier, "seed": seed, "scope": "inner_only",
              "test_data_used": False, "held_domain_targets_used": False, "protocol_sha256": PROTOCOL_HASH,
              "selection_sha256": selection_hash, "readiness_sha256": sha256_file(root / READINESS),
              "settings_by_family": settings, "execution_path": str(C.REPO_ROOT),
              "source_manifest_sha256": sha256_file(source), "runtime": runtime,
              "xgboost_version": xgb.__version__, "threads": args.threads,
              "input_audit_sha256": sha256_file(inputs / "audit.json"), "fingerprint": fingerprint,
              "feature_file_sha256": sha256_file(inputs / f"{tier}.parquet"),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "families": {}}
    # Fit each target family and save its progress. Preserve the failure state if a later family
    # fails so an incomplete task cannot be mistaken for a complete one.
    write_json(folder / "task.json", record)
    try:
        for family in protocol["families"]:
            if selection_hash is not None and sha256_file(root / SELECTION) != selection_hash:
                raise ValueError("Selection changed during final fit")
            fit_family(table, split, features, family, settings[family], seed, args.threads, folder / family)
            record["families"][family] = sha256_file(folder / family / "report.json")
            write_json(folder / "task.json", record)
            print(f"{args.stage}/{study}/{tier}/{seed}/{family}: fitted", flush=True)
        record.update(status="fitted_pending_audit", elapsed_seconds=time.monotonic() - start)
        write_json(folder / "task.json", record)
        from revision.audit_generalization_descriptors import audit
        audit(root, study, tier, C.REPO_ROOT, record["source_manifest_sha256"], native_replay=True,
              stage=args.stage, task_index=args.task)
    except BaseException:
        record.update(status="failed", traceback=traceback.format_exc(), elapsed_seconds=time.monotonic() - start)
        write_json(folder / "task.json", record)
        raise


# Read the stage, job index and compute options from the command line.
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--stage", choices=["search", "final"], required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--threads", type=int, default=8)
    main(p.parse_args())
