"""Launch scratch-only inner fits after the complete independent release gate."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from revision.audit_model_capacity import capacity
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_inputs import PROTOCOL_HASH, load_inner, write_json
from revision.generalization_neural import cache_gate, make_config, protocol_config
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, runtime_manifest, sha256_file
from tmqmg_es.train.trainer import build_model, set_reproducible_seed, train

READINESS = "revision/results/generalization_training_readiness.json"
TRAIN_EXECUTION = "generalization_training_20261014"


# Decode the cluster array index into a study, a model condition and a seed. The seed changes fastest
# in the job ordering.
def task_spec(protocol, index):
    studies = [s for s, v in protocol["studies"].items() if v["new_training_required"]]
    conditions, seeds = list(protocol["neural_models"]), protocol["seeds"]
    # Jobs are numbered by study first, model condition second and seed last.
    per_study = len(conditions) * len(seeds)
    if not 0 <= index < len(studies) * per_study:
        raise ValueError("Generalization array index outside frozen plan")
    # Integer division locates the study and condition. The remainder picks the seed.
    return studies[index // per_study], conditions[(index % per_study) // len(seeds)], seeds[index % len(seeds)]


# Check the readiness report against the required studies, expected fits and data-access rules.
def check_gate_record(record, protocol, source_hash):
    studies = [s for s, v in protocol["studies"].items() if v["new_training_required"]]
    expected = {"status": "passed", "scope": "generalization_training_readiness_only",
                "test_data_used": False, "held_domain_targets_used": False,
                "test_inference_authorized": False, "held_domain_inference_authorized": False,
                "protocol_sha256": PROTOCOL_HASH, "training_execution": TRAIN_EXECUTION,
                "training_source_manifest_sha256": source_hash, "studies": studies,
                "neural_conditions": list(protocol["neural_models"]),
                "descriptor_tiers": [t["name"] for t in protocol["descriptor_training"]["tiers"]],
                "neural_smokes_audited": 44, "descriptor_smokes_audited": 22,
                "planned_neural_fits": 220, "seeds": protocol["seeds"]}
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("Complete independent generalization training release is required")
    # Require supporting audits for the inner inputs and the preliminary optimizer and descriptor
    # runs.
    required = set()
    for study in studies:
        required.add(f"revision/data/generalization/{study}/audit.json")
        required.add(f"revision/results/generalization_optimizer_smoke/{study}/local_audit.json")
        for tier in expected["descriptor_tiers"]:
            required.add(f"revision/results/generalization_descriptor_smoke/{study}/{tier}/local_audit.json")
    if not required <= set(record["verified_files_sha256"]):
        raise ValueError("Release receipt omits an independently audited study/condition")


# Verify the released code and the fingerprints of the evidence files. A changed input invalidates
# the previous readiness check.
def training_gate(root, require_current_execution=True):
    protocol = protocol_config(root)
    path = root / READINESS
    record = json.loads(path.read_text())
    execution = root / "revision/executions" / TRAIN_EXECUTION
    digest = sha256_file(execution / "source_manifest.json")
    check_gate_record(record, protocol, digest)
    verify_snapshot(root, TRAIN_EXECUTION, digest)
    if git_is_dirty(execution) or record["training_commit"] != git_commit(execution):
        raise ValueError("Training source changed after readiness audit")
    # Check that the files used to approve training still have their recorded contents.
    for relative, expected in record["verified_files_sha256"].items():
        path = (root / relative).resolve()
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if not path.is_relative_to(root.resolve()) or sha256_file(path) != expected:
            raise ValueError("Readiness evidence changed: " + relative)
    if require_current_execution and (C.REPO_ROOT != execution or git_is_dirty(C.REPO_ROOT)):
        raise ValueError("Only the released immutable source can launch full fits")
    return record


# Load the requested configuration, refuse to reuse an existing output directory and open the
# isolated inner dataset.
def main(args):
    root = args.project_root.resolve()
    # This runner expects the original cluster workspace and coordinate directory.
    if root != Path("/scratch/ismael/V3_After_Rev") or C.XYZ_DIR.resolve() != Path("/scratch/ismael/tmqmg_es_data/xyz"):
        raise ValueError("Full generalization fits require the isolated native execution and audited DFT inputs")
    readiness = training_gate(root)
    protocol = protocol_config(root)
    # Use the split prepared for this study to fit one condition with one seed.
    cfg = make_config(root, args.study, args.condition, args.seed, protocol)
    out = Path(cfg.out_dir)
    if out.exists():
        raise RuntimeError("Refusing to overwrite/restart an existing generalization run")
    # Verify the cache, available GPU environment and model size before spending time on training.
    table, split, fingerprint, _ = load_inner(root, args.study)
    checked = cache_gate(root, args.study, cfg, table, split, fingerprint)
    runtime = runtime_manifest(C.REPO_ROOT)
    if not runtime["slurm_job_id"] or not runtime["torch"]["cuda_available"]:
        raise ValueError("Native CUDA/SLURM runtime required")
    set_reproducible_seed(cfg.seed)
    model = build_model(cfg)
    # Count trainable parameters to check that the model matches the study design.
    counts = capacity(model)
    if counts["trainable_parameters"] != protocol["neural_models"][args.condition]["parameters"]:
        raise ValueError("Frozen architecture capacity changed")
    # Record the initialization and its provenance, then hand the verified configuration to the
    # shared trainer for the actual fit.
    out.mkdir(parents=True)
    write_json(out / "revision_initialization.json", {
        "study": args.study, "condition": args.condition, "seed": args.seed,
        "protocol_sha256": PROTOCOL_HASH, "initialization": "scratch",
        "test_data_used": False, "held_domain_targets_used": False, "cache_audit": checked,
        "readiness_sha256": sha256_file(root / READINESS),
        "training_source_manifest_sha256": readiness["training_source_manifest_sha256"],
        "label_support_sha256": sha256_file(root / "revision/data/generalization" / args.study / "label_support.json"),
        "config": asdict(cfg), "capacity": counts, "runtime": runtime})
    del model
    # Run the benchmark trainer with the split and settings checked above.
    train(cfg)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--study", required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--seed", type=int, required=True)
    main(p.parse_args())
