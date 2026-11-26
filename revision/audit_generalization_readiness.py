"""Bind all inner input/smoke audits to a clean production source, not test use."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_inputs import PROTOCOL_HASH, load_inner, write_json
from revision.generalization_neural import protocol_config
from revision.train_generalization import READINESS, TRAIN_EXECUTION, check_gate_record
from tmqmg_es.provenance import git_commit, git_is_dirty, sha256_file

NEURAL_EXECUTION = "generalization_smoke_auditfix_20261014"
NEURAL_SOURCE = "900a507e90442fa278ad56e3f689113527124b0e88de8c69a08a9ae726ca89bc"
TREE_EXECUTION = "generalization_descriptor_smoke_20261014"
TREE_SOURCE = "01cc4bf3c271ca53de3a21030aef537019a8910ad6fa06298a346fab3a075099"
TREE_AUDIT_EXECUTION = "generalization_descriptor_audit_20261014"
TREE_AUDIT_SOURCE = "d2e8ff79e1659c493f9f852933bf26ec949d58e0c0bbd799d238cb60a9c3937c"
FAMILIES = {"energy", "logf", "band", "peak_energy", "peak_logf", "peak_logwidth", "ct", "nto"}


def add_file(root, files, relative, expected=None):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Readiness evidence outside revision project")
    observed = sha256_file(path)
    if expected is not None and observed != expected:
        raise ValueError("Audit evidence changed: " + str(relative))
    files[str(path.relative_to(root))] = observed
    return path


def check_smoke_audits(neural, descriptor, study, tier):
    common = {"status": "passed", "study": study, "protocol_sha256": PROTOCOL_HASH,
              "test_data_used": False, "held_domain_targets_used": False}
    for record in (neural, descriptor):
        if any(record.get(k) != v for k, v in common.items()):
            raise ValueError("Study smoke audit has not passed")
    if (neural["n_conditions"] != 4 or neural["n_steps_per_condition"] != 2
            or not neural["trained_weights_discarded"] or neural["production_training_authorized"]
            or neural["source_manifest_sha256"] != NEURAL_SOURCE or neural["execution"] != NEURAL_EXECUTION):
        raise ValueError("Wrong neural smoke scope/source")
    if (descriptor["tier"] != tier or not descriptor["smoke"] or descriptor["native_model_replay"]
            or descriptor["source_manifest_sha256"] != TREE_SOURCE
            or descriptor["auditor_source_manifest_sha256"] != TREE_AUDIT_SOURCE
            or set(descriptor["families"]) != FAMILIES):
        raise ValueError("Wrong descriptor smoke scope/source")


def main(args):
    root = args.project_root.resolve()
    path = root / READINESS
    if path.exists():
        raise RuntimeError("Refusing to replace frozen readiness evidence")
    protocol = protocol_config(root)
    for name, digest in ((NEURAL_EXECUTION, NEURAL_SOURCE), (TREE_EXECUTION, TREE_SOURCE),
                         (TREE_AUDIT_EXECUTION, TREE_AUDIT_SOURCE), (TRAIN_EXECUTION, args.training_source_hash)):
        verify_snapshot(root, name, digest)
        if git_is_dirty(root / "revision/executions" / name):
            raise ValueError("Dirty immutable source")
    execution = root / "revision/executions" / TRAIN_EXECUTION
    neural = root / "revision/executions" / NEURAL_EXECUTION
    tree = root / "revision/executions" / TREE_EXECUTION
    tree_audit = root / "revision/executions" / TREE_AUDIT_EXECUTION
    # The production runner/auditor may be new; the tested model/data path may not.
    for item in json.loads((neural / "source_manifest.json").read_text())["files"]:
        relative = item["path"]
        if relative.startswith("tmqmg_es/") or relative in (
                "revision/readout_models.py", "revision/generalization_neural.py", "revision/generalization_inputs.py"):
            if sha256_file(execution / relative) != item["sha256"]:
                raise ValueError("Production implementation differs from passed neural smoke")
    for name in ("revision/train_generalization.py", "revision/audit_generalization_training.py",
                 "revision/audit_generalization_readiness.py"):
        if sha256_file(root / name) != sha256_file(execution / name):
            raise ValueError("Production/checkpoint-audit/release implementation differs")
    files, input_counts = {}, {}
    studies = [s for s, v in protocol["studies"].items() if v["new_training_required"]]
    tiers = [t["name"] for t in protocol["descriptor_training"]["tiers"]]
    for study in studies:
        _, split, _, prep = load_inner(root, study)
        input_counts[study] = {p: len(v) for p, v in split.items()}
        for relative, digest in prep["files_sha256"].items():
            add_file(root, files, relative, digest)
        for name in ("audit.json", "preparation.json", "data_fingerprint.json"):
            add_file(root, files, f"revision/data/generalization/{study}/{name}")
        cache_folder = root / "revision/results/generalization_cache_audit" / study
        cache_audit = cache_folder / "local_receipt_audit.json"
        if not cache_audit.exists():
            cache_audit = cache_folder / "local_tensor_audit.json"
        cache = json.loads(add_file(root, files, cache_audit).read_text())
        if (cache["status"] != "passed" or cache["study"] != study or cache["n_input_types"] != 4
                or cache["test_data_used"] or cache["held_domain_targets_used"]
                or cache["protocol_sha256"] != PROTOCOL_HASH or cache["counts"] != input_counts[study]):
            raise ValueError("Independent physical-cache audit required")
        for rel, digest in cache["receipt_sha256"].items():
            add_file(root, files, rel, digest)
        neural_audit = json.loads(add_file(root, files,
            f"revision/results/generalization_optimizer_smoke/{study}/local_audit.json").read_text())
        if (neural_audit["script_sha256"] != sha256_file(neural / "revision/audit_generalization_smoke.py")
                or neural_audit["execution_commit"] != git_commit(neural)):
            raise ValueError("Unexpected independent neural auditor")
        if len(neural_audit["receipt_sha256"]) != 4:
            raise ValueError("Missing neural smoke receipt")
        for rel, digest in neural_audit["receipt_sha256"].items():
            add_file(root, files, rel, digest)
        for tier in tiers:
            base = Path(f"revision/results/generalization_descriptor_smoke/{study}/{tier}")
            audit = json.loads(add_file(root, files, base / "local_audit.json").read_text())
            check_smoke_audits(neural_audit, audit, study, tier)
            if (audit["script_sha256"] != sha256_file(tree_audit / "revision/audit_generalization_descriptors.py")
                    or audit["auditor_execution_commit"] != git_commit(tree_audit)
                    or audit["execution_commit"] != git_commit(tree)):
                raise ValueError("Unexpected independent descriptor auditor/source")
            native = json.loads(add_file(root, files, base / "native_audit.json", audit["native_audit_sha256"]).read_text())
            add_file(root, files, base / "task.json", audit["task_sha256"])
            if (native["families"] != audit["families"] or not native["native_model_replay"]
                    or native["task_sha256"] != audit["task_sha256"] or native["status"] != "passed"
                    or native["source_manifest_sha256"] != TREE_SOURCE
                    or native["script_sha256"] != sha256_file(tree / "revision/audit_generalization_descriptors.py")
                    or native["execution_commit"] != git_commit(tree)):
                raise ValueError("Independent descriptor audit/native replay disagree")
            for family, hashes in audit["families"].items():
                add_file(root, files, base / family / "report.json", hashes["report_sha256"])
                add_file(root, files, base / family / "validation_predictions.npz", hashes["prediction_sha256"])
    result = {"status": "passed", "scope": "generalization_training_readiness_only",
              "created_utc": datetime.now(timezone.utc).isoformat(), "test_data_used": False,
              "held_domain_targets_used": False, "test_inference_authorized": False,
              "held_domain_inference_authorized": False, "protocol_sha256": PROTOCOL_HASH,
              "training_execution": TRAIN_EXECUTION, "training_source_manifest_sha256": args.training_source_hash,
              "training_commit": git_commit(execution), "studies": studies,
              "neural_conditions": list(protocol["neural_models"]), "descriptor_tiers": tiers,
              "neural_smokes_audited": 44, "descriptor_smokes_audited": 22, "planned_neural_fits": 220,
              "seeds": protocol["seeds"], "inner_counts": input_counts, "verified_files_sha256": files,
              "script_sha256": sha256_file(Path(__file__)),
              "scope_note": "Training only. All physical inner-input, discarded optimizer and three-round descriptor checks passed independent audits; each run rechecks its actual cache hashes. No test/held-domain authorization or ensemble selection."}
    check_gate_record(result, protocol, args.training_source_hash)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, result)
    print(json.dumps({"status": "passed", "neural_smokes": 44, "descriptor_smokes": 22, "new_fits": 220}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--training-source-hash", required=True)
    main(p.parse_args())
