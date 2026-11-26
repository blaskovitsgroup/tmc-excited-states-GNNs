"""Freeze per-study/tier/family settings only after all inner-search audits."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_descriptor_runs import SELECTION, check_selection, task_map
from revision.generalization_inputs import PROTOCOL_HASH, load_protocol, write_json
from revision.train_generalization import READINESS, training_gate
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, sha256_file


def choose(rows, settings):
    order = [p["name"] for p in settings]
    if len(rows) != len(order) or {r["setting"] for r in rows} != set(order):
        raise ValueError("All candidate settings required before selection")
    if all(r["score"] is None for r in rows):
        selected = next(r for r in rows if r["setting"] == "original_fixed")
        return dict(selected, untuned_no_validation_labels=True)
    if any(r["score"] is None or not np.isfinite(r["score"]) for r in rows):
        raise ValueError("Partial/nonfinite candidate scores must be diagnosed, not dropped")
    minimum = min(r["score"] for r in rows)
    tied = [r for r in rows if r["score"] <= minimum + 1e-6]
    selected = min(tied, key=lambda r: (r["total_fitted_trees"], r["parameters"]["max_depth"], order.index(r["setting"])))
    return dict(selected, untuned_no_validation_labels=False)


def main(args):
    root = args.project_root.resolve()
    destination = root / SELECTION
    if destination.exists():
        raise RuntimeError("Refusing to replace frozen generalization selection")
    training_gate(root, require_current_execution=False)
    protocol, _, _ = load_protocol(root)
    execution = root / "revision/executions" / args.execution
    verify_snapshot(root, args.execution, args.source_hash)
    if git_is_dirty(execution) or C.REPO_ROOT.resolve() != execution.resolve():
        raise ValueError("Search source changed")
    auditor_sha = sha256_file(execution / "revision/audit_generalization_descriptors.py")
    files, candidates = {}, []

    def bind(path, expected=None):
        path = path.resolve()
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if not path.is_relative_to(root):
            raise ValueError("Selection evidence outside project")
        digest = sha256_file(path)
        if expected is not None and digest != expected:
            raise ValueError("Changed candidate evidence: " + str(path))
        files[str(path.relative_to(root))] = digest
        return json.loads(path.read_text()) if path.suffix == ".json" else digest

    readiness = sha256_file(root / READINESS)
    settings = protocol["descriptor_training"]["candidate_settings"]
    for index, (study, tier, name) in enumerate(task_map(protocol, "search")):
        folder = root / "revision/results/generalization_descriptor_search" / study / tier / name
        native, independent = (bind(folder / p) for p in ("native_audit.json", "local_audit.json"))
        common = {"status": "passed", "study": study, "tier": tier, "smoke": False, "stage": "search", "task": index,
                  "seed": protocol["descriptor_training"]["tuning_seed"], "protocol_sha256": PROTOCOL_HASH,
                  "test_data_used": False, "held_domain_targets_used": False, "selection_sha256": None,
                  "readiness_sha256": readiness, "source_manifest_sha256": args.source_hash,
                  "execution_commit": git_commit(execution), "auditor_source_manifest_sha256": args.source_hash,
                  "auditor_execution_commit": git_commit(execution), "script_sha256": auditor_sha}
        for record in (native, independent):
            if any(record.get(k) != v for k, v in common.items()):
                raise ValueError("Candidate lacks a matching completed independent/native audit")
        if (not native["native_model_replay"] or independent["native_model_replay"]
                or independent["native_audit_sha256"] != sha256_file(folder / "native_audit.json")
                or independent["families"] != native["families"]
                or set(independent["families"]) != set(protocol["families"])):
            raise ValueError("Candidate audit families/replay differ")
        task = bind(folder / "task.json", independent["task_sha256"])
        if native["task_sha256"] != independent["task_sha256"]:
            raise ValueError("Different task records in native and local audits")
        for family in protocol["families"]:
            hashes = independent["families"][family]
            report = bind(folder / family / "report.json", hashes["report_sha256"])
            bind(folder / family / "validation_predictions.npz", hashes["prediction_sha256"])
            parameters = next(p for p in settings if p["name"] == name)
            if (report["setting"] != parameters or task["settings_by_family"][family] != parameters
                    or independent["settings_by_family"][family] != parameters
                    or report["seed"] != common["seed"]):
                raise ValueError("Candidate setting or seed changed")
            candidates.append({"study": study, "tier": tier, "family": family, "setting": name,
                               "parameters": parameters, "seed": common["seed"], "score": report["selection_score"],
                               "metric": report["selection_metric"],
                               "total_fitted_trees": sum(f["fitted_trees"] for f in report["fits"]),
                               "candidate_path": str(folder.relative_to(root)),
                               "report_sha256": hashes["report_sha256"], "prediction_sha256": hashes["prediction_sha256"],
                               "native_audit_sha256": sha256_file(folder / "native_audit.json"),
                               "local_audit_sha256": sha256_file(folder / "local_audit.json")})
    selected = []
    studies = [s for s, v in protocol["studies"].items() if v["new_training_required"]]
    for study in studies:
        for tier in protocol["descriptor_training"]["tiers"]:
            for family in protocol["families"]:
                rows = [r for r in candidates if (r["study"], r["tier"], r["family"]) == (study, tier["name"], family)]
                selected.append(choose(rows, settings))
    result = {"status": "frozen_inner_validation_selection", "created_utc": datetime.now(timezone.utc).isoformat(),
              "protocol_sha256": PROTOCOL_HASH, "test_data_used": False, "held_domain_targets_used": False,
              "test_inference_authorized": False, "held_domain_inference_authorized": False,
              "seeds": protocol["seeds"], "candidate_tasks_audited": 88, "candidate_families_audited": len(candidates),
              "search_execution": args.execution, "search_source_manifest_sha256": args.source_hash,
              "readiness_sha256": readiness, "selected": selected, "candidates": candidates,
              "verified_files_sha256": files, "script_sha256": sha256_file(Path(__file__)),
              "scope": "Settings chosen separately using each study's own inner validation. Selected tuning-seed estimators are reused, not refitted. All four remaining fixed seeds must finish and audit before ensemble/calibration freeze. No outer inference authorization."}
    check_selection(result, protocol)
    write_json(destination, result)
    print(json.dumps({"status": result["status"], "candidates": len(candidates), "selected": len(selected)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--execution", required=True)
    p.add_argument("--source-hash", required=True)
    main(p.parse_args())
