"""Audited richer descriptor inputs for canonical saved-validation comparisons."""

import json

import numpy as np

from revision.audit_descriptor_final import verify_prediction
from revision.audit_richer_ensembles import MANIFEST_SHA, SOURCE_SHA
from revision.audit_xtb_ensemble import close
from revision.descriptor_baselines import target_arrays
from revision.descriptor_comparison_adapter import adapt_predictions
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.richer_ensembles import OUTPUT
from revision.xtb_training_comparison import member_records
from tmqmg_es.provenance import git_commit, object_sha256, sha256_file

AUDIT_EXECUTION = "richer_ensemble_audit_20261017"
AUDIT_SOURCE = "aa83adc1ef6be451e2a60cc1f636d781830deadc1837b0d7b0c22d29605134a4"


def member_summary(arrays, validation, seeds, manifest):
    if manifest.get("kind") != "richer_descriptor":
        return member_records(arrays, validation, seeds, manifest)
    if [m["seed"] for m in manifest["members"]] != seeds:
        raise ValueError("Descriptor member order changed")
    result = member_records(arrays, validation, seeds, None)
    for row, member in zip(result, manifest["members"]):
        row["descriptor_families"] = member["families"]
    return result


def load_condition(root, name, parent, table, split):
    path = root / OUTPUT
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or sha256_file(path) != MANIFEST_SHA:
        raise ValueError("Isolated root and frozen richer manifest required")
    record = json.loads(path.read_text())
    if (object_sha256({k: v for k, v in record.items() if k != "content_sha256"})
            != record["content_sha256"] or record["fixed_seeds"] != parent["seeds"]):
        raise ValueError("Changed manifest content or seeds")
    verify_snapshot(root, record["execution"], SOURCE_SHA)
    verify_snapshot(root, AUDIT_EXECUTION, AUDIT_SOURCE)
    audit_root = root / "revision/executions" / AUDIT_EXECUTION
    receipts = []
    for suffix in ("local", "native"):
        receipt = json.loads((root / f"revision/results/richer_ensembles_{suffix}_audit.json").read_text())
        expected = {"status": "passed", "manifest_sha256": MANIFEST_SHA,
                    "source_manifest_sha256": AUDIT_SOURCE, "configurations": 10,
                    "families_checked": 80, "n_validation_molecules": len(split["val"]),
                    "states": 30, "test_data_used": False, "held_domain_targets_used": False,
                    "new_model_inference": False,
                    "script_sha256": sha256_file(audit_root / "revision/audit_richer_ensembles.py")}
        if (any(receipt.get(k) != v for k, v in expected.items())
                or receipt["runtime"]["git_dirty"]
                or receipt["runtime"]["git_commit"] != git_commit(audit_root)):
            raise ValueError("Invalid richer ensemble audit")
        receipts.append({k: v for k, v in receipt.items() if k != "runtime"})
    close(*receipts)
    for relative, digest in record["verified_files_sha256"].items():
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(root / relative) != digest:
            raise ValueError("Changed bound descriptor evidence: " + relative)
    model = record["models"][name]
    families = {}
    members = [{"seed": seed, "families": {}} for seed in parent["seeds"]]
    for family, entry in model["families"].items():
        if [m["seed"] for m in entry["members"]] != parent["seeds"]:
            raise ValueError("Changed family seed order")
        y, mask = target_arrays(table.loc[split["val"]], family)
        values = []
        for i, member in enumerate(entry["members"]):
            folder = root / member["folder"]
            report_path, prediction_path = folder / "report.json", folder / "validation_predictions.npz"
            if (sha256_file(report_path) != member["report_sha256"]
                    or sha256_file(prediction_path) != member["prediction_sha256"]):
                raise ValueError("Changed family report or predictions")
            report = json.loads(report_path.read_text())
            with np.load(prediction_path, allow_pickle=False) as saved:
                verify_prediction(saved, split["val"], y, mask, family)
                values.append(saved["prediction"].copy())
            members[i]["families"][family] = {"setting": entry["setting"],
                "parameters": entry["parameters"], "fits": report["fits"],
                "elapsed_seconds": report["elapsed_seconds"], "folder": member["folder"],
                "report_sha256": member["report_sha256"]}
        families[family] = {"ids": split["val"], "seeds": parent["seeds"],
                            "prediction": np.stack(values)}
    return adapt_predictions(families, split["val"], parent["seeds"]), {
        "kind": "richer_descriptor", "architecture": {"condition": name,
        "model": "XGBoost", "manifest_sha256": MANIFEST_SHA}, "members": members}
