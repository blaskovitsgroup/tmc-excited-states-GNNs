"""Freeze all richer descriptor members without refitting the tuning seed."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from revision.audit_descriptor_final import verify_prediction
from revision.audit_descriptors import independent_score
from revision.audit_richer_final import check_native_receipt, check_task
from revision.audit_xtb_ensemble import close
from revision.descriptor_baselines import target_arrays
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import energy_calibration, verify_snapshot
from revision.freeze_richer_selection import (SELECTION, SEARCH, SEARCH_SHA,
    check_selection, verify_selection_files, verify_auditor_source)
from revision.predict_geometry import load_development
from revision.richer_descriptors import PROTOCOL, load_protocol
from revision.richer_final import EXECUTION, choices_for_task, task_map
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file

OUTPUT = "revision/protocol_richer_ensembles.json"
FINAL_SHA = "86e93a5e61323d398780f0602687616aadd3fb155d0878f9e067416adf84d656"


def check_members(rows, seeds, choice):
    if len(seeds) != 5 or len(set(seeds)) != 5 or [r["seed"] for r in rows] != seeds:
        raise ValueError("Exactly five ordered fixed seeds required")
    for row in rows:
        if any(row[k] != choice[k] for k in ("tier", "solvent_mode", "family", "setting", "parameters")):
            raise ValueError("Member differs from frozen family selection")


def compute(root):
    protocol = load_protocol(root)
    selection = json.loads((root / SELECTION).read_text())
    check_selection(selection, protocol)
    verify_selection_files(root, selection)
    verify_snapshot(root, SEARCH, SEARCH_SHA)
    verify_snapshot(root, EXECUTION, FINAL_SHA)
    final = root / "revision/executions" / EXECUTION
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / SELECTION) != sha256_file(final / SELECTION):
        raise ValueError("Selection differs from final execution")
    search_audit = json.loads((root / "revision/results/richer_descriptor_search_local_audit.json").read_text())
    verify_auditor_source(root, search_audit)
    data, split = load_development(root)
    if any(selection[f"{name}_ids_sha256"] != object_sha256(split[key])
           for name, key in (("train", "train"), ("validation", "val"))):
        raise ValueError("Development IDs changed")
    bound = dict(selection["verified_files_sha256"])
    bound[SELECTION] = sha256_file(root / SELECTION)
    all_rows = {}
    for index in range(len(task_map(protocol))):
        identity, choices = choices_for_task(protocol, selection, index)
        tier, mode, seed = identity
        folder = root / "revision/results/richer_descriptor_final" / f"{tier}_{mode}_seed{seed}"
        paths = [folder / "task.json", folder / "audit.json",
                 root / "revision/results/richer_descriptor_final_local_audit" / f"{tier}_{mode}_seed{seed}.json"]
        task, native, local = [json.loads(p.read_text()) for p in paths]
        check_task(task, identity, choices, protocol, index, bound[SELECTION], FINAL_SHA,
                   sha256_file(root / PROTOCOL), False)
        check_native_receipt(native, identity, choices, bound[SELECTION], FINAL_SHA, sha256_file(root / PROTOCOL))
        expected = {"status": "passed_independent_local_audit", "scope": "training_validation_only",
                    "test_data_used": False, "test_inference_authorized": False,
                    "n_task_families": 8, "source_manifest_sha256": FINAL_SHA,
                    "selection_sha256": bound[SELECTION], "protocol_sha256": sha256_file(root / PROTOCOL),
                    "native_audit_sha256": sha256_file(paths[1]), "task_sha256": sha256_file(paths[0]),
                    "script_sha256": sha256_file(final / "revision/audit_richer_final.py")}
        if any(local.get(k) != v for k, v in expected.items()) or len(local["rows"]) != 8:
            raise ValueError("Invalid independent final audit")
        if (task["audit_sha256"] != sha256_file(paths[1])
                or task["script_sha256"] != sha256_file(final / "revision/richer_final.py")
                or native["script_sha256"] != expected["script_sha256"]):
            raise ValueError("Changed final audit/source binding")
        for path in paths:
            bound[str(path.relative_to(root))] = sha256_file(path)
        for choice, row, native_row in zip(choices, local["rows"], native["rows"]):
            if (row["tier"], row["solvent_mode"], row["seed"], row["family"]) != (*identity, choice["family"]):
                raise ValueError("Reordered or missing local family")
            close(row, {k: native_row[k] for k in row})
            all_rows[(tier, mode, seed, row["family"])] = row
    models = {}
    for tier, mode in product([t["name"] for t in protocol["tiers"]], protocol["solvent_modes"]):
        families, calibration = {}, None
        for family in protocol["families"]:
            choice = next(c for c in selection["selected"] if (c["tier"], c["solvent_mode"], c["family"]) == (tier, mode, family))
            rows = [choice if s == protocol["tuning_seed"] else all_rows[(tier, mode, s, family)]
                    for s in protocol["final_seeds"]]
            check_members(rows, protocol["final_seeds"], choice)
            y, mask = target_arrays(data.loc[split["val"]], family)
            predictions, members = [], []
            for row in rows:
                folder = root / row["folder"]
                for filename, key in (("report.json", "report_sha256"), ("validation_predictions.npz", "prediction_sha256")):
                    path = folder / filename
                    if sha256_file(path) != row[key]:
                        raise ValueError("Changed member artifact")
                    bound[str(path.relative_to(root))] = row[key]
                # Read the saved predictions for this calculation. The model need not be trained
                # again to check its scores.
                with np.load(folder / "validation_predictions.npz", allow_pickle=False) as saved:
                    close(verify_prediction(saved, split["val"], y, mask, family), row["score"])
                    predictions.append(saved["prediction"].astype(np.float64))
                members.append({k: row[k] for k in ("seed", "folder", "report_sha256", "prediction_sha256", "model_sha256")})
            stack = np.stack(predictions)
            mean = stack.mean(0)
            families[family] = {"setting": choice["setting"], "parameters": choice["parameters"],
                                "members": members, "valid_labels_by_solvent_output": mask.sum(0).tolist(),
                                "validation_score": independent_score(y, mask, mean, family)}
            if family == "energy":
                calibration = energy_calibration(stack, y, mask)
                # Separate explicit sums check the population-variance calculation.
                manual_mean = sum(predictions) / 5
                manual_var = sum((p - manual_mean)**2 for p in predictions) / 5
                scale = np.mean((manual_mean[mask] - y[mask])**2 / np.maximum(manual_var[mask], 1e-8))
                close(calibration["epistemic_variance_scale"], float(scale))
            print(f"Verified {tier}/{mode}/{family}", flush=True)
        models[f"{tier}_{mode}"] = {"families": families, "energy_uncertainty_calibration": calibration}
    return finite_json({"status": "frozen_richer_validation_ensembles", "fixed_seeds": protocol["final_seeds"],
        "models": models, "verified_files_sha256": bound, "states": 30, "solvents": list(C.SOLVENTS),
        "test_data_used": False, "test_inference_authorized": False, "held_domain_inference_authorized": False,
        "new_model_inference": False, "historical_test_exposure": True,
        "aggregation": "Five fixed members; mean regression predictions/class probabilities; expm1 only after logf averaging.",
        "limits": "Previously inspected validation selected settings/stopping and fitted calibration; not fresh holdout performance. CT/NTO label only the qualifying visible transition."})


def main(args):
    root = args.project_root.resolve()
    out = root / OUTPUT
    source = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source)
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or out.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("New output and clean isolated execution required")
    result = compute(root)
    result.update(execution=C.REPO_ROOT.name, source_manifest_sha256=source, runtime=runtime_manifest(C.REPO_ROOT))
    result["content_sha256"] = object_sha256(result)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    main(parser.parse_args())
