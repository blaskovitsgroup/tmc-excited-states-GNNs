"""Freeze richer descriptor settings after all 320 audited candidate families."""

import argparse
from datetime import datetime, timezone
from itertools import product
import json
from pathlib import Path

import numpy as np

from revision.audit_descriptor_final import verify_prediction
from revision.audit_richer_predictions import check_receipt
from revision.descriptor_baselines import target_arrays
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.freeze_descriptors import choose
from revision.predict_geometry import load_development
from revision.richer_descriptors import PROTOCOL, load_protocol, task_map
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, sha256_file

SEARCH = "richer_descriptors_20261014"
SEARCH_SHA = "5a3bd47fe0cd1d5e2e97392027462b4a0c4ff40e0aa66faf4fdf58dbfd0c07bc"
SELECTION = "revision/protocol_richer_selection.json"
AUDIT_EXECUTION = "richer_final_preparation_20261014"
AUDIT_SOURCE_SHA = "421a4cd6bb78717e7357b220319bc10dfde775d905a795180df8a98e9c613992"


# Verify that the independent audit came from the expected code before using its results to select
# models.
def verify_auditor_source(root, local):
    # The independent auditor was written after the training snapshot froze.
    verify_snapshot(root, AUDIT_EXECUTION, AUDIT_SOURCE_SHA)
    path = root / "revision/executions" / AUDIT_EXECUTION / "revision/audit_richer_predictions.py"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if local.get("script_sha256") != sha256_file(path):
        raise ValueError("Independent audit source differs from frozen preparation")
    return sha256_file(path)


# Check that the selection covers the prescribed candidates and groups. Each tier, solvent mode and
# target family needs a traceable choice.
def check_selection(selection, protocol):
    if (selection["status"] != "frozen_validation_selection" or selection["scope"] != "richer_training_validation_only"
            or selection["test_data_used"] or selection["test_inference_authorized"]
            or selection["final_seeds"] != protocol["final_seeds"] or selection["tuning_seed"] != protocol["tuning_seed"]
            or selection["search_source_manifest_sha256"] != SEARCH_SHA
            or selection["source_parent_sha256"] != protocol["source_parent_sha256"]):
        raise ValueError("Wrong richer selection scope, seeds or source")
    tiers = [t["name"] for t in protocol["tiers"]]
    order = [s["name"] for s in protocol["settings"]]
    expected = list(product(tiers, protocol["solvent_modes"], protocol["families"]))
    rows = selection["candidates"]
    keys = [(r["tier"], r["solvent_mode"], r["family"], r["setting"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {*product(tiers, protocol["solvent_modes"], protocol["families"], order)}:
        raise ValueError("All 320 unique audited candidates required")
    selected = selection["selected"]
    if [(r["tier"], r["solvent_mode"], r["family"]) for r in selected] != expected:
        # For each candidate, check its settings, seed, tree counts and scores against the protocol.
        # Check the recorded winner against the candidate group.
        raise ValueError("All 80 ordered task-family choices required")
    for row in rows:
        params = next(s for s in protocol["settings"] if s["name"] == row["setting"])
        if row["parameters"] != {k: v for k, v in params.items() if k != "name"} or row["seed"] != protocol["tuning_seed"]:
            raise ValueError("Candidate parameters or tuning seed changed")
        expected_folder = f"revision/results/richer_descriptor_search/{row['tier']}_{row['solvent_mode']}_{row['setting']}/{row['family']}"
        if row["folder"] != expected_folder:
            raise ValueError("Candidate points outside its frozen search task")
        if (not isinstance(row["total_fitted_trees"], int) or row["total_fitted_trees"] <= 0
                or row["native_replay_max_difference"] != 0):
            raise ValueError("Invalid audited complexity or native replay")
    for winner in selected:
        candidates = [r for r in rows if tuple(r[k] for k in ("tier", "solvent_mode", "family")) ==
                      tuple(winner[k] for k in ("tier", "solvent_mode", "family"))]
        if winner != choose(candidates, order):
            raise ValueError("Frozen winner violates validation score/complexity tie rule")


# Check the fingerprints of the supporting files so a selection cannot silently point to changed
# predictions or estimators.
def verify_selection_files(root, selection):
    protocol = load_protocol(root)
    required = {PROTOCOL, protocol["base_protocol"], "outputs/phase1/splits/development.json",
                "outputs/phase1/data_fingerprint.json", "revision/results/richer_descriptor_search_local_audit.json",
                *protocol["input_files"]}
    for row in selection["candidates"]:
        folder = Path(row["folder"])
        required.update(str(folder / name) for name in ("report.json", "validation_predictions.npz"))
        required.update(str(folder.parent / name) for name in ("task.json", "audit.json"))
    if set(selection["verified_files_sha256"]) != required:
        raise ValueError("Incomplete selection evidence bindings")
    for relative, digest in selection["verified_files_sha256"].items():
        path = (root / relative).resolve()
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if not path.is_relative_to(root.resolve()) or sha256_file(path) != digest:
            raise ValueError("Selected evidence changed: " + relative)


# Open the frozen search evidence and require a complete development-only audit. Existing output
# cannot be overwritten by another selection.
def main(args):
    root = args.project_root.resolve()
    out = root / SELECTION
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or out.exists():
        raise ValueError("Isolated project and new selection required")
    verify_snapshot(root, C.REPO_ROOT.name, sha256_file(C.REPO_ROOT / "source_manifest.json"))
    if git_is_dirty(C.REPO_ROOT):
        raise ValueError("Clean selection execution required")
    verify_snapshot(root, SEARCH, SEARCH_SHA)
    protocol = load_protocol(root)
    protocol_hash = sha256_file(root / PROTOCOL)
    local_path = root / "revision/results/richer_descriptor_search_local_audit.json"
    local = json.loads(local_path.read_text())
    # Require the validation search record to say that it did not use the test set.
    expected = {"status": "passed", "stage": "search", "scope": "training_validation_only", "test_data_used": False,
                "test_inference_authorized": False, "n_task_families": 320, "protocol_sha256": protocol_hash,
                "source_manifest_sha256": SEARCH_SHA,
                "script_sha256": verify_auditor_source(root, local)}
    if any(local.get(k) != v for k, v in expected.items()) or len(local["rows"]) != 320:
        raise ValueError("Complete independent richer-search audit required before selection")
    # Match the observed candidate keys with all expected combinations before comparing their scores.
    keys = [(r["tier"], r["mode"], r["setting"], r["family"]) for r in local["rows"]]
    expected_keys = {(*task, f) for task in task_map(protocol) for f in protocol["families"]}
    if len(set(keys)) != 320 or set(keys) != expected_keys:
        raise ValueError("Missing/duplicated independently audited candidate family")
    lookup = {key: row for key, row in zip(keys, local["rows"])}
    data, split = load_development(root)
    files, rows = {}, []

    # Record each evidence file's fingerprint as it is opened. The resulting selection can then
    # identify exactly which artifacts it used.
    def bind(path, expected_hash=None):
        digest = sha256_file(path)
        if expected_hash is not None and digest != expected_hash:
            raise ValueError("Candidate evidence changed")
        files[str(path.relative_to(root))] = digest
        return json.loads(path.read_text()) if path.suffix == ".json" else digest

    bind(local_path)
    for tier, mode, setting in task_map(protocol):
        folder = root / "revision/results/richer_descriptor_search" / f"{tier}_{mode}_{setting}"
        # Reconcile candidate reports and model files with their independent audit records.
        task = bind(folder / "task.json")
        audit_path = folder / "audit.json"
        native = bind(audit_path, local["native_receipts_sha256"][str(audit_path.relative_to(root))])
        if task["audit_sha256"] != sha256_file(audit_path):
            raise ValueError("Task audit binding changed")
        check_receipt(task, native, (tier, mode, setting), protocol, False, protocol_hash, SEARCH_SHA)
        for row in native["rows"]:
            family = row["family"]
            independent = lookup[(tier, mode, setting, family)]
            for name in ("report_sha256", "prediction_sha256"):
                if independent[name] != row[name]:
                    raise ValueError("Independent/native candidate artifacts differ")
            report = bind(folder / family / "report.json", row["report_sha256"])
            prediction = folder / family / "validation_predictions.npz"
            bind(prediction, row["prediction_sha256"])
            if {f"{f['output']}.ubj": f["model_sha256"] for f in report["fits"]} != row["model_sha256"]:
                raise ValueError("Native Booster binding differs from report")
            if report["seed"] != protocol["tuning_seed"] or report["test_data_used"]:
                raise ValueError("Wrong seed or selection scope")
            # Recompute the score from saved validation predictions and choose a setting within each
            # tier, solvent treatment and target family.
            y, mask = target_arrays(data.loc[split["val"]], family)
            with np.load(prediction, allow_pickle=False) as saved:
                score = verify_prediction(saved, split["val"], y, mask, family)
                # Compare the recomputed numbers with their reference values, allowing the stated
                # numerical tolerance.
                np.testing.assert_allclose([score] * 3, [independent["score"], row["score"], report["selection_score"]], rtol=1e-12, atol=1e-12)
            rows.append(row)
    selected = [choose([r for r in rows if (r["tier"], r["solvent_mode"], r["family"]) == key],
                       [s["name"] for s in protocol["settings"]])
                for key in product([t["name"] for t in protocol["tiers"]], protocol["solvent_modes"], protocol["families"])]
    for relative in (PROTOCOL, protocol["base_protocol"], "outputs/phase1/splits/development.json",
                     "outputs/phase1/data_fingerprint.json", *protocol["input_files"]):
        # Write the frozen choices, their provenance and the remaining seeds to fit. The tuning-seed
        # member is reused.
        bind(root / relative)
    result = {"status": "frozen_validation_selection", "scope": "richer_training_validation_only",
              "created_utc": datetime.now(timezone.utc).isoformat(), "test_data_used": False,
              "test_inference_authorized": False, "historical_test_exposure": True,
              "protocol_sha256": protocol_hash, "search_source_manifest_sha256": SEARCH_SHA,
              "source_parent_sha256": protocol["source_parent_sha256"],
              "independent_audit_execution": AUDIT_EXECUTION,
              "independent_audit_source_manifest_sha256": AUDIT_SOURCE_SHA,
              "train_ids_sha256": object_sha256(split["train"]), "validation_ids_sha256": object_sha256(split["val"]),
              "final_seeds": protocol["final_seeds"], "tuning_seed": protocol["tuning_seed"],
              "candidates": rows, "selected": selected, "verified_files_sha256": files,
              "selection_rule": protocol["selection"],
              "seed_reuse": "Reuse the chosen tuning-seed estimators, train only the four remaining fixed seeds. No further setting selection.",
              "limitation": "Validation selected settings and stopping; not an unbiased test estimate or new test authorization.",
              "script_sha256": sha256_file(Path(__file__))}
    check_selection(result, protocol)
    verify_selection_files(root, result)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": result["status"], "candidates": len(rows), "selected": len(selected)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    main(parser.parse_args())
