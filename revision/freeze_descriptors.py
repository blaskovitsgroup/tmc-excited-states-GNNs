"""Freeze scalar-baseline settings after complete validation-only audits."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from revision.audit_descriptors import independent_score
from revision.descriptor_baselines import target_arrays
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def choose(candidates, setting_order):
    if len(candidates) != len(setting_order) or {r["setting"] for r in candidates} != set(setting_order):
        raise ValueError("A complete, unique set of candidate settings is required")
    if not all(np.isfinite(r["score"]) for r in candidates):
        raise ValueError("Nonfinite selection score")
    minimum = min(r["score"] for r in candidates)
    tied = [r for r in candidates if r["score"] <= minimum + 1e-6]
    return min(tied, key=lambda r: (r["total_fitted_trees"], r["parameters"]["max_depth"], setting_order.index(r["setting"])))


def main(args):
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Descriptor selection is already frozen")
    protocol_path = C.REPO_ROOT / "revision/protocol_descriptors.json"
    protocol = json.loads(protocol_path.read_text())
    data, split = load_development(C.REPO_ROOT)
    rows, audit_hashes, parent_hashes = [], {}, set()
    for stage, path in [("initial", args.initial_audit), ("search", args.search_audit)]:
        path = revision_output(path)
        audit = json.loads(path.read_text())
        if audit["status"] != "passed" or audit["scope"] != "training_validation_only" or audit["stage"] != stage:
            raise ValueError("Invalid descriptor audit")
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if not audit["model_hashes_verified"] or audit["protocol_sha256"] != sha256_file(protocol_path):
            raise ValueError("Missing model-integrity proof or changed protocol")
        expected = 48 if stage == "initial" else 144
        if audit["n_task_families"] != expected or len(audit["rows"]) != expected:
            raise ValueError("Incomplete audited search")
        audit_hashes[str(path.relative_to(C.REPO_ROOT))] = sha256_file(path)
        parent_hashes.add(audit["source_parent_sha256"])
        rows.extend(audit["rows"])
    if len(parent_hashes) != 1:
        raise ValueError("Search stages used different parent descriptor sources")
    expected_keys = set(product(protocol["initial_tiers"], protocol["solvent_modes"], protocol["families"], [s["name"] for s in protocol["settings"]]))
    keys = [(r["tier"], r["solvent_mode"], r["family"], r["setting"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected_keys:
        raise ValueError("Missing or duplicated audited candidate")
    for row in rows:
        folder = revision_output(C.REPO_ROOT / row["folder"])
        if sha256_file(folder / "report.json") != row["report_sha256"] or sha256_file(folder / "validation_predictions.npz") != row["prediction_sha256"]:
            raise ValueError("Retrieved report or predictions changed after audit")
        report = json.loads((folder / "report.json").read_text())
        if report["seed"] != protocol["tuning_seed"] or report["test_data_used"]:
            raise ValueError("Invalid tuning seed or scope")
        y, mask = target_arrays(data.loc[split["val"]], row["family"])
        # Read the saved predictions for this calculation. The model need not be trained again to
        # check its scores.
        with np.load(folder / "validation_predictions.npz", allow_pickle=False) as saved:
            if saved["molecule_ids"].tolist() != split["val"]:
                raise ValueError("Wrong validation IDs")
            np.testing.assert_array_equal(saved["mask"], mask)
            if row["family"] in ("peak_logf", "peak_logwidth"):
                # Compare the recomputed numbers with their reference values, allowing the stated
                # numerical tolerance.
                np.testing.assert_allclose(saved["target"], y, rtol=1e-14, atol=1e-14, equal_nan=True)
            else:
                np.testing.assert_equal(saved["target"], y)
            score = independent_score(y, mask, saved["prediction"], row["family"])
            np.testing.assert_allclose(score, row["score"], rtol=1e-12, atol=1e-12)
    order = [s["name"] for s in protocol["settings"]]
    selected = []
    for tier, mode, family in product(protocol["initial_tiers"], protocol["solvent_modes"], protocol["families"]):
        candidates = [r for r in rows if (r["tier"], r["solvent_mode"], r["family"]) == (tier, mode, family)]
        winner = choose(candidates, order)
        selected.append({**winner, "candidate_scores": {r["setting"]: r["score"] for r in candidates}})
    result = {
        "status": "frozen_validation_selection", "scope": "initial_scalar_tiers_only",
        "test_inference_authorized": False, "test_data_used": False,
        "protocol_sha256": sha256_file(protocol_path), "audit_sha256": audit_hashes,
        "source_parent_sha256": parent_hashes.pop(),
        "train_ids_sha256": object_sha256(split["train"]), "validation_ids_sha256": object_sha256(split["val"]),
        "final_seeds": protocol["final_seeds"], "tuning_seed": protocol["tuning_seed"],
        "selection_rule": protocol["selection"],
        "exact_complexity_tie_rule": "Total saved fitted trees (four trees per CT boosting round), then depth; a remaining exact tie follows original protocol setting order.",
        "seed_reuse": "Retain the selected tuning-seed model as the first final member; fit the other four prespecified seeds without further setting selection.",
        "validation_bias_note": "The tuning-seed score selected these settings; do not treat it or the resulting ensemble validation error as unbiased held-out performance.",
        "local_verification": "All 192 retrieved prediction arrays, targets, masks, report hashes and scores independently checked. Booster hashes and iteration counts verified in the native-runtime audits.",
        "selected": selected, "script_sha256": sha256_file(Path(__file__))}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Frozen {len(selected)} family settings; no test inference authorized", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--initial-audit", type=Path, required=True)
    p.add_argument("--search-audit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
