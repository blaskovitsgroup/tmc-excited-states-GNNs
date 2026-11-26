"""Resolve numerical diagnostics and freeze UFF eligibility before prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def validate_cache_diagnostics(audit, diagnostic):
    flagged = {r["id"]: r for r in audit["rows"] if not r["energy_matches"]}
    rows = diagnostic["rows"]
    if len(rows) != len(flagged) or {r["id"] for r in rows} != set(flagged):
        raise ValueError("Missing or duplicate cache diagnostic")
    for row in rows:
        if not all(np.isfinite(value) for value in row.values() if isinstance(value, (int, float))):
            raise ValueError("Nonfinite cache diagnostic")
        if row["return_code"] != 0 or not row["coordinates_unchanged_by_cache_reset"]:
            raise ValueError("Diagnostic changed coordinates or did not converge")
        if row["max_coordinate_difference_from_original_angstrom"] > 5.1e-11:
            raise ValueError("Native diagnostic does not reproduce saved coordinates to ten decimals")
        if abs(row["cached_minus_original_recorded_kcal_mol"]) > 1e-10:
            raise ValueError("Native diagnostic does not reproduce recorded energy")
        for key in ("initialized_minus_explicit_kcal_mol", "repeated_minus_explicit_kcal_mol"):
            if abs(row[key]) > 1e-10:
                raise ValueError("Cache-cleared energy is not reproducible")
        residual = flagged[row["id"]]["energy_recomputation_difference_kcal_mol"] - row["initialized_minus_cached_kcal_mol"]
        if abs(residual) > audit["energy_comparison_tolerance"]["atol_kcal_mol"]:
            raise ValueError("Cache reset does not explain original audit within its absolute tolerance")


def main(args):
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("UFF comparison eligibility already frozen")
    root = C.REPO_ROOT / "revision"
    paths = {"native_audit": root / "results/uff_validation_native_audit.json",
             "cache_diagnostic": root / "results/uff_cache_diagnostic_native.json",
             "overlap_audit": root / "results/all_geometry_with_uff_overlap.json",
             "optimization_summary": root / "data/uff_optimized_validation/summary.json",
             "optimization_table": root / "data/uff_optimized_validation/optimization.csv",
             "uff_protocol": root / "protocol_uff.json",
             "csd_extraction": root / "data/csd_geometries/extraction.csv",
             "test_eligibility": root / "protocol_test_eligibility.json"}
    audit = json.loads(paths["native_audit"].read_text())
    diagnostic = json.loads(paths["cache_diagnostic"].read_text())
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if diagnostic["audit_sha256"] != sha256_file(paths["native_audit"]):
        raise ValueError("Cache diagnostic audited different inputs")
    summary = json.loads(paths["optimization_summary"].read_text())
    if diagnostic["rdkit_version"] != summary["rdkit_version"]:
        raise ValueError("Diagnostic did not use the native optimization version")
    validate_cache_diagnostics(audit, diagnostic)
    if audit["test_data_used"] or audit["optimization_summary_sha256"] != sha256_file(paths["optimization_summary"]):
        raise ValueError("UFF scope or summary changed")
    if summary["optimization_table_sha256"] != sha256_file(paths["optimization_table"]) or summary["protocol_sha256"] != sha256_file(paths["uff_protocol"]):
        raise ValueError("UFF optimization evidence changed")
    records = pd.read_csv(paths["optimization_table"]).set_index("id", verify_integrity=True)
    if set(r["id"] for r in audit["rows"]) != set(records.index[records.status == "converged"]):
        raise ValueError("UFF convergence accounting mismatch")
    split = json.loads((C.REPO_ROOT / "outputs/phase1/splits/development.json").read_text())
    clash_ids = {r["id"] for r in audit["rows"] if r["has_overlapping_sites"]}
    eligible = [m for m in split["val"] if m in records.index and records.loc[m, "status"] == "converged" and m not in clash_ids]
    geometry_hashes = {}
    for m in eligible:
        path = root / "data/uff_optimized_validation/xyz" / f"{m}.xyz"
        geometry_hashes[m] = sha256_file(path)
        if geometry_hashes[m] != records.loc[m, "xyz_sha256"]:
            raise ValueError("Saved UFF coordinates changed")
    overlap = json.loads(paths["overlap_audit"].read_text())
    if overlap["excited_state_targets_read"] or overlap["original_partition_sha256"] != sha256_file(C.REPO_ROOT / "outputs/phase1/splits/identity_groups.csv"):
        raise ValueError("Overlap audit scope or partition changed")
    if overlap["geometry_sources"]["g3"]["n_geometries"] != len(audit["rows"]) or not overlap["geometry_sources"]["g3"]["directory"].endswith("uff_optimized_validation/xyz"):
        raise ValueError("Overlap audit did not include these UFF structures")
    # The complete component check is performed below against the original
    # frozen test exclusions, without opening any test prediction or target.
    test_guard = json.loads(paths["test_eligibility"].read_text())
    cross = overlap["cross_partition_components"]
    excluded = set(test_guard["excluded_test_ids"])
    for component in cross:
        partitions = set(component["partitions"])
        if {"train", "val"}.issubset(partitions):
            raise ValueError("UFF introduced train-validation overlap")
        tests = {m["id"] for m in component["members"] if m["partition"] == "test"}
        if not tests.issubset(excluded):
            raise ValueError("UFF introduced unhandled test overlap")
    result = {"status": "frozen_validation_geometry_eligibility", "test_inference_authorized": False,
              "test_targets_read": False, "prediction_errors_used_for_selection": False,
              "evidence_sha256": {str(p.relative_to(C.REPO_ROOT)): sha256_file(p) for p in paths.values()},
              "eligible_validation_ids": eligible, "ids_sha256": object_sha256(eligible), "n_eligible": len(eligible),
              "geometry_sha256": geometry_hashes, "n_attempted": len(records), "n_native_converged": len(audit["rows"]),
              "excluded_clash_ids": sorted(clash_ids), "not_converged_ids": sorted(records.index[records.status != "converged"]),
              "energy_resolution": "Native replay reproduces all 11 flagged saved coordinate sets and recorded energies. Clearing the distance cache without moving atoms removes the energy discrepancy within the original audit's absolute tolerance. Original flags and energies are retained, not rewritten.",
              "coordinate_rule": "Exclude interatomic separation below 0.35 Angstrom, the same overlap criterion used for CSD extraction; retain all other converged inputs regardless of model errors or displacement from DFT.",
              "comparison": "Use these identical IDs for DFT, xTB, CSD and UFF validation comparisons of SchNet/PaiNN; no new fit or model selection from this comparison.",
              "coverage_limit": "Known-topology native-UFF-supported subset only; not general validation of arbitrary uploaded XYZ geometries.",
              "script_sha256": sha256_file(Path(__file__))}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "n_eligible", "n_attempted", "n_native_converged", "excluded_clash_ids")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
