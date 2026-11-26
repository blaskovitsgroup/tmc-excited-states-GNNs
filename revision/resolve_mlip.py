"""Freeze MLIP comparison eligibility before any surrogate inference."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from revision.audit_mlip import collect
from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def strict_force_exclusions(audit, threshold):
    """Resolve only force flags by exclusion, without rewriting the failed audit."""
    if (audit["status"] != "requires_force_review" or audit["force_tolerance_factor"] != 1.0
            or audit["force_threshold_eV_per_angstrom"] != threshold
            or audit.get("force_definition") != "maximum per-atom Euclidean force norm (ASE convergence criterion)"):
        raise ValueError("Unsupported force-review resolution")
    flagged = set()
    seen = set()
    for row in audit["rows"]:
        if row["id"] in seen:
            raise ValueError("Duplicate audit row")
        seen.add(row["id"])
        force = row["recomputed_max_force_eV_per_angstrom"]
        if not math.isfinite(force) or force < 0:
            raise ValueError("Invalid audited force")
        passes = force <= threshold
        if row["force_within_threshold"] != passes:
            raise ValueError("Inconsistent force flag")
        if not passes:
            flagged.add(row["id"])
    if not flagged or flagged != set(audit["force_review_ids"]):
        raise ValueError("Force-review IDs differ from audited rows")
    return flagged


def main(args):
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("MLIP comparison eligibility already frozen")
    root = C.REPO_ROOT / "revision"
    folder = C.REPO_ROOT / args.relaxation
    paths = {
        "protocol": C.REPO_ROOT / args.protocol,
        "audit": C.REPO_ROOT / args.audit,
        "overlap_audit": C.REPO_ROOT / args.overlap,
        "uff_eligibility": root / "protocol_uff_eligibility.json",
        "test_eligibility": root / "protocol_test_eligibility.json",
        "csd_extraction": root / "data/csd_geometries/extraction.csv",
    }
    audit = json.loads(paths["audit"].read_text())
    force_excluded = set()
    if args.exclude_force_review:
        protocol = json.loads(paths["protocol"].read_text())
        force_excluded = strict_force_exclusions(audit, protocol["force_convergence_eV_per_angstrom"])
    if (audit["status"] != "passed" and not force_excluded) or audit["test_data_used"]:
        raise ValueError("MLIP coordinate audit did not pass")
    if not audit["forces_recomputed"]:
        raise ValueError("MLIP audit did not independently recompute forces")
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if audit["protocol_sha256"] != sha256_file(paths["protocol"]):
        raise ValueError("Audit used a different protocol")
    records, tables, _ = collect(folder)
    if audit["relaxation_tables_sha256"] != {p.name: sha256_file(p) for p in tables}:
        raise ValueError("Relaxation tables changed after the audit")
    split = json.loads((C.REPO_ROOT / "outputs/phase1/splits/development.json").read_text())
    accepted = set(records.index[records.status == "converged"])
    if {row["id"] for row in audit["rows"]} != accepted:
        raise ValueError("Audit coverage does not match the accepted set")
    accepted -= force_excluded

    eligible = [m for m in split["val"] if m in accepted]
    geometry_hashes = {}
    for molecule_id in eligible:
        path = folder / "xyz" / f"{molecule_id}.xyz"
        geometry_hashes[molecule_id] = sha256_file(path)
        if geometry_hashes[molecule_id] != records.loc[molecule_id, "xyz_sha256"]:
            raise ValueError("Saved MLIP coordinates changed")

    overlap = json.loads(paths["overlap_audit"].read_text())
    if overlap["excited_state_targets_read"]:
        raise ValueError("Overlap audit scope changed")
    if overlap["original_partition_sha256"] != sha256_file(C.REPO_ROOT / "outputs/phase1/splits/identity_groups.csv"):
        raise ValueError("Overlap audit used a different partition")
    if not any(source["directory"].endswith(str(Path(args.relaxation).name) + "/xyz")
               for source in overlap["geometry_sources"].values()):
        raise ValueError("Overlap audit did not include the MLIP structures")
    excluded = set(json.loads(paths["test_eligibility"].read_text())["excluded_test_ids"])
    for component in overlap["cross_partition_components"]:
        partitions = set(component["partitions"])
        if {"train", "val"}.issubset(partitions):
            raise ValueError("MLIP geometries introduced train-validation overlap")
        tests = {m["id"] for m in component["members"] if m["partition"] == "test"}
        if not tests.issubset(excluded):
            raise ValueError("MLIP geometries introduced unhandled test overlap")

    paired = json.loads(paths["uff_eligibility"].read_text())["eligible_validation_ids"]
    paired_available = [m for m in paired if m in accepted]
    result = {
        "status": "frozen_validation_geometry_eligibility",
        "test_inference_authorized": False, "test_targets_read": False,
        "prediction_errors_used_for_selection": False,
        "relaxation_directory": args.relaxation,
        "evidence_sha256": {str(p.relative_to(C.REPO_ROOT)): sha256_file(p) for p in paths.values()},
        "relaxation_tables_sha256": {p.name: sha256_file(p) for p in tables},
        "eligible_validation_ids": eligible, "ids_sha256": object_sha256(eligible),
        "n_eligible": len(eligible), "n_attempted": int(len(records)),
        "geometry_sha256": geometry_hashes,
        "not_accepted_ids": sorted(set(records.index[records.status != "converged"]) | force_excluded),
        "optimizer_not_accepted_ids": sorted(records.index[records.status != "converged"]),
        "force_audit_excluded_ids": sorted(force_excluded),
        "original_audit_status": audit["status"],
        "force_review_resolution": "Exclude every strict-force flag without changing threshold or original audit" if force_excluded else None,
        "status_counts": records.status.value_counts().to_dict(),
        "paired_uff_cohort_ids": paired_available,
        "paired_uff_cohort_sha256": object_sha256(paired_available),
        "n_paired_uff_cohort": len(paired_available),
        "n_uff_cohort_without_mlip": len([m for m in paired if m not in accepted]),
        "coordinate_rule": ("Accept only optimizer-converged, finite structures whose composition and atom order are "
                            "unchanged and whose minimum interatomic distance is at least 0.35 Angstrom, the same "
                            "criterion used for CSD extraction and UFF eligibility."),
        "comparison": ("Use the paired cohort for the five-source DFT/xTB/CSD/UFF/MLIP validation comparison, and the "
                       "full eligible list for the broader MLIP-only cohort. No model selection uses these results."),
        "coverage_limit": ("MLIP relaxation of CSD-derived starting structures with inherited formal charge and "
                           "closed-shell singlet spin. Convergence is not evidence of correct coordination geometry."),
        "script_sha256": sha256_file(Path(__file__)),
    }
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "n_eligible", "n_attempted", "n_paired_uff_cohort",
                                             "n_uff_cohort_without_mlip", "status_counts")}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--relaxation", default="revision/data/mlip_relaxed_validation")
    parser.add_argument("--protocol", default="revision/protocol_mlip.json")
    parser.add_argument("--audit", default="revision/results/mlip_validation_native_audit.json")
    parser.add_argument("--overlap", default="revision/results/all_geometry_with_mlip_overlap.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--exclude-force-review", action="store_true")
    main(parser.parse_args())
