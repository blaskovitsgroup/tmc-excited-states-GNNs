"""Freeze representation-overlap exclusions without accessing test targets."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file


def excluded_test_ids(components):
    excluded = set()
    for component in components:
        partitions = set(component["partitions"])
        if {"train", "val"}.issubset(partitions):
            raise ValueError("Training-validation overlap requires a separate development protocol amendment")
        if "test" not in partitions or not partitions.intersection({"train", "val"}):
            raise ValueError("Unrecognized cross-partition component")
        excluded.update(row["id"] for row in component["members"] if row["partition"] == "test")
    return sorted(excluded)


def main(args):
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Eligibility has already been frozen")
    audit = json.loads(args.audit.read_text())
    identities_path = C.REPO_ROOT / "outputs/phase1/splits/identity_groups.csv"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if audit["original_partition_sha256"] != sha256_file(identities_path) or audit["excited_state_targets_read"]:
        raise ValueError("Invalid geometry-only audit provenance")
    identities = pd.read_csv(identities_path).set_index("id", verify_integrity=True)
    excluded = excluded_test_ids(audit["cross_partition_components"])
    for molecule_id in excluded:
        group = identities.loc[molecule_id, "identity_group"]
        if not set(identities.index[identities.identity_group == group]).issubset(excluded):
            raise ValueError("An original identity group would be partially excluded")
    original_test = sorted(identities.index[identities.partition == "test"])
    if not set(excluded).issubset(original_test):
        raise ValueError("Non-test exclusion")
    record = {
        "status": "frozen", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Common eligible test cohort for new Referee 1 revision comparisons; NOT authorization to predict or inspect test targets",
        "audit_file": str(args.audit.relative_to(C.REPO_ROOT)) if args.audit.is_absolute() else str(args.audit),
        "audit_sha256": sha256_file(args.audit), "original_partition_sha256": sha256_file(identities_path),
        "training_and_validation_ids_changed": False, "test_targets_read": False, "test_predictions_used": False,
        "original_test_count": len(original_test), "excluded_test_ids": excluded,
        "eligible_test_ids": [m for m in original_test if m not in excluded],
        "eligible_test_count": len(original_test) - len(excluded),
        "cross_partition_components": audit["cross_partition_components"],
        "rule": "Combine original identity groups and every verified DFT/xTB/CSD geometry link transitively. Exclude all test members of a component containing a training or validation member. Preserve development IDs; refuse training-validation collisions.",
        "rationale": "Removing a training counterpart from fine-tuning cannot undo its exposure during original pretraining. Excluding the linked test component handles scratch and pretrained models consistently, without using targets or errors.",
        "reporting": "Keep the originally published 7425-complex results intact and label the revised cohort explicitly. Use the same eligible cohort for paired comparisons; report geometry-availability subsets separately. This is a post-review evaluation, not a new confirmatory test.",
        "limits": "This audit detects overlaps under predefined geometry criteria; it does not prove absence of all chemical-identity errors or ligand analogues. Coordinate collapse does not establish identical electronic-state character."
    }
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({key: record[key] for key in ("status", "original_test_count", "excluded_test_ids", "eligible_test_count")}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
