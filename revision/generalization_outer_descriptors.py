"""Load approved cohort features without broadening development-only artifacts."""

import json

import numpy as np
import pandas as pd

from revision.generalization_evaluation_gate import scoped_file
from revision.generalization_outer_inputs import load_outer_table
from tmqmg_es.provenance import object_sha256, sha256_file


def validate_features(features, availability, ids, columns):
    if (not columns or len(set(columns)) != len(columns)
            or features.columns.tolist() != columns or not features.index.is_unique
            or not availability.index.is_unique or len(ids) != len(set(ids))
            or set(features.index) != set(ids) or set(availability.index) != set(ids)):
        raise ValueError("Descriptor schema or complete cohort differs")
    if availability.columns.tolist() != ["tier_available", "tier_unavailable", "common_complete"]:
        raise ValueError("Availability schema changed")
    if any(dtype != bool for dtype in availability.dtypes):
        raise ValueError("Availability masks must be boolean")
    features, availability = features.loc[ids].copy(), availability.loc[ids].copy()
    if not np.array_equal(availability.tier_unavailable, ~availability.tier_available):
        raise ValueError("Availability masks disagree")
    if (availability.common_complete & ~availability.tier_available).any():
        raise ValueError("Common-complete cohort includes unavailable tier")
    values = features.to_numpy(dtype=float)
    # Existing geometry summaries use NaN for empty shells/angle sets, even
    # when geometry preparation itself succeeded. Preserve that training schema.
    empty_summary = {f"{prefix}_{stat}" for prefix in
                     ("geom_metal_radial", "geom_shell_distance", "geom_shell_angle")
                     for stat in ("min", "mean", "std", "max")}
    required = [j for j, name in enumerate(columns) if name not in empty_summary]
    if np.isinf(values).any() or not np.isfinite(values[availability.tier_available][:, required]).all():
        raise ValueError("Invalid or falsely available descriptor values")
    # Native tree missing-value handling is retained; never impute or drop rows.
    return features, availability


def load_outer_descriptors(root, task_id, authorization_file, execution_source_sha256, manifest_file):
    table, task, cohort, receipt = load_outer_table(root, task_id, authorization_file, execution_source_sha256)
    if task["kind"] != "descriptor":
        raise ValueError("Not a selected descriptor task")
    auth = json.loads(scoped_file(root, authorization_file).read_text())
    ready = json.loads(scoped_file(root, auth["readiness_file"]).read_text())
    path = scoped_file(root, manifest_file)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if ready["evidence_sha256"].get(manifest_file) != sha256_file(path):
        raise ValueError("Feature manifest absent from approved readiness")
    manifest = json.loads(path.read_text())
    if (manifest["status"] != "audited_outer_descriptor_inputs"
            or manifest["cohort"] != task["cohort"] or manifest["condition"] != task["condition"]
            or manifest["ids_sha256"] != object_sha256(cohort["ids"])
            or manifest["new_fitting"] is not False or manifest["excited_state_targets_used"] is not False):
        raise ValueError("Wrong feature preparation scope")
    files = manifest["files_sha256"]
    for relative, digest in files.items():
        if sha256_file(scoped_file(root, relative)) != digest:
            raise ValueError("Changed outer feature evidence")
    for key in ("features", "availability", "native_audit", "local_audit"):
        if manifest[key] not in files:
            raise ValueError("Unbound required feature evidence")
    for key in ("native_audit", "local_audit"):
        audit = json.loads(scoped_file(root, manifest[key]).read_text())
        # Check the requested molecule IDs against the recorded IDs before using positions to match
        # the rows.
        if (audit["status"] != "passed" or audit["ids_sha256"] != manifest["ids_sha256"]
                or audit["features_sha256"] != files[manifest["features"]]
                or audit["availability_sha256"] != files[manifest["availability"]]):
            raise ValueError("Incomplete independent feature audit")
    features = pd.read_parquet(scoped_file(root, manifest["features"]))
    availability = pd.read_parquet(scoped_file(root, manifest["availability"]))
    features, availability = validate_features(features, availability, cohort["ids"], manifest["columns"])
    for relative, digest in files.items():
        if sha256_file(scoped_file(root, relative)) != digest:
            raise ValueError("Feature evidence changed during read")
    receipt.update(feature_manifest_sha256=sha256_file(path), feature_files_sha256=files,
                   missing_by_column=features.isna().sum().astype(int).to_dict(),
                   availability_counts=availability.sum().astype(int).to_dict(), new_fitting=False)
    return features, availability, table, task, cohort, receipt
