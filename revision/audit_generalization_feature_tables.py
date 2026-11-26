"""Check transferred descriptor tables without reading excited-state labels."""

import json
from pathlib import Path

import pandas as pd

from revision.audit_structural_features import check_blocks
from revision.descriptor_baselines import GROUND_SCALARS
from revision.generalization_descriptor_adapter_smoke import PLAN, PLAN_SHA
from revision.generalization_outer_descriptors import validate_features
from revision.richer_descriptors import assemble_features, availability
from tmqmg_es.provenance import object_sha256, sha256_file


def audit(root):
    root = Path(root)
    folder = root / "revision/data/generalization_outer_features"
    report = json.loads((folder / "preparation.json").read_text())
    protocol_path = root / "revision/protocol_outer_input_preparation.json"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if report["protocol_sha256"] != sha256_file(protocol_path) or sha256_file(root / PLAN) != PLAN_SHA:
        raise ValueError("Preparation/design identity changed")
    protocol = json.loads(protocol_path.read_text())
    for path, digest in {**protocol["input_sha256"], **report["files_sha256"]}.items():
        if sha256_file(root / path) != digest:
            raise ValueError("Transferred or inherited file changed: " + path)
    staging_path = root / "revision/data/generalization_evaluation_sources/staging.json"
    if sha256_file(staging_path) != report["staging_sha256"]:
        raise ValueError("Staging receipt mismatch")
    staging = json.loads(staging_path.read_text())
    plan = json.loads((root / PLAN).read_text())
    ids = sorted({i for c in plan["cohorts"].values() for i in c["ids"]}
                 | {i for names in staging["inner_prefix_ids"].values() for i in names})
    frame = pd.read_parquet(folder / "structural.parquet")
    statuses = pd.read_csv(folder / "preparation.csv", keep_default_na=False).set_index("id", verify_integrity=True)
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if frame.index.tolist() != ids or statuses.index.tolist() != ids or object_sha256(ids) != report["ids_sha256"]:
        raise ValueError("Combined row identity/order changed")
    old = pd.read_parquet(root / "revision/data/structural_features/features.parquet")
    reused = [i for i in ids if i in old.index]
    new = sorted(set(ids) - set(reused))
    if set(new) != set(plan["cohorts"]["eligible_original_test"]["ids"]) or len(new) != 7424:
        raise ValueError("Unexpected new descriptor rows")
    pd.testing.assert_frame_equal(frame.loc[reused], old.loc[reused], check_exact=True)
    check_blocks(frame, statuses, report["blocks"])
    columns = list(dict.fromkeys(["id", "charge", "smiles", "metal_center", "n_atoms", *GROUND_SCALARS]))
    parent = pd.read_csv(root / "revision/data/tmQMg_properties_and_targets.csv", usecols=columns).set_index("id", verify_integrity=True).loc[ids]
    rich = json.loads((root / "revision/protocol_richer_descriptors.json").read_text())
    checked = []
    for tier in rich["tiers"]:
        name = tier["name"]
        if name not in report["tiers"]:
            continue
        features = pd.read_parquet(folder / (name + ".parquet"))
        flags = pd.read_parquet(folder / (name + "_availability.parquet"))
        pd.testing.assert_frame_equal(features, assemble_features(frame, report["blocks"], parent, tier), check_exact=True)
        pd.testing.assert_frame_equal(flags, availability(statuses, parent, tier, report["blocks"]), check_exact=True)
        for cohort, spec in plan["cohorts"].items():
            part = pd.read_parquet(folder / cohort / (name + ".parquet"))
            mask = pd.read_parquet(folder / cohort / (name + "_availability.parquet"))
            validate_features(part, mask, spec["ids"], features.columns.tolist())
            pd.testing.assert_frame_equal(part, features.loc[spec["ids"]], check_exact=True)
            pd.testing.assert_frame_equal(mask, flags.loc[spec["ids"]], check_exact=True)
            checked.append(cohort + "/" + name)
    return dict(status="passed_table_integrity_and_assembly_audit", n_rows=len(ids), reused_rows=len(reused),
                new_rows=len(new), checked_cohort_tiers=checked, preparation_sha256=sha256_file(folder / "preparation.json"),
                outer_targets_read=False, raw_new_feature_replay_completed=False,
                limits="Checks hashes, reused values, block validity, tier assembly and cohort slices; native/local raw-feature replay still required.")


if __name__ == "__main__":
    from tmqmg_es import config as C
    result = audit(C.REPO_ROOT)
    out = C.REPO_ROOT / "revision/results/generalization_feature_table_audit.json"
    with out.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
