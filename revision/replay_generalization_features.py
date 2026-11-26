"""Deterministic raw-feature replay without excited-state target access."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import rdBase

from revision.audit_generalization_feature_tables import audit
from revision.audit_structural_features import reference_racs
from revision.prepare_structural_features import feature_schema, initialize, prepare_one
from revision.structural_features import atomic_constants, supplied_molecule
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.provenance import sha256_file


def chosen_ids(root):
    plan = json.loads((root / "revision/protocol_generalization_evaluation.json").read_text())
    new = set(plan["cohorts"]["eligible_original_test"]["ids"])
    staging = json.loads((root / "revision/data/generalization_evaluation_sources/staging.json").read_text())
    all_ids = {p.split("/")[-1][:-4] for p in staging["source_files_sha256"] if p.startswith("xyz/")}
    key = lambda name: hashlib.sha256(name.encode()).hexdigest()
    return sorted(new, key=key)[:128] + sorted(all_ids - new, key=key)[:128]


def replay(root):
    integrity = audit(root)
    base = root / "revision/data/generalization_outer_features"
    staged = root / "revision/data/generalization_evaluation_sources"
    staging = json.loads((staged / "staging.json").read_text())
    report = json.loads((base / "preparation.json").read_text())
    frame = pd.read_parquet(base / "structural.parquet")
    status = pd.read_csv(base / "preparation.csv", keep_default_na=False).set_index("id", verify_integrity=True)
    parent = pd.read_csv(root / "revision/data/tmQMg_properties_and_targets.csv",
                         usecols=["id", "smiles", "charge", "n_atoms", "metal_center"]).set_index("id", verify_integrity=True)
    vendor = root / "revision/third_party/molSimplify"
    protocol = json.loads((root / "revision/protocol_structural_features.json").read_text())
    constants = atomic_constants(vendor, protocol)
    schema = feature_schema(constants)
    if schema != report["blocks"]:
        raise ValueError("Schema changed")
    initialize(staged / "xyz", staged / "u-NatQ_graphs", constants, schema)
    rows = []
    for name in chosen_ids(root):
        files = [f"xyz/{name}.xyz", f"u-NatQ_graphs/{name}.gml"]
        for path in files:
            # Compare the file contents with the recorded fingerprint before relying on this input.
            if sha256_file(staged / path) != staging["source_files_sha256"][path]:
                raise ValueError("Changed replay source")
        record = (name, float(parent.loc[name, "charge"]), parent.loc[name, "smiles"],
                  parent.loc[name, "metal_center"], int(parent.loc[name, "n_atoms"]),
                  staging["source_files_sha256"][files[0]])
        values, observed = prepare_one(record)
        np.testing.assert_array_equal(values, frame.loc[name].to_numpy())
        for block in schema:
            for suffix in ("status", "reason"):
                column = block + "_" + suffix
                if observed[column] != status.loc[name, column]:
                    raise ValueError("Changed feature availability or reason")
        row = dict(id=name, exact_replay=True)
        if len(rows) < 16 and observed["rac_status"] == "available":
            z, _ = parse_xyz(staged / files[0])
            _, _, sz, adj, _ = supplied_molecule(record[2], z, record[1])
            row["reference_rac_max_difference"] = reference_racs(vendor, sz, adj, constants)
        for path in files:
            if sha256_file(staged / path) != staging["source_files_sha256"][path]:
                raise ValueError("Replay source changed during parsing")
        rows.append(row)
    return dict(status="passed_raw_feature_replay", rows=rows, table_audit=integrity,
                selection="First128 each new/reused IDs by ascending SHA256; no label/result selection",
                rdkit_version=rdBase.rdkitVersion, preparation_rdkit_version=report["rdkit_version"],
                outer_targets_read=False, model_inference_performed=False,
                script_sha256=sha256_file(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if str(args.root) == "/scratch/ismael/V3_After_Rev":
        from tmqmg_es import config as C
        from tmqmg_es.provenance import git_is_dirty
        from revision.freeze_descriptor_ensembles import verify_snapshot
        if git_is_dirty(C.REPO_ROOT):
            raise ValueError("Dirty native execution")
        verify_snapshot(args.root, C.REPO_ROOT.name, sha256_file(C.REPO_ROOT / "source_manifest.json"))
    # Check where the resolved path points before using it. A relative path can still lead outside
    # the expected directory.
    if args.out.exists() or not args.out.resolve().is_relative_to((args.root / "revision").resolve()):
        raise ValueError("Invalid or existing audit output")
    result = replay(args.root)
    with args.out.open("x") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
