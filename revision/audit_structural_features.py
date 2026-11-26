"""Check feature coverage/provenance and replay hash-selected development rows."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import rdBase

from revision.geometry_inputs import revision_output
from revision.prepare_structural_features import feature_schema, initialize, prepare_one
from revision.structural_features import atomic_constants, metal_nbo_features, property_matrix, rac_primitives, supplied_molecule
from tmqmg_es import config as C
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.provenance import object_sha256, sha256_file


def check_blocks(frame, status, schema):
    if list(frame) != [name for block in schema.values() for name in block] or not frame.index.equals(status.index):
        raise ValueError("Feature schema or status row order mismatch")
    if np.isinf(frame.to_numpy()).any():
        raise ValueError("Infinite feature")
    for block, names in schema.items():
        state = status[f"{block}_status"]
        if not state.isin(["available", "unavailable"]).all():
            raise ValueError("Unknown feature availability status")
        if not frame.loc[state == "unavailable", names].isna().all().all():
            raise ValueError("Unavailable feature block was not kept as NaN")
        if block != "geometry" and frame.loc[state == "available", names].isna().any().any():
            raise ValueError("Available feature block contains missing entries")


def reference_racs(vendor, z, adjacency, constants):
    source = vendor / "molSimplify/Informatics/autocorrelation.py"
    definitions = [node for node in ast.parse(source.read_text()).body
                   if isinstance(node, ast.FunctionDef) and node.name in ("autocorrelation", "deltametric")]
    if len(definitions) != 2:
        raise ValueError("Pinned RAC reference routines missing")
    functions = {"np": np}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), functions)

    class Adapter:
        natoms = len(z)

        def getBondedAtomsSmart(self, index, oct=False):
            return np.flatnonzero(adjacency[index])

    properties = property_matrix(z, adjacency, constants)
    prod, diff = rac_primitives(adjacency, properties)
    maximum = 0.
    for origin in range(len(z)):
        for prop in range(properties.shape[1]):
            for name, values in (("autocorrelation", prod), ("deltametric", diff)):
                reference = functions[name](Adapter(), properties[:, prop], origin, 3, oct=False)
                delta = np.max(np.abs(values[origin, prop] - reference))
                maximum = max(maximum, float(delta))
                # Compare the recomputed numbers with their reference values, allowing the stated
                # numerical tolerance.
                np.testing.assert_allclose(values[origin, prop], reference, atol=1e-9, rtol=1e-12)
    return maximum


def main(args):
    root = args.project_root.resolve()
    folder = revision_output(args.folder, root=root)
    out = revision_output(args.out, root=root)
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or out.exists():
        raise ValueError("Invalid audit root or existing output")
    summary = json.loads((folder / "summary.json").read_text())
    protocol_path = root / "revision/protocol_structural_features.json"
    if (summary["test_data_used"] or summary["excited_state_targets_read"]
            or summary["scope"] != "training_validation_features_only"
            or summary["protocol_sha256"] != sha256_file(protocol_path)):
        raise ValueError("Feature scope/protocol mismatch")
    protocol = json.loads(protocol_path.read_text())
    vendor = root / "revision/third_party/molSimplify"
    constants = atomic_constants(vendor, protocol)
    for filename, field in (("features.parquet", "features_sha256"), ("preparation.csv", "preparation_sha256")):
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(folder / filename) != summary[field]:
            raise ValueError("Prepared feature file changed")
    if summary["rdkit_version"] != rdBase.rdkitVersion and not args.allow_cross_runtime:
        raise ValueError("Replay must use feature-generation RDKit version")
    frame = pd.read_parquet(folder / "features.parquet")
    status = pd.read_csv(folder / "preparation.csv", keep_default_na=False).set_index("id", verify_integrity=True)
    schema = feature_schema(constants)
    check_blocks(frame, status, schema)
    if schema != summary["blocks"] or len(frame) != summary["n_rows"] or len(frame.columns) != summary["n_features"]:
        raise ValueError("Feature counts differ from report")
    split_path = root / "outputs/phase1/splits/development.json"
    fingerprint = json.loads((root / "outputs/phase1/data_fingerprint.json").read_text())
    if sha256_file(split_path) != fingerprint["development_split_sha256"]:
        raise ValueError("Development split changed")
    split = json.loads(split_path.read_text())
    n = summary["smoke_per_partition"]
    parts = {part: split[part][:n] if n else split[part] for part in ("train", "val")}
    if frame.index.tolist() != parts["train"] + parts["val"]:
        raise ValueError("Features omit, reorder or add development IDs")
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if summary["partition_ids_sha256"] != {part: object_sha256(ids) for part, ids in parts.items()}:
        raise ValueError("Prepared partition checksum differs")
    source = dict(summary["source_paths_private"])
    for name, override in (("parent", args.parent), ("dft", args.dft_dir), ("graphs", args.graphs)):
        if override is not None:
            source[name] = str(override)
    if sha256_file(source["parent"]) != summary["source_parent_sha256"]:
        raise ValueError("Ground-state source changed")
    parent = pd.read_csv(source["parent"], usecols=["id", "smiles", "charge", "n_atoms", "metal_center"]).set_index("id", verify_integrity=True)
    initialize(source["dft"], source["graphs"], constants, schema)
    chosen = [i for ids in parts.values() for i in sorted(ids, key=lambda name: hashlib.sha256(name.encode()).hexdigest())[:128]]
    rows = []
    for molecule_id in chosen:
        record = (molecule_id, float(parent.loc[molecule_id, "charge"]), parent.loc[molecule_id, "smiles"],
                  parent.loc[molecule_id, "metal_center"], int(parent.loc[molecule_id, "n_atoms"]), status.loc[molecule_id, "xyz_sha256"])
        values, observed = prepare_one(record)
        np.testing.assert_array_equal(values, frame.loc[molecule_id].to_numpy())
        for block in schema:
            for suffix in ("status", "reason"):
                name = f"{block}_{suffix}"
                if observed[name] != status.loc[molecule_id, name]:
                    raise ValueError("Replayed availability differs")
        row = {"id": molecule_id, "exact_feature_replay": True}
        z, _ = parse_xyz(Path(source["dft"]) / f"{molecule_id}.xyz")
        if len(rows) < 16 and observed["rac_status"] == "available":
            _, _, sz, adj, _ = supplied_molecule(record[2], z, record[1])
            row["pinned_reference_rac_max_difference"] = reference_racs(vendor, sz, adj, constants)
        if args.directed_graphs and observed["metal_nbo_status"] == "available":
            path = args.directed_graphs / f"{molecule_id}.gml"
            values = metal_nbo_features(path.read_text(), molecule_id, z, record[1])
            np.testing.assert_array_equal(np.asarray(list(values.values()), np.float32), frame.loc[molecule_id, list(values)].to_numpy())
            row["u_and_d_natq_metal_attributes_equal"] = True
            row["directed_source_sha256"] = sha256_file(path)
        rows.append(row)
    report = {"status": "passed", "scope": "development_features_only", "test_data_used": False,
              "n_rows_checked": len(frame), "n_exact_feature_replays": len(rows), "rdkit_version": rdBase.rdkitVersion,
              "feature_generation_rdkit_version": summary["rdkit_version"],
              "cross_runtime_replay": summary["rdkit_version"] != rdBase.rdkitVersion,
              "selection": "Up to 128 IDs per development partition by ascending SHA256 of ID, independent of labels/results",
              "summary_sha256": sha256_file(folder / "summary.json"), "features_sha256": summary["features_sha256"],
              "protocol_sha256": sha256_file(protocol_path), "script_sha256": sha256_file(Path(__file__)), "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Audited {len(frame)} rows; {len(rows)} exact replays", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, default=C.REPO_ROOT)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--directed-graphs", type=Path)
    p.add_argument("--parent", type=Path)
    p.add_argument("--dft-dir", type=Path)
    p.add_argument("--graphs", type=Path)
    p.add_argument("--allow-cross-runtime", action="store_true", help="Still require exact feature equality; record both RDKit versions")
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
