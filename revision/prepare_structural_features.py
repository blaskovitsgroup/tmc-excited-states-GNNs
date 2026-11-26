"""Prepare ground-state-only feature blocks; keep failed blocks and all IDs."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from rdkit import rdBase

from revision.geometry_inputs import revision_output
from revision.structural_features import (
    FeatureUnavailable, NBO_KEYS, atomic_constants, geometry_features, ligand_count_fingerprint,
    metal_nbo_features, rac_features, supplied_molecule, whole_count_fingerprint,
)
from tmqmg_es import config as C
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.provenance import object_sha256, sha256_file

_STATE = {}


def feature_schema(constants):
    return {
        "geometry": list(geometry_features(np.array([26, 7]), np.array([[0., 0., 0.], [2., 0., 0.]]), 0)),
        "smiles_morgan": [f"smiles_morgan_{i}" for i in range(1024)],
        "ligand_morgan": [f"ligand_morgan_{i}" for i in range(1024)],
        "rac": list(rac_features(np.array([26, 7]), np.array([[False, True], [True, False]]), 0, constants)),
        "metal_nbo": ["metal_nbo_" + name.removeprefix("feature_") for name in NBO_KEYS],
    }


def initialize(dft, graphs, constants, schema):
    _STATE.update(dft=Path(dft), graphs=Path(graphs), constants=constants, schema=schema)
    if Path(graphs).is_file():
        _STATE["zip"] = zipfile.ZipFile(graphs)


def prepare_one(record):
    molecule_id, charge, smiles, metal_symbol, expected_n_atoms, expected_xyz_sha = record
    started = time.monotonic()
    schema = _STATE["schema"]
    values = {name: np.nan for block in schema.values() for name in block}
    statuses = {"id": molecule_id}
    path = _STATE["dft"] / f"{molecule_id}.xyz"
    digest = sha256_file(path)
    if digest != expected_xyz_sha:
        raise ValueError(f"Changed source XYZ: {molecule_id}")
    z, pos = parse_xyz(path)
    if len(z) != expected_n_atoms or np.sum(z == C.SYMBOL_TO_Z[metal_symbol]) != 1:
        raise ValueError(f"Parent/XYZ metadata mismatch: {molecule_id}")
    statuses["xyz_sha256"] = digest
    statuses["smiles_sha256"] = hashlib.sha256((smiles if isinstance(smiles, str) else "").encode()).hexdigest()

    def block(name, compute):
        try:
            result = compute()
        except (FeatureUnavailable, RuntimeError, ValueError, nx.NetworkXError) as exc:
            statuses[f"{name}_status"] = "unavailable"
            statuses[f"{name}_reason"] = f"{type(exc).__name__}:{exc}"
            return
        if list(result) != schema[name] or np.isinf(list(result.values())).any():
            raise ValueError(f"Unexpected feature schema/values: {molecule_id}/{name}")
        if name != "geometry" and not np.isfinite(list(result.values())).all():
            raise ValueError(f"Nonfinite supposedly available feature block: {molecule_id}/{name}")
        values.update(result)
        statuses[f"{name}_status"] = "available"
        statuses[f"{name}_reason"] = ""

    block("geometry", lambda: geometry_features(z, pos, charge))
    try:
        mol, explicit, graph_z, adjacency, metal = supplied_molecule(smiles, z, charge)
    except (FeatureUnavailable, RuntimeError, ValueError) as exc:
        for name in ("smiles_morgan", "ligand_morgan", "rac"):
            statuses[f"{name}_status"] = "unavailable"
            statuses[f"{name}_reason"] = f"{type(exc).__name__}:{exc}"
    else:
        statuses["smiles_connected_components"] = nx.number_connected_components(nx.from_numpy_array(adjacency))
        block("smiles_morgan", lambda: whole_count_fingerprint(mol))
        block("ligand_morgan", lambda: ligand_count_fingerprint(explicit, adjacency, metal))
        block("rac", lambda: rac_features(graph_z, adjacency, metal, _STATE["constants"]))
    try:
        if "zip" in _STATE:
            payload = _STATE["zip"].read(f"u-NatQ_graphs/{molecule_id}.gml")
        else:
            payload = (_STATE["graphs"] / f"{molecule_id}.gml").read_bytes()
    except (FileNotFoundError, KeyError):
        statuses.update(metal_nbo_status="unavailable", metal_nbo_reason="missing_source_graph", nbo_gml_sha256="")
    else:
        statuses["nbo_gml_sha256"] = hashlib.sha256(payload).hexdigest()
        block("metal_nbo", lambda: metal_nbo_features(payload.decode("utf-8"), molecule_id, z, charge))
    statuses["elapsed_seconds"] = time.monotonic() - started
    return np.array(list(values.values()), np.float32), statuses


def main(args):
    root = args.project_root.resolve()
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev":
        raise ValueError("Project root must be V3_After_Rev")
    out = revision_output(args.out, root=root)
    if out.exists():
        raise RuntimeError("Feature preparation output already exists")
    protocol_path = root / "revision/protocol_structural_features.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["test_data_used"] or protocol["status"] != "specified_before_feature_preparation":
        raise ValueError("Invalid feature-preparation protocol")
    execution_manifest = C.REPO_ROOT / "source_manifest.json"
    if execution_manifest.exists():
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(protocol_path) != sha256_file(C.REPO_ROOT / "revision/protocol_structural_features.json"):
            raise ValueError("Feature protocol differs from execution snapshot")
        for item in json.loads(execution_manifest.read_text())["files"]:
            if sha256_file(C.REPO_ROOT / item["path"]) != item["sha256"]:
                raise ValueError("Feature execution source changed")
    split_path = root / "outputs/phase1/splits/development.json"
    inherited = json.loads((root / "outputs/phase1/data_fingerprint.json").read_text())
    if sha256_file(split_path) != inherited["development_split_sha256"]:
        raise ValueError("Development IDs changed")
    split = json.loads(split_path.read_text())
    if "test" in split or set(split["train"]) & set(split["val"]):
        raise ValueError("Invalid development split")
    constants = atomic_constants(root / "revision/third_party/molSimplify", protocol)
    schema = feature_schema(constants)
    if list(schema) != protocol["blocks"]:
        raise ValueError("Feature block map mismatch")
    if args.smoke_per_partition is not None and args.smoke_per_partition < 1:
        raise ValueError("Invalid smoke size")
    parts = {name: split[name][:args.smoke_per_partition] if args.smoke_per_partition else split[name]
             for name in ("train", "val")}
    ids = parts["train"] + parts["val"]
    # This CSV has ground-state scalars/SMILES only. Do not open the excited-state table.
    parent = pd.read_csv(args.parent, usecols=["id", "charge", "smiles", "metal_center", "n_atoms"]).set_index("id", verify_integrity=True).loc[ids]
    match_path = root / "revision/data/tmQM_2024/matched_geometries.csv"
    matching_manifest = json.loads((match_path.parent / "matching.json").read_text())
    if sha256_file(match_path) != matching_manifest["matched_table_sha256"]:
        raise ValueError("Geometry source match table changed")
    matching = pd.read_csv(match_path).set_index("id", verify_integrity=True).loc[ids]
    records = [(i, float(parent.loc[i, "charge"]), parent.loc[i, "smiles"], parent.loc[i, "metal_center"],
                int(parent.loc[i, "n_atoms"]), matching.loc[i, "dft_sha256"]) for i in ids]
    out.mkdir(parents=True)
    started = time.monotonic()
    all_values, rows = [], []
    with mp.get_context("spawn").Pool(args.workers, initializer=initialize,
                                      initargs=(args.dft_dir, args.graphs, constants, schema)) as pool:
        for index, (values, status) in enumerate(pool.imap(prepare_one, records, chunksize=32), 1):
            all_values.append(values)
            rows.append(status)
            if index % 1000 == 0:
                print(f"Prepared {index}/{len(ids)} development complexes", flush=True)
    names = [name for block in schema.values() for name in block]
    features = pd.DataFrame(np.stack(all_values), index=pd.Index(ids, name="id"), columns=names)
    statuses = pd.DataFrame(rows).set_index("id")
    features.to_parquet(out / "features.parquet")
    statuses.to_csv(out / "preparation.csv")
    summary = {"status": "prepared_pending_independent_audit", "scope": "training_validation_features_only",
               "test_data_used": False, "excited_state_targets_read": False,
               "smoke_per_partition": args.smoke_per_partition, "n_rows": len(ids), "n_features": len(names),
               "blocks": schema, "partition_counts": {k: len(v) for k, v in parts.items()},
               "partition_ids_sha256": {k: object_sha256(v) for k, v in parts.items()},
               "protocol_sha256": sha256_file(protocol_path), "source_parent_sha256": sha256_file(args.parent),
               "matching_sha256": sha256_file(match_path), "rdkit_version": rdBase.rdkitVersion,
               "source_geometry": "original_DFT", "nbo_source": "original_u-NatQ",
               "source_paths_private": {"parent": str(args.parent), "dft": str(args.dft_dir), "graphs": str(args.graphs)},
               "availability": {block: statuses[f"{block}_status"].value_counts().to_dict() for block in schema},
               "failure_reasons": {block: statuses.loc[statuses[f"{block}_status"] != "available", f"{block}_reason"].value_counts().to_dict() for block in schema},
               "nan_counts": {name: int(value) for name, value in features.isna().sum().items() if value},
               "features_sha256": sha256_file(out / "features.parquet"), "preparation_sha256": sha256_file(out / "preparation.csv"),
               "source_sha256": {name: sha256_file(Path(__file__).parent / name) for name in ("prepare_structural_features.py", "structural_features.py")},
               "execution_source_manifest_sha256": sha256_file(execution_manifest) if execution_manifest.exists() else None,
               "elapsed_seconds": time.monotonic() - started, "workers": args.workers,
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
               "note": "No feature block repair, imputation, scaling, selection, model fitting or test inference has been performed."}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("n_rows", "n_features", "availability", "failure_reasons", "elapsed_seconds")}, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, default=C.REPO_ROOT)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--dft-dir", type=Path, required=True)
    p.add_argument("--graphs", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--smoke-per-partition", type=int)
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
