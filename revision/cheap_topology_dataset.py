"""Guarded development-only dataset construction for supplied SMILES."""

import json

import pandas as pd

from revision.cheap_topology_adapter import topology_data
from revision.cheap_topology_targets import attach_targets
from revision.predict_geometry import load_development
from tmqmg_es.provenance import sha256_file


def build_smiles_datasets(root, *, smoke_per_partition=None):
    protocol = json.loads((root / "revision/protocol_cheap_topology_design.json").read_text())
    if protocol["status"] != "design_frozen_before_training_implementation":
        raise ValueError("Unexpected topology design")
    # Verify that the inputs are the same files used to define this calculation.
    for relative, digest in protocol["input_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError(f"Changed topology design input: {relative}")
    if smoke_per_partition is not None and (
            isinstance(smoke_per_partition, bool) or smoke_per_partition < 1
            or int(smoke_per_partition) != smoke_per_partition):
        raise ValueError("Invalid smoke size")
    table, original_split = load_development(root)
    parent = pd.read_csv(root / "revision/data/tmQMg_properties_and_targets.csv",
                         usecols=["id", "smiles", "charge"]).set_index("id", verify_integrity=True)
    identity = json.loads((root / "revision/results/cheap_topology_identity.json").read_text())
    parent_rel = "revision/data/tmQMg_properties_and_targets.csv"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / parent_rel) != identity["input_sha256"][parent_rel]:
        raise ValueError("Parent input changed")
    datasets = {}
    for part in ("train", "val"):
        ids = protocol["partition_ids"][part]
        if not set(ids) <= set(original_split[part]):
            raise ValueError("Topology subset crosses original partition")
        chosen = ids if smoke_per_partition is None else ids[:int(smoke_per_partition)]
        records = []
        for molecule_id in chosen:
            row = table.loc[molecule_id]
            if row["charge"] != parent.loc[molecule_id, "charge"]:
                raise ValueError("Parent/development charge mismatch")
            graph = topology_data(molecule_id, parent.loc[molecule_id, "smiles"], row["charge"])
            records.append(attach_targets(graph, row))
        datasets[part] = records
    return datasets
