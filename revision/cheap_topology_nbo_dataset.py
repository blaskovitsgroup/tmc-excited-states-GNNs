"""Matched-subset NBO dataset using existing audited source identities."""

import json

from revision.cheap_topology_nbo_adapter import nbo_data
from revision.cheap_topology_targets import attach_targets
from revision.predict_geometry import load_development
from tmqmg_es.provenance import sha256_file


def checked_sources(records, original_split, selected):
    expected = {i: p for p in ("train", "val") for i in original_split[p]}
    if len(expected) != sum(len(original_split[p]) for p in ("train", "val")):
        raise ValueError("Original development partitions overlap or duplicate IDs")
    sources = {}
    for row in records:
        molecule_id = row["id"]
        if molecule_id in sources or expected.get(molecule_id) != row["partition"]:
            raise ValueError("Source record identity/partition mismatch")
        digest = row["gml_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid source digest")
        sources[molecule_id] = row
    if set(sources) != set(expected):
        raise ValueError("Source inventory does not cover original development IDs")
    for part in ("train", "val"):
        if len(selected[part]) != len(set(selected[part])):
            raise ValueError("Duplicate selected ID")
        if any(expected.get(i) != part for i in selected[part]):
            raise ValueError("Selected ID crosses original partition")
    return sources


def build_nbo_datasets(root, graph_dir, *, smoke_per_partition=None):
    protocol_path = root / "revision/protocol_cheap_topology_design.json"
    protocol = json.loads(protocol_path.read_text())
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
    audit_path = root / "revision/results/architecture_cache_audit/baseline.json"
    audit = json.loads(audit_path.read_text())
    if (audit["status"] != "passed" or audit["smoke"] or audit["test_data_used"]
            or not audit["independent_networkx_replay"]
            or audit["protocol_sha256"] != sha256_file(root / "revision/protocol_architecture.json")):
        raise ValueError("Original baseline source audit not valid")
    source_path = audit_path.with_suffix(".sources.json")
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(source_path) != audit["source_records_sha256"]:
        raise ValueError("Source records changed")
    table, original = load_development(root)
    selected = protocol["partition_ids"]
    sources = checked_sources(json.loads(source_path.read_text()), original, selected)
    datasets = {}
    for part in ("train", "val"):
        ids = selected[part] if smoke_per_partition is None else selected[part][:int(smoke_per_partition)]
        graphs = []
        for molecule_id in ids:
            row = table.loc[molecule_id]
            graph = nbo_data(graph_dir / f"{molecule_id}.gml", molecule_id,
                             row["charge"], int(row["n_atoms"]),
                             sources[molecule_id]["gml_sha256"])
            graphs.append(attach_targets(graph, row))
        datasets[part] = graphs
    return datasets
