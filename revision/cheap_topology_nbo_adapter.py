"""Original baseline GML adapter with independent parser and identity checks."""

import networkx as nx
import numpy as np
import torch
from torch_geometric.data import Data

from revision.prepare_architecture import edge_records
from revision.structural_features import unique_metal
from tmqmg_es.data.natqg import SCHEMAS, parse_gml
from tmqmg_es.provenance import sha256_file


def nbo_data(path, molecule_id, charge, n_atoms, expected_sha256):
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(path) != expected_sha256:
        raise ValueError("Baseline source hash mismatch")
    source = nx.read_gml(path, label=None)
    if (source.is_directed()
            or list(source.nodes) != list(range(n_atoms))
            or source.graph["meta_data"]["id"] != molecule_id
            or source.graph["feature_charge"] != charge):
        raise ValueError("Baseline identity, node order or graph type mismatch")
    parsed = parse_gml(path, "baseline")
    schema = SCHEMAS["baseline"]
    nodes = np.asarray([[source.nodes[i][k] for k in schema["node"]]
                        for i in source.nodes], dtype=np.float32)
    if not np.isfinite(nodes).all() or not np.equal(nodes[:, 0], nodes[:, 0].round()).all():
        raise ValueError("Invalid baseline node attributes")
    unique_metal(nodes[:, 0])
    np.testing.assert_array_equal(parsed["node_feat"], nodes)
    edges, attributes = [], []
    for a, b, item in source.edges(data=True):
        values = [item[k] for k in schema["edge"]]
        if not np.isfinite(values).all():
            raise ValueError("Invalid baseline edge attributes")
        edges.append((a, b))
        attributes.append(values)
        if a != b:
            edges.append((b, a))
            attributes.append(values)
    expected_index = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
    if edge_records(expected_index, attributes) != edge_records(parsed["edge_index"], parsed["edge_feat"]):
        raise ValueError("Baseline edge parser mismatch")
    if sha256_file(path) != expected_sha256:
        raise ValueError("Baseline source changed during parsing")
    return Data(num_nodes=n_atoms, nq_x=torch.from_numpy(parsed["node_feat"]),
                nq_edge_index=torch.from_numpy(parsed["edge_index"]),
                nq_edge_attr=torch.from_numpy(parsed["edge_feat"]),
                charge=torch.tensor([charge], dtype=torch.float32), mol_id=molecule_id)
