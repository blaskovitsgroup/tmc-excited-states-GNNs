"""Coordinate-free input adapter for the separate supplied-topology control."""

import torch
from torch_geometric.data import Data

from revision.cheap_topology import smiles_graph


def topology_data(molecule_id, smiles, charge):
    # Turn the charged SMILES into a molecular graph. This path can construct model inputs without XYZ coordinates.
    graph = smiles_graph(smiles, charge)
    return Data(
        num_nodes=graph["n_nodes"],
        nq_x=torch.from_numpy(graph["node_feat"].copy()),
        nq_edge_index=torch.from_numpy(graph["edge_index"].copy()),
        nq_edge_attr=torch.from_numpy(graph["edge_feat"].copy()),
        charge=torch.tensor([charge], dtype=torch.float32),
        mol_id=molecule_id,
    )
