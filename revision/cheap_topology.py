"""Target-free SMILES topology preparation; not a trained benchmark condition."""

import numpy as np
from rdkit import Chem

from revision.structural_features import FeatureUnavailable, unique_metal

NODE_FEATURES = ("atomic_number", "formal_charge", "degree", "covalent_radius")
EDGE_FEATURES = ("connected",)


# Check the molecular string and its charge, then let RDKit parse the bonds and add explicit
# hydrogens.
def smiles_graph(smiles, charge):
    """Keep supplied connectivity; never infer missing metal-ligand bonds.

    Atom order is RDKit's explicit-H SMILES order, not XYZ order. Binary edges
    deliberately discard bond orders, including dative direction.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise FeatureUnavailable("missing_smiles")
    if not np.isfinite(charge) or float(charge) != int(charge):
        raise FeatureUnavailable("invalid_molecular_charge")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise FeatureUnavailable("smiles_parse_failed")
    if Chem.GetFormalCharge(mol) != int(charge):
        raise FeatureUnavailable("smiles_charge_mismatch")
    mol = Chem.AddHs(mol)
    # Find the metal and build an adjacency matrix that records whether atom pairs are connected.
    z = np.array([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=np.int64)
    if np.any(z == 0):
        raise FeatureUnavailable("unspecified_atom")
    metal = unique_metal(z)
    if len(Chem.GetMolFrags(mol)) != 1:
        raise FeatureUnavailable("disconnected_supplied_topology")
    if mol.GetAtomWithIdx(metal).GetDegree() == 0:
        raise FeatureUnavailable("uncoordinated_metal")
    adjacency = Chem.GetAdjacencyMatrix(mol, useBO=False).astype(bool)
    np.fill_diagonal(adjacency, False)
    # Treat connectivity as undirected even when SMILES uses dative bonds.
    adjacency |= adjacency.T
    # Assemble the node attributes and directed edges. Every present bond receives the same
    # connectivity feature, keeping this control limited to the supplied topology.
    pt = Chem.GetPeriodicTable()
    features = np.column_stack([
        z,
        [atom.GetFormalCharge() for atom in mol.GetAtoms()],
        adjacency.sum(axis=1),
        [pt.GetRcovalent(int(number)) for number in z],
    ]).astype(np.float32)
    edges = np.stack(np.nonzero(adjacency)).astype(np.int64)
    return {
        "node_feat": features,
        "edge_index": edges,
        "edge_feat": np.ones((edges.shape[1], 1), dtype=np.float32),
        "n_nodes": len(z),
        "metal_index": metal,
    }
