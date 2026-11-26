import ast
import json

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

from revision.structural_features import (
    FeatureUnavailable, NBO_KEYS, atomic_constants, coordinating_fragments,
    geometry_features, ligand_count_fingerprint, metal_nbo_features, property_matrix,
    rac_features, rac_primitives, supplied_molecule, whole_count_fingerprint,
)
from tmqmg_es import config as C
from revision.audit_structural_features import check_blocks


@pytest.fixture
def constants():
    protocol = json.loads((C.REPO_ROOT / "revision/protocol_structural_features.json").read_text())
    return atomic_constants(C.REPO_ROOT / "revision/third_party/molSimplify", protocol)


def test_rac_primitives_match_pinned_molsimplify_for_graph_shapes(constants):
    source = C.REPO_ROOT / "revision/third_party/molSimplify/molSimplify/Informatics/autocorrelation.py"
    tree = ast.parse(source.read_text())
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in ("autocorrelation", "deltametric")]
    assert len(definitions) == 2
    namespace = {"np": np}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(source), "exec"), namespace)

    class GraphAdapter:
        def __init__(self, adjacency):
            self.adjacency = adjacency
            self.natoms = len(adjacency)

        def getBondedAtomsSmart(self, index, oct=False):
            return np.flatnonzero(self.adjacency[index])

    for edges in ([(0, 1), (1, 2), (2, 3)], [(0, 1), (1, 2), (2, 0)], [], [(0, 1), (0, 2), (0, 3)]):
        adjacency = np.zeros((5, 5), bool)
        for a, b in edges:
            adjacency[a, b] = adjacency[b, a] = True
        props = np.array([[26, 1.8], [7, 3.0], [6, 2.5], [1, 2.2], [8, 3.4]])
        prod, diff = rac_primitives(adjacency, props)
        for origin in range(5):
            for column in range(2):
                np.testing.assert_allclose(prod[origin, column], namespace["autocorrelation"](GraphAdapter(adjacency), props[:, column], origin, 3, oct=False), atol=1e-12)
                np.testing.assert_allclose(diff[origin, column], namespace["deltametric"](GraphAdapter(adjacency), props[:, column], origin, 3, oct=False), atol=1e-12)


def test_rac_has_104_columns_and_is_atom_permutation_invariant(constants):
    z = np.array([26, 7, 6, 7, 1, 1])
    adjacency = np.zeros((6, 6), bool)
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (1, 4), (3, 5)]:
        adjacency[a, b] = adjacency[b, a] = True
    result = rac_features(z, adjacency, 0, constants)
    order = np.array([4, 3, 2, 0, 5, 1])
    permuted = rac_features(z[order], adjacency[np.ix_(order, order)], 3, constants)
    assert len(result) == 104 and result.keys() == permuted.keys()
    np.testing.assert_allclose(list(result.values()), list(permuted.values()), atol=1e-12)
    assert result["rac_full_I_d0"] == 6
    assert result["rac_metal_I_d1"] == 2
    assert result["rac_diff_metal_Z_d1"] == 2 * (26 - 7)
    assert coordinating_fragments(adjacency, 0) == [([1, 2, 3, 4, 5], [0, 2])]


def test_geometry_features_rigid_motion_and_permutation_invariant():
    z = np.array([26, 7, 7, 7, 7, 7, 7])
    pos = np.array([[0, 0, 0], [2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [0, 0, 2], [0, 0, -2]], float)
    result = geometry_features(z, pos, 2)
    q, _ = np.linalg.qr(np.random.default_rng(21).normal(size=(3, 3)))
    order = np.array([5, 3, 0, 2, 6, 4, 1])
    moved = geometry_features(z[order], (pos @ q + [10, 20, -5])[order], 2)
    np.testing.assert_allclose(list(result.values()), list(moved.values()), atol=1e-12, rtol=1e-12)
    assert result["geom_shell_count"] == 6
    assert result["geom_shell_Z7"] == 6
    assert result["geom_shell_angle_bin6"] == pytest.approx(12 / 15)
    assert result["geom_shell_angle_bin11"] == pytest.approx(3 / 15)


def test_smiles_failures_are_explicit_not_repaired():
    with pytest.raises(FeatureUnavailable, match="missing_smiles"):
        supplied_molecule(None, [26], 0)
    with pytest.raises(FeatureUnavailable, match="parse_failed"):
        supplied_molecule("C(Fe", [26], 0)
    with pytest.raises(FeatureUnavailable, match="charge_mismatch"):
        supplied_molecule("[Fe+2]", [26], 0)
    with pytest.raises(FeatureUnavailable, match="composition_mismatch"):
        supplied_molecule("[Fe]", [26, 1], 0)


def test_fingerprints_preserve_multiplicity_and_permutation():
    smiles = "N->[Fe+2]<-N"
    mol = Chem.MolFromSmiles(smiles)
    expected_z = [a.GetAtomicNum() for a in Chem.AddHs(mol).GetAtoms()]
    mol, explicit, z, adjacency, metal = supplied_molecule(smiles, expected_z, 2)
    ligand = ligand_count_fingerprint(explicit, adjacency, metal)
    whole = whole_count_fingerprint(mol)
    order = list(range(len(z)))[::-1]
    perm = Chem.RenumberAtoms(explicit, order)
    new_adj = Chem.GetAdjacencyMatrix(perm).astype(bool)
    moved = ligand_count_fingerprint(perm, new_adj, order.index(metal))
    assert ligand == moved
    assert sum(ligand.values()) > 0 and sum(whole.values()) > 0
    assert all(value % 2 == 0 for value in ligand.values())
    assert np.array_equal(adjacency, adjacency.T)


def test_nbo_requires_actual_attributes_and_does_not_read_target_values():
    attributes = "\n".join(f"{key} 0.25" for key in NBO_KEYS)
    text = f'graph [ meta_data [ id "TEST" ] feature_charge 0 target_excited_energy 999 node [ id 0 feature_atomic_number 26 {attributes} ] node [ id 1 feature_atomic_number 7 ] ]'
    values = metal_nbo_features(text, "TEST", np.array([26, 7]), 0)
    assert len(values) == 20 and set(values.values()) == {.25}
    assert not any("target" in key for key in values)
    with pytest.raises(FeatureUnavailable, match="missing_nbo_attribute"):
        metal_nbo_features(text.replace(f"{NBO_KEYS[0]} 0.25", ""), "TEST", np.array([26, 7]), 0)
    with pytest.raises(FeatureUnavailable, match="composition_mismatch"):
        metal_nbo_features(text, "TEST", np.array([26, 8]), 0)


def test_missing_feature_blocks_cannot_be_silently_zero_filled():
    frame = pd.DataFrame({"fp0": [1., np.nan], "fp1": [0., np.nan]}, index=["a", "b"])
    status = pd.DataFrame({"smiles_morgan_status": ["available", "unavailable"]}, index=frame.index)
    schema = {"smiles_morgan": ["fp0", "fp1"]}
    check_blocks(frame, status, schema)
    with pytest.raises(ValueError, match="kept as NaN"):
        check_blocks(frame.fillna(0), status, schema)
    with pytest.raises(ValueError, match="missing entries"):
        check_blocks(frame, status.assign(smiles_morgan_status="available"), schema)
