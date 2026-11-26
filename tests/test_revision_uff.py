import networkx as nx
import numpy as np
import pytest
from rdkit import Chem

from revision.uff_feasibility import mapped_molecule, check_parameters, serialize_molecule, deserialize_molecule
from revision.optimize_uff import optimize
from revision.resolve_uff import validate_cache_diagnostics


def methane_graph():
    graph = nx.Graph()
    graph.add_node("C", z=6, pos=[0., 0., 0.])
    for i, p in enumerate([[.63, .63, .63], [-.63, -.63, .63], [-.63, .63, -.63], [.63, -.63, -.63]]):
        graph.add_node(f"H{i}", z=1, pos=p)
        graph.add_edge("C", f"H{i}")
    return graph


def test_mapped_coordinates_and_parameters():
    mol = mapped_molecule("C", 0, methane_graph())
    assert mol.GetNumAtoms() == 5
    assert Chem.GetFormalCharge(mol) == 0
    assert np.isfinite(check_parameters(mol))
    assert sorted(map(tuple, mol.GetConformer().GetPositions())) == sorted(tuple(a["pos"]) for _, a in methane_graph().nodes(data=True))


def test_charge_and_topology_are_not_repaired():
    with pytest.raises(ValueError, match="charge mismatch"):
        mapped_molecule("C", 1, methane_graph())
    graph = methane_graph()
    graph.remove_edge("C", "H0")
    with pytest.raises(ValueError, match="connectivity mismatch"):
        mapped_molecule("C", 0, graph)


def test_missing_smiles_not_imputed():
    with pytest.raises(ValueError, match="SMILES unavailable"):
        mapped_molecule(float("nan"), 0, methane_graph())


def test_json_retains_coordinates_and_topology():
    mol = mapped_molecule("C", 0, methane_graph())
    mol.GetConformer().SetAtomPosition(0, (0.123456789123, 0., 0.))
    copy = deserialize_molecule(serialize_molecule(mol))
    assert Chem.MolToSmiles(copy) == Chem.MolToSmiles(mol)
    np.testing.assert_array_equal(copy.GetConformer().GetPositions(), mol.GetConformer().GetPositions())
    assert [a.GetHybridization() for a in copy.GetAtoms()] == [a.GetHybridization() for a in mol.GetAtoms()]
    assert np.isfinite(check_parameters(copy))


def test_optimization_is_finite_and_retains_molecule():
    mol = mapped_molecule("C", 0, methane_graph())
    before = Chem.MolToSmiles(mol)
    result = optimize(mol, {"vdw_threshold": 10., "ignore_interfragment_interactions": False,
                            "max_iterations": 1000, "force_tolerance": 1e-4, "energy_tolerance": 1e-6})
    assert result["status"] == "converged"
    assert result["energy_nonincreasing"]
    assert Chem.MolToSmiles(mol) == before


def test_cache_resolution_requires_reproduced_original_evidence():
    audit = {"rows": [{"id": "A", "energy_matches": False, "energy_recomputation_difference_kcal_mol": 1e-4}],
             "energy_comparison_tolerance": {"atol_kcal_mol": 1e-6}}
    row = {"id": "A", "return_code": 0, "coordinates_unchanged_by_cache_reset": True,
           "max_coordinate_difference_from_original_angstrom": 5e-11,
           "cached_minus_original_recorded_kcal_mol": 0., "initialized_minus_explicit_kcal_mol": 0.,
           "repeated_minus_explicit_kcal_mol": 0., "initialized_minus_cached_kcal_mol": 1e-4}
    validate_cache_diagnostics(audit, {"rows": [row]})
    with pytest.raises(ValueError, match="Missing"):
        validate_cache_diagnostics(audit, {"rows": []})
    for field, value in [("max_coordinate_difference_from_original_angstrom", .01),
                         ("initialized_minus_cached_kcal_mol", 0.),
                         ("initialized_minus_explicit_kcal_mol", float("nan"))]:
        with pytest.raises(ValueError):
            validate_cache_diagnostics(audit, {"rows": [{**row, field: value}]})
