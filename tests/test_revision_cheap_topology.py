import numpy as np
import pytest

from revision.cheap_topology import smiles_graph
from revision.structural_features import FeatureUnavailable


def test_connected_graph_explicit_h_and_bidirectional_edges():
    graph = smiles_graph("N->[Cu+2]<-N", 2)
    assert graph["n_nodes"] == 9
    assert graph["node_feat"][graph["metal_index"], 0] == 29
    pairs = set(map(tuple, graph["edge_index"].T))
    assert all((b, a) in pairs for a, b in pairs)
    assert len(pairs) == 16
    assert np.all(graph["edge_feat"] == 1)
    assert np.isfinite(graph["node_feat"]).all()
    assert graph["node_feat"][:, 1].sum() == 2


def test_repeatable_without_coordinate_or_nbo_inputs():
    first = smiles_graph("N->[Cu+2]<-N", 2)
    second = smiles_graph("N->[Cu+2]<-N", 2)
    for key in ("node_feat", "edge_index", "edge_feat"):
        np.testing.assert_array_equal(first[key], second[key])


@pytest.mark.parametrize("smiles,charge,reason", [
    ("", 0, "missing_smiles"),
    ("not a smiles", 0, "smiles_parse_failed"),
    ("N->[Cu+2]<-N", 1, "smiles_charge_mismatch"),
    ("[Cu+2].N", 2, "disconnected_supplied_topology"),
    ("[Cu+2]", 2, "uncoordinated_metal"),
    ("CC", 0, "not_exactly_one_study_metal"),
    ("[Cu][Cu]", 0, "not_exactly_one_study_metal"),
    ("*[Cu]", 0, "unspecified_atom"),
    ("N->[Cu+2]<-N", np.nan, "invalid_molecular_charge"),
])
def test_unavailable_is_explicit(smiles, charge, reason):
    with pytest.raises(FeatureUnavailable, match=reason):
        smiles_graph(smiles, charge)
