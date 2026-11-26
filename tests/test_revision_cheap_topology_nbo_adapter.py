import networkx as nx
import pytest

from revision.cheap_topology_nbo_adapter import nbo_data
from tmqmg_es.data.natqg import SCHEMAS
from tmqmg_es.provenance import sha256_file


def fixture_graph(tmp_path):
    graph = nx.Graph()
    graph.graph.update(meta_data={"id": "synthetic"}, feature_charge=2)
    for i, z in enumerate((29, 7)):
        graph.add_node(i, **dict(zip(SCHEMAS["baseline"]["node"], (z, 1.2, 2.0, 1))))
    graph.add_edge(0, 1, feature_wiberg_bond_order_int=1)
    path = tmp_path / "synthetic.gml"
    nx.write_gml(graph, path)
    return path


def test_independent_parser_agreement(tmp_path):
    path = fixture_graph(tmp_path)
    data = nbo_data(path, "synthetic", 2, 2, sha256_file(path))
    assert data.nq_edge_index.tolist() == [[0, 1], [1, 0]]
    assert data.nq_x.shape == (2, 4)
    assert "pos" not in data and "z" not in data


def test_hash_and_identity_fail_closed(tmp_path):
    path = fixture_graph(tmp_path)
    with pytest.raises(ValueError, match="hash"):
        nbo_data(path, "synthetic", 2, 2, "0" * 64)
    with pytest.raises(ValueError, match="identity"):
        nbo_data(path, "wrong", 2, 2, sha256_file(path))


def test_missing_feature_not_silently_zero_padded(tmp_path):
    path = fixture_graph(tmp_path)
    graph = nx.read_gml(path, label=None)
    del graph.nodes[0]["feature_electronegativity"]
    nx.write_gml(graph, path)
    with pytest.raises(KeyError):
        nbo_data(path, "synthetic", 2, 2, sha256_file(path))


def test_multigraph_preserves_parallel_edge_multiplicity(tmp_path):
    path = fixture_graph(tmp_path)
    graph = nx.MultiGraph(nx.read_gml(path, label=None))
    graph.add_edge(0, 1, feature_wiberg_bond_order_int=2)
    nx.write_gml(graph, path)
    data = nbo_data(path, "synthetic", 2, 2, sha256_file(path))
    assert data.nq_edge_index.shape == (2, 4)
    assert sorted(data.nq_edge_attr.flatten().tolist()) == [1, 1, 2, 2]
