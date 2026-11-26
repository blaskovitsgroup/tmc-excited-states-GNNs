from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from revision.cif_geometries import matching_component, read_structure


def test_counterions_are_excluded_and_ambiguous_components_rejected():
    graph = nx.Graph()
    graph.add_node("M", z=26, pos=[0, 0, 0])
    graph.add_node("C", z=6, pos=[2, 0, 0])
    graph.add_node("H", z=1, pos=[3, 0, 0])
    graph.add_edge("M", "C")
    graph.add_edge("C", "H")
    graph.add_node("Cl", z=17, pos=[8, 0, 0])
    labels, z, _ = matching_component(graph, np.array([26, 6, 1]))
    assert set(labels) == {"M", "C", "H"}
    assert sorted(z) == [1, 6, 26]
    duplicate = nx.relabel_nodes(graph.subgraph(labels), {k: k + "2" for k in labels})
    with pytest.raises(ValueError, match="found 2"):
        matching_component(nx.compose(graph, duplicate), np.array([26, 6, 1]))


def test_cif_symmetry_is_not_silently_ignored(tmp_path):
    source = """data_DEMO
_cell_length_a 10
_cell_length_b 10
_cell_length_c 10
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_symmetry_equiv_pos_site_id
_symmetry_equiv_pos_as_xyz
1 x,y,z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Fe1 Fe 0 0 0
C1 C 0.2 0 0
loop_
_geom_bond_atom_site_label_1
_geom_bond_atom_site_label_2
_geom_bond_site_symmetry_1
_geom_bond_site_symmetry_2
Fe1 C1 1_555 1_555
"""
    path = tmp_path / "DEMO.cif"
    path.write_text(source)
    graph, _ = read_structure(path, "DEMO")
    assert graph.number_of_edges() == 1
    assert graph.nodes["C1"]["pos"] == [2, 0, 0]
    path.write_text(source.replace("Fe1 C1 1_555 1_555", "Fe1 C1 1_555 1_655"))
    with pytest.raises(ValueError, match="Nonidentity"):
        read_structure(path, "DEMO")
