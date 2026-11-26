from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from revision import generalization_outer_graphs as module
from tmqmg_es.provenance import object_sha256, sha256_file


def fixture(tmp_path, monkeypatch):
    root = tmp_path/"V3_After_Rev"; xyz = root/"revision/xyz"
    xyz.mkdir(parents=True)
    (xyz/"AAA.xyz").write_text("synthetic")
    graph = Data(z=torch.tensor([26, 1]), pos=torch.zeros((2, 3)),
                 edge_index=torch.tensor([[0, 1], [1, 0]]), metal_idx=torch.tensor([0]),
                 charge=torch.tensor([0.]), mol_id="AAA", E=torch.ones((1, 2, 30)), num_nodes=2)
    monkeypatch.setattr(module, "build_data", lambda *args: graph)
    cfg = SimpleNamespace(regime="A", cutoff=5., natqg_type=None)
    manifest = dict(ids_sha256=object_sha256(["AAA"]), cutoff=5., regime="A", natqg_type=None,
                    xyz_directory="revision/xyz", molecules={"AAA":{"xyz_sha256":sha256_file(xyz/"AAA.xyz")}})
    table = pd.DataFrame({"id":["AAA"]}).set_index("id", drop=False)
    return root, table, cfg, manifest, graph


def test_graph_hashes_and_target_free_copy(tmp_path, monkeypatch):
    root, table, cfg, manifest, original = fixture(tmp_path, monkeypatch)
    graphs, hashes = module.verified_graphs(root, table, ["AAA"], cfg, manifest)
    assert "E" not in graphs[0] and "E" in original
    assert list(hashes) == ["revision/xyz/AAA.xyz"]
    graphs[0].pos[0, 0] = 10
    assert original.pos[0, 0] == 0


@pytest.mark.parametrize("problem", ["hash", "order", "cutoff", "no_metal", "two_metals", "nan", "missing"])
def test_graph_input_failures_are_not_exclusions(tmp_path, monkeypatch, problem):
    root, table, cfg, manifest, graph = fixture(tmp_path, monkeypatch)
    if problem == "hash": manifest["molecules"]["AAA"]["xyz_sha256"] = "wrong"
    elif problem == "order": table.index = ["BBB"]
    elif problem == "cutoff": cfg.cutoff = 6.
    elif problem == "no_metal": graph.z[:] = 1
    elif problem == "two_metals": graph.z[:] = 26
    elif problem == "nan": graph.pos[0, 0] = float("nan")
    else: monkeypatch.setattr(module, "build_data", lambda *args: None)
    with pytest.raises(ValueError):
        module.verified_graphs(root, table, ["AAA"], cfg, manifest)


def test_outer_gate_failure_prevents_graph_preparation(tmp_path, monkeypatch):
    def reject(*args): raise ValueError("authorization rejected")
    def forbidden(*args): pytest.fail("Graph preparation ran after denied authorization")
    monkeypatch.setattr(module, "load_outer_table", reject)
    monkeypatch.setattr(module, "verified_graphs", forbidden)
    with pytest.raises(ValueError, match="authorization"):
        module.load_outer_graphs(tmp_path, 0, None, "source", None, "manifest")
