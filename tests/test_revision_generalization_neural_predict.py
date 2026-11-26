from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from revision import generalization_neural_predict as adapter
from revision.generalization_neural import HEAD_WIDTHS
from revision.descriptor_comparison_adapter import SHAPES
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.trainer import TrainConfig, build_model


def graph(name="A"):
    return Data(z=torch.tensor([26, 7]), pos=torch.tensor([[0., 0., 0.], [2., 0., 0.]]),
                edge_index=torch.tensor([[0, 1], [1, 0]]), metal_idx=torch.tensor([0]),
                charge=torch.tensor([0.]), mol_id=name, num_nodes=2,
                nq_x=torch.tensor([[26., 0.], [7., 0.]]),
                nq_edge_index=torch.tensor([[0, 1], [1, 0]]), nq_edge_attr=torch.zeros(2, 1),
                E=torch.full((1, 2, 30), float("nan")), ct=torch.tensor([[3, 3]]),
                arbitrary_label=torch.tensor([123.]))


def support():
    return {k: np.ones((2, shape[0]), bool) for k, shape in SHAPES.items()}


class Model(torch.nn.Module):
    def __init__(self, mutate=False, invalid=None):
        super().__init__()
        self.register_buffer("counter", torch.tensor(0))
        self.mutate, self.invalid = mutate, invalid
        self.dropout = torch.nn.Dropout()

    def forward(self, batch):
        assert not torch.is_grad_enabled()
        assert "E" not in batch and "ct" not in batch and "arbitrary_label" not in batch
        if self.mutate:
            self.counter += 1
        out = {"context": {}}
        for s in ("gasphase", "acetone"):
            out[s] = {k: torch.ones(batch.num_graphs, width) * .5 for k, width in HEAD_WIDTHS.items()}
            out[s]["E"] = torch.linspace(1, 10, 30).expand(batch.num_graphs, -1).clone()
            if self.invalid == "bounds":
                out[s]["E"][:, -1] = 16.
            if self.invalid == "nan":
                out[s]["peak_f"][:, 0] = float("nan")
        return out


@pytest.mark.parametrize("regime", ["A", "G"])
def test_target_free_copy_and_no_input_mutation(regime):
    original = graph()
    clean = adapter.prediction_graph(original, regime)
    assert not {"E", "ct", "arbitrary_label"} & set(clean.keys())
    assert ("pos" in clean) == (regime == "A")
    assert ("nq_x" in clean) == (regime == "G")
    clean.charge += 3
    assert original.charge.item() == 0
    assert torch.isnan(original.E).all()


@pytest.mark.parametrize("regime", ["A", "G"])
def test_prediction_axes_all_heads_order_and_probabilities(regime):
    model = Model().eval()
    masks = support()
    masks["nto"][:] = False
    result = adapter.predict_member(model, SimpleNamespace(regime=regime, batch_size=1),
                                    [graph("B"), graph("A")], ["B", "A"], masks, "cpu")
    for key, shape in SHAPES.items():
        assert result[key].shape == (2, 2, *shape)
        assert np.isfinite(result[key]).all()
    np.testing.assert_allclose(result["ct"].sum(-1), 1)
    np.testing.assert_allclose(result["band"].sum(-1), 1)
    assert result["ct"].shape == (2, 2, 1, 4)
    assert model.counter == 0


@pytest.mark.parametrize("case", ["train", "child_train", "mutation", "bounds", "nan", "ids", "duplicate", "empty", "support", "batch"])
def test_prediction_fails_closed(case):
    model = Model(mutate=case == "mutation", invalid=case).eval()
    cfg = SimpleNamespace(regime="A", batch_size=1)
    data, ids, masks, size = [graph()], ["A"], support(), None
    if case == "train":
        model.train()
    if case == "child_train":
        model.dropout.train()
    if case == "ids":
        ids = ["B"]
    if case == "duplicate":
        data, ids = [graph(), graph()], ["A", "A"]
    if case == "empty":
        data, ids = [], []
    if case == "support":
        del masks["ct"]
    if case == "batch":
        size = 0
    with pytest.raises(ValueError):
        adapter.predict_member(model, cfg, data, ids, masks, "cpu", size)


@pytest.mark.parametrize("case", ["regime", "missing", "nonfinite", "id"])
def test_reject_invalid_inputs(case):
    data, regime = graph(), "A"
    if case == "regime":
        regime = "C"
    if case == "missing":
        del data.pos
    if case == "nonfinite":
        data.charge[:] = float("inf")
    if case == "id":
        data.mol_id = 1
    with pytest.raises(ValueError):
        adapter.prediction_graph(data, regime)


def fixture_plan(tmp_path, monkeypatch, kind="generalization_neural"):
    root = tmp_path / "V3_After_Rev"
    (root / "revision").mkdir(parents=True)
    manifest = root / "revision/ensemble.json"
    manifest.write_text("{}")
    task = {"task_id": 0, "study": "learning_1.0" if kind != "generalization_neural" else "learning_0.01",
            "condition": "painn_3d", "kind": kind, "manifest": "revision/ensemble.json",
            "manifest_sha256": sha256_file(manifest), "selection": {"members": [{"seed": i} for i in range(5)]}}
    plan = {"seeds": list(range(5)), "families": list(SHAPES), "tasks": [task]}
    path = root / adapter.PLAN
    path.write_text(json.dumps(plan))
    monkeypatch.setattr(adapter, "PLAN_SHA", sha256_file(path))
    return root, task


def test_frozen_selection_rejects_three_members_and_changes(tmp_path, monkeypatch):
    root, task = fixture_plan(tmp_path, monkeypatch)
    assert adapter.frozen_task(root, task)["seeds"] == list(range(5))
    for edit in (lambda t: t["selection"]["members"].pop(), lambda t: t.update(study="metal_Fe"),
                 lambda t: t.update(kind="descriptor")):
        changed = deepcopy(task)
        edit(changed)
        with pytest.raises(ValueError):
            adapter.frozen_task(root, changed)
    (root / task["manifest"]).write_text("[]")
    with pytest.raises(ValueError):
        adapter.frozen_task(root, task)


@pytest.mark.parametrize("relative", ["/tmp/checkpoint.pt", "../checkpoint.pt"])
def test_scoped_path_rejects_escape(tmp_path, relative):
    with pytest.raises(ValueError):
        adapter.scoped_path(tmp_path, relative)


def test_selected_checkpoint_strict_loading_and_provenance(tmp_path, monkeypatch):
    root = tmp_path
    cfg = TrainConfig(model_id="painn_3d", backbone="painn", regime="A", hidden=8, cond_dim=8, n_interactions=1)
    from dataclasses import asdict
    config = asdict(cfg)
    report = {"config": config, "config_sha256": object_sha256(config), "data_fingerprint_sha256": "frozen", "best_epoch": 7}
    model = build_model(cfg)
    checkpoint = {"cfg": config, "config_sha256": report["config_sha256"], "data_fingerprint_sha256": "frozen",
                  "best_epoch": 7, "model": model.state_dict()}
    path = root / "model.pt"
    torch.save(checkpoint, path)
    monkeypatch.setattr(adapter, "member_records", lambda *args: ({"seed": cfg.seed}, report, path, {}))
    loaded, _, record = adapter.load_member(root, {}, 0, "cpu")
    assert not any(m.training for m in loaded.modules())
    assert not any(p.requires_grad for p in loaded.parameters())
    assert record["best_epoch"] == 7
    for key in model.state_dict():
        assert torch.equal(loaded.state_dict()[key], model.state_dict()[key])
    checkpoint["best_epoch"] = 6
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="selected epoch"):
        adapter.load_member(root, {}, 0, "cpu")


def test_ensemble_never_drops_failed_member(tmp_path, monkeypatch):
    root, task = fixture_plan(tmp_path, monkeypatch)
    seen = []

    def loader(root, task, index, device):
        seen.append(index)
        if index == 2:
            raise ValueError("preserved failed member")
        return Model().eval(), SimpleNamespace(regime="A", batch_size=1), {"seed": index}

    monkeypatch.setattr(adapter, "load_member", loader)
    with pytest.raises(ValueError, match="preserved failed"):
        adapter.predict_ensemble(root, task, [graph()], ["A"], support(), "cpu")
    assert seen == [0, 1, 2]


@pytest.mark.parametrize("condition", ["painn_3d", "graph_baseline", "graph_unatq", "graph_dnatq"])
def test_real_model_accepts_target_free_inputs(condition):
    from tmqmg_es.train.trainer import MODEL_SPECS
    from tmqmg_es.data.natqg import feature_dims
    cfg = TrainConfig(model_id=condition, **MODEL_SPECS[condition], hidden=8, cond_dim=8,
                      n_interactions=1, natqg_layers=1,
                      confirmatory=False, study_status="revision_r1_generalization",
                      revision_readout=None if condition == "painn_3d" else "metal_attention")
    data = graph()
    if cfg.regime == "G":
        node_dim, edge_dim = feature_dims(cfg.natqg_type)
        data.nq_x = torch.zeros(2, node_dim)
        data.nq_x[:, 0] = torch.tensor([26., 7.])
        data.nq_edge_attr = torch.zeros(2, edge_dim)
    model = build_model(cfg).eval()
    clean = adapter.prediction_graph(data, cfg.regime)
    from torch_geometric.loader import DataLoader
    with torch.inference_mode():
        original = model(next(iter(DataLoader([data], batch_size=1))))
        sanitized = model(next(iter(DataLoader([clean], batch_size=1))))
    for solvent in ("gasphase", "acetone"):
        for head in HEAD_WIDTHS:
            torch.testing.assert_close(original[solvent][head], sanitized[solvent][head], rtol=0, atol=0)
