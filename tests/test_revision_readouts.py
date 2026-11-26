import copy

import pytest
import torch
from torch_geometric.data import Batch, Data

from revision.readout_models import MolecularReadout, encode_attributed_nodes, metal_indices
from tmqmg_es.data.natqg import feature_dims
from tmqmg_es.models.excitonnet import MetalAttentionReadout
from tmqmg_es.models.natqg_encoder import NatQGEncoder
from tmqmg_es.train.trainer import MODEL_SPECS, TrainConfig, _validate_config, build_model


def tiny_batch(graph_type="baseline"):
    nd, ed = feature_dims(graph_type)
    result = []
    for charge in [0., 1.]:
        # Deliberately different graph/XYZ node ordering, same molecule composition.
        x = torch.rand(3, nd)
        x[:, 0] = torch.tensor([6., 8., 40.])
        d = Data(z=torch.tensor([40, 6, 8]), pos=torch.tensor([[0., 0., 0.], [1.8, 0., 0.], [0., 2., 0.]]),
                 edge_index=torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]]),
                 nq_x=x, nq_edge_index=torch.tensor([[2, 0, 2, 1], [0, 2, 1, 2]]),
                 nq_edge_attr=torch.rand(4, ed), metal_idx=torch.tensor([0]), charge=torch.tensor([charge]))
        d.num_nodes = 3
        result.append(d)
    return Batch.from_data_list(result)


def test_attention_formula_matches_original_and_supports_float64():
    torch.manual_seed(10)
    old = MetalAttentionReadout(8)
    new = MolecularReadout(8, "metal_attention")
    new.load_state_dict(old.state_dict(), strict=True)
    h, batch, ptr = torch.randn(7, 8), torch.tensor([0, 0, 0, 1, 1, 1, 1]), torch.tensor([0, 3, 7])
    local_metal = torch.tensor([2, 1])
    torch.testing.assert_close(new(h, batch, 2, torch.tensor([2, 4])), old(h, batch, ptr, local_metal), rtol=0, atol=0)
    assert new.double()(h.double(), batch, 2, torch.tensor([2, 4])).dtype == torch.float64


def test_intensive_readouts_do_not_scale_with_repeated_atomic_representations():
    torch.manual_seed(11)
    h = torch.randn(4, 8)
    for kind in ("mean", "metal_attention", "mean_sum"):
        readout = MolecularReadout(8, kind)
        original = readout(h, torch.zeros(4, dtype=torch.long), 1, torch.tensor([0]))
        repeated = readout(h.repeat(2, 1), torch.zeros(8, dtype=torch.long), 1, torch.tensor([0]))
        if kind == "mean_sum":
            torch.testing.assert_close(repeated[:, :8], original[:, :8])
            torch.testing.assert_close(repeated[:, 8:], 2 * original[:, 8:])
        else:
            torch.testing.assert_close(repeated, original)


def test_graph_atom_encoder_matches_original_mean_sum_exactly():
    batch = tiny_batch()
    encoder = NatQGEncoder(4, 1, hidden=8).eval()
    h = encode_attributed_nodes(encoder, batch)
    old = encoder(batch.nq_x, batch.nq_edge_index, batch.nq_edge_attr, batch.batch, 2)
    new = MolecularReadout(8, "mean_sum")(h, batch.batch, 2)
    torch.testing.assert_close(old, new, rtol=0, atol=0)


def test_metal_readout_uses_each_graph_own_atomic_numbers_and_rejects_invalid_inputs():
    batch = tiny_batch()
    assert metal_indices(batch.z, batch.batch, 2).tolist() == [0, 3]
    assert metal_indices(batch.nq_x[:, 0].long(), batch.batch, 2).tolist() == [2, 5]
    z = batch.z.clone()
    z[0] = 6
    with pytest.raises(ValueError, match="exactly one"):
        metal_indices(z, batch.batch, 2)
    z[0], z[1] = 40, 26
    with pytest.raises(ValueError, match="exactly one"):
        metal_indices(z, batch.batch, 2)


@pytest.mark.parametrize("model_id", ["graph_baseline", "graph_unatq", "graph_dnatq", "schnet_3d", "painn_3d", "painn_baseline_fusion", "painn_unatq_fusion", "painn_dnatq_fusion"])
def test_all_eight_architectures_have_all_heads_and_finite_gradients(model_id):
    cfg = TrainConfig(model_id=model_id, **MODEL_SPECS[model_id], hidden=12, cond_dim=16, n_interactions=2,
                      natqg_layers=2, dropout=0., confirmatory=False, study_status="revision_r1_architecture",
                      revision_readout="metal_attention")
    model = build_model(cfg)
    batch = tiny_batch(cfg.natqg_type)
    outputs = model(batch)
    loss = 0
    for env in ("gasphase", "acetone"):
        assert outputs[env]["E"].shape == outputs[env]["logf"].shape == (2, 30)
        assert outputs[env]["ct_logits"].shape == (2, 4)
        assert outputs[env]["mfrac"].shape == (2, 2)
        for value in outputs[env].values():
            assert torch.isfinite(value).all()
            loss = loss + value.square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    original = model(batch)["acetone"]["E"]
    moved = copy.deepcopy(batch)
    moved.pos = moved.pos[:, [1, 2, 0]] + 7.
    torch.testing.assert_close(model(moved)["acetone"]["E"], original, rtol=2e-5, atol=2e-5)
    if cfg.regime == "G":
        moved.pos = torch.randn_like(batch.pos) * 100
        torch.testing.assert_close(model(moved)["acetone"]["E"], original, rtol=0, atol=0)
    restored = build_model(cfg).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored(batch)["acetone"]["E"], original, rtol=0, atol=0)


def test_alternate_readout_cannot_enter_original_or_geometry_runs():
    for cfg in [TrainConfig(revision_readout="mean"),
                TrainConfig(confirmatory=False, study_status="revision_r1_geometry", revision_readout="mean"),
                TrainConfig(confirmatory=False, study_status="revision_r1_architecture")]:
        with pytest.raises(ValueError, match="readout"):
            _validate_config(cfg)
    cfg = TrainConfig(confirmatory=False, study_status="revision_r1_architecture", revision_readout="metal_attention")
    _validate_config(cfg)


def test_attention_permutation_invariance():
    h = torch.randn(8, 12)
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    z = torch.tensor([40, 6, 8, 1, 6, 26, 1, 8])
    readout = MolecularReadout(12, "metal_attention")
    expected = readout(h, batch, 2, metal_indices(z, batch, 2))
    permutation = torch.tensor([3, 0, 2, 1, 7, 4, 6, 5])
    actual = readout(h[permutation], batch, 2, metal_indices(z[permutation], batch, 2))
    torch.testing.assert_close(actual, expected)
