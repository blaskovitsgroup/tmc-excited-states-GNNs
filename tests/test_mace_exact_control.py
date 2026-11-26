import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mace")

from tmqmg_es.models.excitonnet import TMCExcitonNet  # noqa: E402


@pytest.mark.skipif(
    not os.environ.get("TMQMG_MACE_MP_PATH"),
    reason="TMQMG_MACE_MP_PATH is required",
)
def test_exact_mace_pair_differs_only_in_representation_initialization():
    kwargs = {
        "hidden": 128,
        "n_interactions": 2,
        "cutoff": 6.0,
        "cond_dim": 256,
        "backbone_initialization_seed": 2737188456,
    }
    torch.manual_seed(1234)
    random_model = TMCExcitonNet(
        backbone="mace_mp_exact_random",
        **kwargs,
    )
    torch.manual_seed(1234)
    pretrained_model = TMCExcitonNet(
        backbone="mace_mp_exact_pretrained",
        **kwargs,
    )

    random_state = random_model.state_dict()
    pretrained_state = pretrained_model.state_dict()
    assert list(random_state) == list(pretrained_state)
    assert all(
        random_state[name].shape == pretrained_state[name].shape
        for name in random_state
    )

    downstream_names = [
        name for name in random_state if not name.startswith("backbone.mace.")
    ]
    assert all(
        torch.equal(random_state[name], pretrained_state[name])
        for name in downstream_names
    )
    representation_names = [
        name
        for name in random_state
        if name.startswith("backbone.mace.") and random_state[name].is_floating_point()
    ]
    assert any(
        not torch.equal(random_state[name], pretrained_state[name])
        for name in representation_names
    )
    assert not any(
        parameter.requires_grad
        for parameter in random_model.backbone.mace.readouts.parameters()
    )
    assert not any(
        parameter.requires_grad
        for parameter in pretrained_model.backbone.mace.readouts.parameters()
    )


@pytest.mark.skipif(
    not os.environ.get("TMQMG_MACE_MP_PATH"),
    reason="TMQMG_MACE_MP_PATH is required",
)
@pytest.mark.parametrize(
    "backbone", ["mace_mp_exact_random", "mace_mp_exact_pretrained"]
)
def test_exact_mace_node_embeddings_are_rotation_invariant(backbone):
    model = TMCExcitonNet(
        backbone=backbone,
        hidden=128,
        n_interactions=2,
        cutoff=6.0,
        cond_dim=256,
        backbone_initialization_seed=2737188456,
    )
    model.eval()
    z = torch.tensor([26, 7, 7, 6], dtype=torch.long)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.7, 0.0], [0.0, 0.0, 1.3]]
    )
    edge_index = torch.tensor(
        [
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3],
            [1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2],
        ],
        dtype=torch.long,
    )
    rotation = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    batch = torch.zeros(len(z), dtype=torch.long)
    with torch.no_grad():
        first = model.backbone(z, pos, edge_index, batch)
        second = model.backbone(z, pos @ rotation, edge_index, batch)
    assert np.max(np.abs(first.numpy() - second.numpy())) < 1e-5
