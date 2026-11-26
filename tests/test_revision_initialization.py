from dataclasses import asdict

import pytest
import torch

from tmqmg_es.provenance import sha256_file
from tmqmg_es.train.trainer import TrainConfig, _validate_config, initialize_revision_weights


def test_initial_weights_are_not_allowed_in_original_confirmatory_runs():
    with pytest.raises(ValueError, match="revision geometry"):
        _validate_config(TrainConfig(initial_checkpoint="some.pt", initial_checkpoint_sha256="hash"))


def test_initialization_restores_only_matching_seed_and_checked_weights(tmp_path):
    cfg = TrainConfig(backbone="painn", model_id="painn_3d", confirmatory=False, study_status="revision_r1_geometry")
    source = torch.nn.Linear(2, 1)
    path = tmp_path / "initial.pt"
    torch.save({"cfg": asdict(cfg), "model": source.state_dict()}, path)
    cfg.initial_checkpoint = str(path)
    cfg.initial_checkpoint_sha256 = sha256_file(path)
    _validate_config(cfg)
    destination = torch.nn.Linear(2, 1)
    initialize_revision_weights(destination, cfg)
    for a, b in zip(source.parameters(), destination.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    cfg.seed += 1
    with pytest.raises(ValueError, match="seed"):
        initialize_revision_weights(destination, cfg)
    cfg.initial_checkpoint_sha256 = "wrong"
    with pytest.raises(RuntimeError, match="checksum"):
        initialize_revision_weights(destination, cfg)


def test_scratch_weights_are_untouched():
    model = torch.nn.Linear(2, 1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    initialize_revision_weights(model, TrainConfig())
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)
