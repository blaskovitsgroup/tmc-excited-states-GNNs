import copy
import hashlib

import pytest
import torch

from revision.audit_model_capacity import capacity, verify_configuration
from tmqmg_es.provenance import object_sha256


def test_capacity_counts_parameters_not_buffers():
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4))
    counts = capacity(model)
    assert counts["total_parameters"] == counts["trainable_parameters"] == 24
    assert counts["buffer_elements"] == 9
    model[0].weight.requires_grad_(False)
    assert capacity(model)["trainable_parameters"] == 12


def test_only_known_historical_metadata_mapping_is_accepted():
    cfg = {"model_id": "graph_baseline", "study_status": "post_confirmatory_rerun", "hidden": 192,
           "cache_dir": "/scratch/ismael/tmqmg_es_data/v2/outputs/cache",
           "out_dir": "/scratch/ismael/tmqmg_es_data/v2/outputs/runs/graph_baseline_seed1"}
    old = {k: v for k, v in cfg.items() if k != "study_status"}
    old.update(correction_id="undirected_graph_v1",
               cache_dir="/scratch/ismael/tmqmg_es_data/v2/outputs/corrections/undirected_graph_v1/cache",
               out_dir="/scratch/ismael/tmqmg_es_data/v2/outputs/corrections/undirected_graph_v1/runs/graph_baseline_seed1")
    tensor = torch.ones(2)
    digest = hashlib.sha256(b"weights\0torch.float32\0(2,)\0" + tensor.numpy().tobytes()).hexdigest()
    ck = {"cfg": cfg, "config_sha256": object_sha256(cfg), "model": {"weights": tensor}}
    rp = {"config": cfg, "config_sha256": object_sha256(cfg)}
    member = {"config_sha256": object_sha256(old), "model_state_sha256": digest}
    result = verify_configuration(ck, rp, member)
    assert result["status"] == "historical_metadata_only_mismatch_explained"
    bad = copy.deepcopy(ck)
    bad["cfg"]["hidden"] = 193
    bad["config_sha256"] = object_sha256(bad["cfg"])
    with pytest.raises(ValueError, match="reconstruction"):
        verify_configuration(bad, {"config": bad["cfg"], "config_sha256": bad["config_sha256"]}, member)
    bad = copy.deepcopy(ck)
    bad["model"]["weights"][0] = 2
    with pytest.raises(ValueError, match="model-state"):
        verify_configuration(bad, rp, member)
    with pytest.raises(ValueError, match="disagree"):
        verify_configuration(ck, {**rp, "config_sha256": "wrong"}, member)
