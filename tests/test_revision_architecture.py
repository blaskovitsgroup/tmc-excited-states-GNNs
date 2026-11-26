from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import torch
from torch_geometric.data import Data

from revision.architecture_controls import conditions, make_config
from revision.audit_architecture_readiness import TRAIN_SOURCE, check_smoke, check_source_records
from revision.prepare_architecture import audit_gml, edge_records, partition_ids
from revision.train_architecture import cache_gate
from tmqmg_es.data.natqg import SCHEMAS, parse_gml
from tmqmg_es.train.trainer import FROZEN_SEEDS, build_model
from tmqmg_es.provenance import object_sha256, sha256_file


def test_conditions_are_bounded_and_isolated(tmp_path):
    controls = conditions()
    assert len(controls) == len({c["name"] for c in controls}) == 15
    root = tmp_path / "V3_After_Rev"
    for c in controls:
        cfg = make_config(root, c, FROZEN_SEEDS[0])
        assert not cfg.confirmatory and not cfg.resume and cfg.initial_checkpoint is None
        assert cfg.checkpoint_selection == "energy_mae" and cfg.loss_weights == {}
        assert cfg.epochs == 300 and cfg.batch_size == 256 and cfg.lr == 2e-4
        assert str(root / "revision") in cfg.out_dir
    bad = deepcopy(controls[0])
    bad["hidden"] = 193
    with pytest.raises(ValueError):
        make_config(root, bad, FROZEN_SEEDS[0])
    with pytest.raises(ValueError):
        make_config(root, controls[0], 123)


@pytest.mark.parametrize("model,expected", [("graph_baseline", 2920136), ("graph_unatq", 2930056),
                                            ("graph_dnatq", 2930056), ("schnet_3d", 2919433)])
def test_matched_capacity_exact(model, expected, tmp_path):
    c = next(c for c in conditions() if c["name"] == f"{model}_matched_capacity")
    m = build_model(make_config(tmp_path / "V3_After_Rev", c, FROZEN_SEEDS[0]))
    assert sum(p.numel() for p in m.parameters()) == expected
    assert abs(expected / 2922446 - 1) < .003


@pytest.mark.parametrize("kind", ["baseline", "u-NatQ", "d-NatQ"])
def test_gml_independent_replay(tmp_path, kind):
    g = nx.MultiDiGraph() if kind == "d-NatQ" else nx.MultiGraph()
    g.graph.update(meta_data={"id": "TEST"}, feature_charge=0)
    for i, z in enumerate([26, 8, 1]):
        fields = {key: 0.0 for key in SCHEMAS[kind]["node"]}
        fields["feature_atomic_number"] = z
        g.add_node(i, **fields)
    g.add_edge(0, 1, **{key: i + .5 for i, key in enumerate(SCHEMAS[kind]["edge"])})
    g.add_edge(1, 2, **{key: i + .7 for i, key in enumerate(SCHEMAS[kind]["edge"])})
    path = tmp_path / "TEST.gml"
    nx.write_gml(g, path)
    parsed = parse_gml(path, kind)
    data = Data(z=torch.tensor([26, 8, 1]), nq_x=torch.from_numpy(parsed["node_feat"]),
                nq_edge_index=torch.from_numpy(parsed["edge_index"]), nq_edge_attr=torch.from_numpy(parsed["edge_feat"]))
    result = audit_gml(path, kind, data, "TEST", 0)
    assert result["source_edges"] == 2
    assert result["message_edges"] == (2 if kind == "d-NatQ" else 4)
    with pytest.raises(ValueError):
        audit_gml(path, kind, data, "WRONG", 0)
    data.nq_edge_attr[0, 0] += 1
    with pytest.raises(ValueError):
        audit_gml(path, kind, data, "TEST", 0)


def test_edge_multiplicity_is_preserved():
    one = edge_records(np.array([[0], [1]]), [[1.]])
    two = edge_records(np.array([[0, 0], [1, 1]]), [[1.], [1.]])
    assert one != two


def test_split_metadata_are_not_treated_as_id_lists():
    original = {"train": list(range(100)), "val": list(range(100, 150)), "seed": 123, "schema_version": 2}
    smoke = partition_ids(original, True)
    assert list(smoke) == ["train", "val"]
    assert len(smoke["train"]) == len(smoke["val"]) == 32
    assert partition_ids(original, False) == {p: original[p] for p in ("train", "val")}
    assert original["seed"] == 123


def test_native_training_rejects_smoke_cache_or_changed_cache(tmp_path):
    root = tmp_path / "V3_After_Rev"
    folder = root / "revision/results/architecture_cache_audit"
    folder.mkdir(parents=True)
    execution = root / "revision/executions/architecture_prepare_smoke_fix_20261014"
    execution.mkdir(parents=True)
    manifest = execution / "source_manifest.json"
    manifest.write_text(json.dumps({"files": []}))
    protocol = {"counts": {"train": 59417, "val": 7431}, "ids_sha256": {"train": "a", "val": "b"}}
    path = root / "revision/protocol_architecture.json"
    path.write_text(json.dumps(protocol))
    cache = root / "revision/cache.pt"
    cache.write_bytes(b"audited")
    sources = folder / "baseline.sources.json"
    sources.write_text("[]")
    receipt = {"status": "passed", "smoke": False, "test_data_used": False, **protocol,
               "protocol_sha256": sha256_file(path), "all_cache_targets_and_masks_checked": True,
               "all_geometry_sources_verified": True, "independent_networkx_replay": True,
               "source_records_sha256": sha256_file(sources), "cache_files_sha256": {"revision/cache.pt": sha256_file(cache)},
               "source_manifest_sha256": sha256_file(manifest)}
    audit = folder / "baseline.json"
    audit.write_text(json.dumps(receipt))
    cfg = SimpleNamespace(regime="G", natqg_type="baseline")
    assert cache_gate(root, cfg, protocol)["kind"] == "baseline"
    audit.write_text(json.dumps({**receipt, "smoke": True}))
    with pytest.raises(ValueError):
        cache_gate(root, cfg, protocol)
    audit.write_text(json.dumps(receipt))
    cache.write_bytes(b"changed")
    with pytest.raises(ValueError):
        cache_gate(root, cfg, protocol)


def test_readiness_requires_exact_source_ids_and_partitions():
    split = {"train": ["A"], "val": ["B"]}
    matching = pd.DataFrame({"id": ["A", "B"], "dft_sha256": ["a", "b"]}).set_index("id")
    records = [{"id": m, "partition": p, "xyz_sha256": h} for m, p, h in
               (("A", "train", "a"), ("B", "val", "b"))]
    check_source_records(records, "xyz", split, matching)
    with pytest.raises(ValueError):
        check_source_records(records[::-1], "xyz", split, matching)
    corrupt = deepcopy(records)
    corrupt[1]["partition"] = "train"
    with pytest.raises(ValueError):
        check_source_records(corrupt, "xyz", split, matching)
    corrupt = deepcopy(records)
    corrupt[0]["xyz_sha256"] = "changed"
    with pytest.raises(ValueError):
        check_source_records(corrupt, "xyz", split, matching)


def test_readiness_directed_edges_and_self_loops():
    split = {"train": ["A"], "val": []}
    matching = pd.DataFrame({"id": ["A"], "dft_sha256": ["a"]}).set_index("id")
    record = {"id": "A", "partition": "train", "xyz_sha256": "a", "gml_sha256": "f"*64,
              "source_edges": 2, "message_edges": 3, "xyz_and_graph_atomic_order_equal": False}
    check_source_records([record], "baseline", split, matching)
    with pytest.raises(ValueError):
        check_source_records([record], "d-NatQ", split, matching)
    record["message_edges"] = 2
    check_source_records([record], "d-NatQ", split, matching)


def test_optimizer_readiness_checks_config_source_and_finite_losses():
    condition = conditions()[0]
    protocol = {"seeds": list(FROZEN_SEEDS)}
    candidate = {"condition": condition, "capacity": {"trainable": 1}}
    cache = {"cache_files_sha256": {"cache.pt": "datahash"}}
    cfg = make_config(Path("/scratch/ismael/V3_After_Rev"), condition, FROZEN_SEEDS[0])
    receipt = {"status": "passed", "protocol_sha256": "protocol", "condition": condition,
               "seed": FROZEN_SEEDS[0], "n_steps": 2, "all_heads_finite": True, "n_states": 30,
               "trained_weights_discarded": True, "test_data_used": False,
               "capacity": candidate["capacity"], "source_manifest_sha256": TRAIN_SOURCE,
               "cache_audit": {"kind": "baseline", "receipt_sha256": "receipt", **cache},
               "losses": [2., 1.], "device": "cuda", "slurm_job_id": "123",
               "config_sha256": object_sha256(asdict(cfg))}
    check_smoke(receipt, candidate, protocol, "protocol", cache, "receipt")
    for key, bad_value in (("losses", [2., float("nan")]), ("config_sha256", "changed"),
                           ("source_manifest_sha256", "changed"), ("test_data_used", True),
                           ("device", "cpu"), ("n_steps", 1), ("n_states", 1)):
        with pytest.raises(ValueError):
            check_smoke({**receipt, key: bad_value}, candidate, protocol, "protocol", cache, "receipt")
