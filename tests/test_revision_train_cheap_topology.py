import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from revision.train_cheap_topology import cached_factory, configuration
from tmqmg_es.train import trainer


def test_all_ten_configs_have_isolated_paths():
    root = Path(__file__).resolve().parents[1]
    protocol = json.loads((root / "revision/protocol_cheap_topology_design.json").read_text())
    paths = set()
    for condition in protocol["conditions"]:
        for seed in protocol["seeds"]:
            cfg = configuration(root, protocol, condition, seed)
            assert "cheap_topology_training" in cfg.development_table
            assert "cheap_topology_training" in cfg.data_fingerprint_file
            assert not cfg.resume and cfg.initial_checkpoint is None
            paths.add(cfg.out_dir)
    assert len(paths) == 10
    with pytest.raises(ValueError):
        configuration(root, protocol, "unknown", 1)


def test_factory_restored_on_error_and_rejects_wrong_ids():
    original = trainer.make_datasets
    parts = {"train": ["A"], "val": ["B"]}
    datasets = {p: [SimpleNamespace(mol_id=i) for i in ids] for p, ids in parts.items()}
    with pytest.raises(ValueError, match="different topology"):
        with cached_factory(datasets, {"partition_ids": parts}):
            trainer.make_datasets(pd.DataFrame({"id": ["A", "B"]}), {},
                                  SimpleNamespace(subset=None), None, "fingerprint")
    assert trainer.make_datasets is original


def test_factory_returns_only_bound_cached_records():
    parts = {"train": ["A"], "val": ["B"]}
    datasets = {p: [SimpleNamespace(mol_id=i) for i in ids] for p, ids in parts.items()}
    with cached_factory(datasets, {"partition_ids": parts}):
        assert trainer.make_datasets(pd.DataFrame({"id": ["A", "B"]}), parts,
                                     SimpleNamespace(subset=None), None, "fp") is datasets
