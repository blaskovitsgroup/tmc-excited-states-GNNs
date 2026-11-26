import json
from pathlib import Path

import pandas as pd
import pytest

from revision import generalization_outer_inputs as module
from tmqmg_es.provenance import object_sha256, sha256_file


def setup_case(tmp_path, monkeypatch, kind="held_domain"):
    root = tmp_path/"V3_After_Rev"
    (root/"revision").mkdir(parents=True)
    (root/"outputs/phase1").mkdir(parents=True)
    ids = ["BBB", "AAA"]
    task = {"cohort": "synthetic"}
    cohort = dict(ids=ids, n=2, ids_sha256=object_sha256(ids), kind=kind)
    for name in ("cleaned_tmQMg_star.parquet", "development_cleaned.parquet"):
        (root/"outputs/phase1"/name).write_bytes(b"synthetic-not-a-real-parquet")
    def write(path, value):
        (root/path).write_text(json.dumps(value))
        return sha256_file(root/path)
    fingerprint = write("outputs/phase1/data_fingerprint.json", {
        "cleaned_table_sha256": sha256_file(root/"outputs/phase1/cleaned_tmQMg_star.parquet"),
        "development_table_sha256": sha256_file(root/"outputs/phase1/development_cleaned.parquet")})
    protocol = write("revision/protocol_generalization.json", {"input_sha256": {"outputs/phase1/data_fingerprint.json":fingerprint}})
    write(module.PLAN, {"input_sha256": {"revision/protocol_generalization.json":protocol}})
    write("revision/synthetic_authorization.json", {})
    events = []
    def gate(*args):
        events.append("gate")
        return task, cohort
    def read(path, filters):
        events.append("read")
        assert filters == [("id", "in", ids)]
        expected = "cleaned_tmQMg_star.parquet" if kind == "original_test" else "development_cleaned.parquet"
        assert Path(path).name == expected
        return pd.DataFrame({"id": ["AAA", "BBB"], "value": [1, 2]})
    monkeypatch.setattr(module, "require_authorization", gate)
    monkeypatch.setattr(module.pd, "read_parquet", read)
    return root, events


@pytest.mark.parametrize("kind", ["original_test", "held_domain"])
def test_gate_before_read_exact_filter_and_order(tmp_path, monkeypatch, kind):
    root, events = setup_case(tmp_path, monkeypatch, kind)
    table, _, _, receipt = module.load_outer_table(root, 0, "revision/synthetic_authorization.json", "source")
    assert events == ["gate", "read"]
    assert table.index.tolist() == ["BBB", "AAA"]
    assert table.value.tolist() == [2, 1]
    assert receipt["outer_targets_read"] is True


def test_rejected_authorization_never_reads_targets(tmp_path, monkeypatch):
    root, events = setup_case(tmp_path, monkeypatch)
    def reject(*args):
        raise ValueError("authorization rejected")
    monkeypatch.setattr(module, "require_authorization", reject)
    with pytest.raises(ValueError, match="authorization"):
        module.load_outer_table(root, 0, None, "source")
    assert events == []


def test_changed_source_rejected_before_target_read(tmp_path, monkeypatch):
    root, events = setup_case(tmp_path, monkeypatch)
    (root/"outputs/phase1/development_cleaned.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="inherited hash"):
        module.load_outer_table(root, 0, "revision/synthetic_authorization.json", "source")
    assert events == ["gate"]


@pytest.mark.parametrize("ids", [["AAA"], ["AAA", "BBB", "OUTSIDE"], ["AAA", "AAA"]])
def test_missing_extra_duplicate_rows_fail(tmp_path, monkeypatch, ids):
    root, _ = setup_case(tmp_path, monkeypatch)
    monkeypatch.setattr(module.pd, "read_parquet", lambda *args, **kwargs: pd.DataFrame({"id":ids}))
    with pytest.raises(ValueError):
        module.load_outer_table(root, 0, "revision/synthetic_authorization.json", "source")


def test_source_change_during_read_fails(tmp_path, monkeypatch):
    root, _ = setup_case(tmp_path, monkeypatch)
    def changing_read(path, **kwargs):
        Path(path).write_bytes(b"changed during read")
        return pd.DataFrame({"id": ["AAA", "BBB"]})
    monkeypatch.setattr(module.pd, "read_parquet", changing_read)
    with pytest.raises(ValueError, match="during read"):
        module.load_outer_table(root, 0, "revision/synthetic_authorization.json", "source")
