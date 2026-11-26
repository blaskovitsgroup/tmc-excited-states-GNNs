import inspect
import json
from pathlib import Path

from revision.architecture_comparison import CONDITIONS, CONTRASTS, CONTRAST_GROUPS, OUTPUT, PROTOCOL
from revision import readout_comparison as old
from revision import audit_readout_comparison as audit


def test_complete_conditions_and_no_redundant_contrasts():
    root = Path(__file__).resolve().parents[1]
    architecture = json.loads((root / "revision/protocol_architecture.json").read_text())
    assert CONDITIONS == [r["condition"]["name"] for r in architecture["conditions"]]
    assert len(CONDITIONS) == 15
    assert len(CONTRASTS) == len({tuple(p) for p in CONTRASTS}) == 24
    assert all(a in CONDITIONS and b in CONDITIONS and a != b for a, b in CONTRASTS)
    assert len(CONTRAST_GROUPS) == 7


def test_original_analysis_defaults_are_preserved():
    assert PROTOCOL != old.PROTOCOL and OUTPUT != old.OUTPUT
    assert len(old.CONDITIONS) == len(old.CONTRASTS) == 4
    for f in (old.main, audit.main):
        p = inspect.signature(f).parameters
        assert p["protocol_path"].default == old.PROTOCOL
        assert p["output"].default == old.OUTPUT
        assert p["conditions"].default == old.CONDITIONS
        assert p["contrast_pairs"].default == old.CONTRASTS


def test_context_forwards_only_root_to_parent(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    calls = []
    def parent(project):
        calls.append(project)
        return ({}, {}, None, {}, [])
    monkeypatch.setattr(old, "parent_context", parent)
    result = old.context(root, protocol_path=PROTOCOL, conditions=CONDITIONS,
                         contrast_pairs=CONTRASTS)
    assert calls == [root]
    assert result[0]["conditions"] == CONDITIONS
