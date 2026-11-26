import inspect

import pytest

from revision import original_anchor_comparison as comparison
from revision import readout_comparison, audit_readout_comparison


def test_fixed_comparison_scope():
    assert len(comparison.ORIGINALS) == 8
    assert len(comparison.CONDITIONS) == len(set(comparison.CONDITIONS)) == 23
    assert len(comparison.CONTRASTS) == len({tuple(x) for x in comparison.CONTRASTS}) == 18
    assert all(a in comparison.CONDITIONS and b in comparison.CONDITIONS and a != b
               for a, b in comparison.CONTRASTS)
    assert all(b.startswith("original_") for _, b in comparison.CONTRASTS)


def test_existing_loader_defaults_preserved():
    for function in (readout_comparison.main, audit_readout_comparison.main):
        assert inspect.signature(function).parameters["condition_loader"].default is readout_comparison.load_condition


def test_control_loader_forwarding(monkeypatch):
    calls = []
    def loader(*args):
        calls.append(args)
        return "arrays", "manifest"
    monkeypatch.setattr(comparison, "load_control", loader)
    args = (None, comparison.CONTROLS[0], {}, None, {})
    assert comparison.load_condition(*args) == ("arrays", "manifest")
    assert calls == [args]


def test_unknown_condition_rejected():
    with pytest.raises(ValueError, match="Unspecified"):
        comparison.load_condition(None, "unknown", {}, None, {})
