import pytest

from revision.richer_comparison import CONDITIONS, CONTRASTS, DESCRIPTORS, load_condition


def test_complete_fixed_scope():
    assert len(DESCRIPTORS) == 10
    assert len(CONDITIONS) == len(set(CONDITIONS)) == 13
    assert len(CONTRASTS) == len(set(map(tuple, CONTRASTS))) == 43
    assert all(a in CONDITIONS and b in CONDITIONS and a != b for a, b in CONTRASTS)
    for descriptor in DESCRIPTORS:
        assert [descriptor, "original_painn_3d"] in CONTRASTS
        assert [descriptor, "original_schnet_3d"] in CONTRASTS
        assert [descriptor, "graph_unatq_matched_capacity"] in CONTRASTS


def test_unknown_condition_rejected_before_io():
    with pytest.raises(ValueError, match="Unspecified"):
        load_condition(None, "unplanned", None, None, None)
