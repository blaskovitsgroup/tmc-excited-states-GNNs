import numpy as np

from revision.audit_final_bootstrap import interval


def test_unequal_group_sizes_use_molecule_weights():
    delta = np.array([0., 0., 9.])
    groups = np.array(["a", "a", "b"])
    rng = np.random.default_rng(11)
    expected = []
    for _ in range(200):
        draw = rng.integers(0, 2, 2)
        members = [value for g in draw for value in ([0., 0.] if g == 0 else [9.])]
        expected.append(np.mean(members))
    np.testing.assert_allclose(interval(delta, groups, 11, 200), np.quantile(expected, [.025, .975]))


def test_insufficient_groups():
    assert interval([], [], 1, 200) is None
    assert interval([1., 2.], ["a", "a"], 1, 200) is None
