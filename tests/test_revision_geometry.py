import io

import numpy as np
import pytest

from revision.geometry_inputs import noise_positions, rigid_positions, xyz_records, revision_output
from tmqmg_es.data.geometry import radius_graph


def test_strict_xyz_records():
    text = "3\nCSD_code = SAMPLE | q = 0 | S = 0\nFe 0 0 0\nC 1 0 0\nH 2 0 0\n\n"
    mol, q, z, pos, original = next(xyz_records(io.StringIO(text)))
    assert mol == "SAMPLE" and q == 0
    assert z.tolist() == [26, 6, 1]
    assert pos.shape == (3, 3)
    assert original.strip() == text.strip()
    assert next(xyz_records(io.StringIO(text.replace("q = 0", "q = 2"))))[1] == 2
    with pytest.raises(ValueError):
        list(xyz_records(io.StringIO(text.replace("q = 0", "q = 0.5"))))
    with pytest.raises(ValueError):
        list(xyz_records(io.StringIO(text.replace("H 2 0 0", "H nan 0 0"))))
    with pytest.raises(ValueError):
        list(xyz_records(io.StringIO(text.replace("SAMPLE", "../bad"))))
    with pytest.raises(ValueError):
        list(xyz_records(io.StringIO(text.replace("H 2 0 0", ""))))


def test_reproducible_noise_and_no_mutation():
    pos = np.arange(30, dtype=float).reshape(10, 3)
    before = pos.copy()
    a = noise_positions(pos, "A", 0.1, 0)
    b = noise_positions(pos, "A", 0.1, 0)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(pos, before)
    np.testing.assert_allclose((a - pos).mean(0), 0, atol=1e-6)
    assert not np.array_equal(a, noise_positions(pos, "A", 0.1, 1))
    assert not np.array_equal(a, noise_positions(pos, "B", 0.1, 0))


def test_rigid_motion_preserves_distances_and_edges():
    pos = np.random.default_rng(17).normal(size=(40, 3)).astype(np.float32)
    rotated = rigid_positions(pos)
    d = np.linalg.norm(pos[:, None] - pos[None, :], axis=-1)
    dr = np.linalg.norm(rotated[:, None] - rotated[None, :], axis=-1)
    np.testing.assert_allclose(d, dr, atol=2e-6)
    np.testing.assert_array_equal(radius_graph(pos, 5), radius_graph(rotated, 5))


def test_outputs_cannot_escape_revision(tmp_path):
    root = tmp_path / "V3_After_Rev"
    with pytest.raises(ValueError):
        revision_output(tmp_path / "not_v3", root=root)
    with pytest.raises(ValueError):
        revision_output(root / "revision/../outside", root=root)
    assert revision_output(root / "revision/inside", root=root) == root / "revision/inside"
