import numpy as np
import pytest

from revision.audit_final_spectral_controls import broaden, scores


def test_single_line_and_zero_spectrum():
    energy = np.ones((1, 30))
    f = np.zeros((1, 30))
    f[0, 0] = 2
    curve = broaden(energy, f)
    expected = 2 * np.exp(-(np.linspace(.5, 8, 256) - 1)**2 / .08)
    np.testing.assert_allclose(curve[0], expected)
    cosine, iae = scores(curve, curve)
    np.testing.assert_allclose(cosine, 1)
    np.testing.assert_array_equal(iae, 0)
    zero = np.zeros_like(curve)
    cosine, iae = scores(zero, zero)
    np.testing.assert_array_equal(cosine, 0)
    np.testing.assert_array_equal(iae, 0)


def test_negative_strength_is_not_clipped():
    with pytest.raises(AssertionError):
        broaden(np.ones((1, 30)), -np.ones((1, 30)))
