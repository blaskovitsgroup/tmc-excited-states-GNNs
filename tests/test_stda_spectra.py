import numpy as np
import pytest
from revision.compare_stda_spectra_20261021 import checked_curve, scalar_curve
from revision.trivial_baselines import spectrum_scores


def test_scalar_identity_and_low_state():
    e = np.tile(np.linspace(.0017, 9, 30), (60, 1))
    f = np.full_like(e, .1)
    curve = checked_curve(e, f)
    np.testing.assert_allclose(curve, scalar_curve(e, f), rtol=1e-12, atol=1e-14)
    cosine, iae = spectrum_scores(curve, curve)
    np.testing.assert_allclose(cosine, 1)
    np.testing.assert_array_equal(iae, 0)


@pytest.mark.parametrize('bad', [np.nan, -1., np.inf])
def test_invalid_energy_rejected(bad):
    e = np.ones((60, 30)); e[0, 0] = bad
    with pytest.raises(ValueError):
        checked_curve(e, np.ones_like(e))


def test_missing_case_rejected():
    with pytest.raises(ValueError):
        checked_curve(np.ones((59, 30)), np.ones((59, 30)))
