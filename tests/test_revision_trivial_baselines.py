import copy

import numpy as np
import pytest

from revision.audit_trivial_baselines import independent_spectra
from revision.trivial_baselines import (
    CONTINUOUS, GRID, confusion, ct_labels, evaluate, fit, majority, masked_mean,
    mean_spectrum, regression, spectrum, spectrum_scores,
)


def sample(n=4):
    e = np.broadcast_to(np.linspace(1, 7, 30), (n, 2, 30)).copy()
    e += np.arange(n)[:, None, None] * .05
    e[:, 1] += .1
    f = np.broadcast_to(np.linspace(.01, .3, 30), e.shape).copy()
    values = {"energy": e, "logf": np.log1p(f), "raw_f": f,
              "peak_energy": np.ones((n, 2, 3)), "peak_logf": np.full((n, 2, 3), .1),
              "peak_logwidth": np.ones((n, 2, 3)), "nto": np.full((n, 2, 2), .4),
              "ct": np.ones((n, 2, 1)), "band": np.ones((n, 2, 3))}
    return {k: (v, np.ones(v.shape, bool)) for k, v in values.items()}


def test_masked_mean_does_not_replace_missing_with_zero():
    y = np.array([[[2., np.nan]], [[4., 9.]]])
    m = np.array([[[True, False]], [[True, False]]])
    mean, count = masked_mean(y, m)
    assert mean[0, 0] == 3 and np.isnan(mean[0, 1])
    np.testing.assert_array_equal(count, [[2, 0]])
    m[0, 0, 1] = True
    with pytest.raises(ValueError):
        masked_mean(y, m)


def test_majority_ties_fixed_class_order_and_empty():
    assert majority(np.array([2, 1, 2, 1]), 4)[0] == 1
    assert majority(np.array([]), 4)[0] is None


@pytest.mark.parametrize("bad", [np.array([np.nan]), np.array([4]), np.array([-1]), np.array([1.5])])
def test_reject_invalid_ct_classes(bad):
    with pytest.raises(ValueError):
        confusion(bad, np.zeros(1), 4)


def test_uv_f1_can_be_near_one_with_zero_specificity():
    result = confusion(np.array([1] * 99 + [0]), np.ones(100), 2)
    assert result["per_class_f1"][1] > .99
    assert result["per_class_recall"][0] == 0


def test_absent_class_undefined_recall_and_zero_f1():
    result = confusion(np.ones(3), np.ones(3), 4)
    assert np.isnan(result["per_class_recall"][0])
    assert result["per_class_f1"][0] == 0
    assert result["macro_f1"] == .25


def test_pooled_r2_is_not_statewise_accuracy():
    y = np.array([[0., 10.], [2., 12.]])
    result = regression(y, np.ones_like(y, bool), np.array([1., 11.]))
    assert result["pooled"]["r2"] > .9
    assert all(v["r2"] == 0 for v in result["by_output"])


def test_regression_undefined_r2_and_missing_prediction():
    y = np.ones((3, 2))
    score = regression(y, np.ones_like(y, bool), np.array([1., np.nan]))
    assert score["by_output"][0]["r2"] is None
    assert score["unsupported_labels"] == 3


def test_end_to_end_excludes_only_visible_missing_ct():
    data = sample()
    data["band"][0][0, :, 1] = 0
    data["ct"][1][:2] = False
    data["ct"][0][:2] = np.nan
    labels, eligible, missing = ct_labels(data, 0, True)
    assert labels.tolist() == [4, 1, 1]
    assert eligible.tolist() == [True, False, True, True]
    assert missing == 1


def test_ct_mask_requires_visible_transition():
    data = sample()
    data["band"][0][0, :, 1] = 0
    with pytest.raises(ValueError):
        ct_labels(data, 0)


def test_mean_spectrum_not_spectrum_of_mean_lines():
    e = np.array([np.full(30, 2.), np.full(30, 5.)])
    f = np.full_like(e, .1)
    actual = mean_spectrum(e, f, batch=1)
    np.testing.assert_allclose(actual, spectrum(e, f).mean(0), atol=1e-14)
    assert not np.allclose(actual, spectrum(e.mean(0)[None], f.mean(0)[None])[0])


def test_independent_spectral_formula_and_metrics():
    data = sample()
    e, f = data["energy"][0][:, 0], data["raw_f"][0][:, 0]
    a, b = spectrum(e, f), independent_spectra(e, f)
    np.testing.assert_allclose(a, b, atol=1e-14)
    cos, iae = spectrum_scores(a, b)
    np.testing.assert_allclose(cos, 1., atol=1e-12)
    np.testing.assert_allclose(iae, 0., atol=1e-14)
    cos2, iae2 = spectrum_scores(2 * a, b)
    np.testing.assert_allclose(cos2, 1., atol=1e-12)
    np.testing.assert_allclose(iae2, 1., atol=1e-12)


def test_spectrum_no_missing_states_or_silent_clipping():
    with pytest.raises(ValueError):
        spectrum(np.ones((1, 29)), np.ones((1, 29)))
    with pytest.raises(ValueError):
        spectrum(np.ones((1, 30)), -np.ones((1, 30)))


def test_fitted_constants_ignore_validation_changes():
    training, validation = sample(), sample(2)
    fitted = fit(training)
    before = copy.deepcopy(fitted)
    validation["energy"][0][...] += 2.
    validation["raw_f"][0][...] *= 100
    metrics, arrays = evaluate(validation, fitted)
    for name in CONTINUOUS:
        np.testing.assert_array_equal(fitted["continuous"][name]["mean"], before["continuous"][name]["mean"])
    assert fitted["spectra"]["acetone"]["uniform_f"] == pytest.approx(.155)
    assert len(arrays) == 8 and len(metrics["solvents"]["acetone"]["regression_training_mean"]["energy"]["by_output"]) == 30
    np.testing.assert_allclose(fitted["shift_mean"], .1)
    assert metrics["state_index_solvent_shift"]["training_mean"]["pooled"]["mae"] < 1e-14
    assert len(GRID) == 256


def test_missing_training_energy_keeps_masks_and_complete_spectrum_counts():
    data = sample()
    data["energy"][0][0, 1, 0] = np.nan
    data["energy"][1][0, 1, 0] = False
    fitted = fit(data)
    assert fitted["continuous"]["energy"]["counts"][1, 0] == 3
    assert fitted["shift_counts"][0] == 3
    np.testing.assert_allclose(fitted["shift_mean"], .1)
    assert fitted["spectra"]["gasphase"]["complete_training_spectra"] == 4
    assert fitted["spectra"]["acetone"]["complete_training_spectra"] == 3
    np.testing.assert_allclose(fitted["spectra"]["acetone"]["training_average"],
                               spectrum(data["energy"][0][1:, 1], data["raw_f"][0][1:, 1]).mean(0))
    with pytest.raises(ValueError, match="Validation spectra"):
        evaluate(data, fitted)
