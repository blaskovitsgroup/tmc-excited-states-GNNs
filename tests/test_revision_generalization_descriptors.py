import json

import numpy as np
import pytest
import xgboost as xgb

from revision.audit_generalization_descriptors import check_targets, independent_metrics
from revision.generalization_descriptors import (
    LOGLOSS_EPSILON, expanded_probabilities, fit_output, fixed_class_logloss,
    postprocess, replay_output, supported_score,
)


SETTING = dict(name="test", n_estimators=4, early_stopping_rounds=2,
               max_depth=2, learning_rate=.05, subsample=.8, colsample_bytree=.8)


def sample(classes):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 4)).astype(np.float32)
    x[0, 0] = np.nan
    y = np.resize(np.array(classes, dtype=float), 80)
    return x, y, np.ones(80, dtype=bool)


@pytest.mark.parametrize("classes", [[0], [3], [0, 2], [1, 3], [0, 1, 3], [0, 1, 2, 3]])
def test_ct_fixed_class_order_and_saved_replay(tmp_path, classes):
    train = sample(classes)
    validation = sample([0, 1, 2, 3])
    prediction, record = fit_output(*train, *validation, "ct", SETTING, 2737188456, 1, tmp_path / "model")
    assert prediction.shape == (80, 4)
    np.testing.assert_allclose(prediction.sum(1), 1, atol=2e-6)
    np.testing.assert_array_equal(prediction[:, sorted(set(range(4)) - set(classes))], 0)
    np.testing.assert_allclose(replay_output(tmp_path, record, validation[0]), prediction, atol=0, rtol=0)
    assert record["validation_class_counts"] == [20, 20, 20, 20]
    assert record["n_validation"] == 80
    assert record["observed_classes"] == classes
    assert record["available"]
    if len(classes) in (2, 3):
        assert record["engine"] == "mapped_class_booster"
        assert len(record["evaluation_history"]["validation_0"]["fixed_class_logloss"]) == record["fitted_rounds"]


def test_metric_keeps_unseen_validation_labels():
    raw = np.array([.8, .3, .6])
    validation = xgb.DMatrix(np.zeros((3, 1)), label=[1, 2, 3])
    name, value = fixed_class_logloss(raw, validation, [1, 3], 4)
    assert name == "fixed_class_logloss"
    assert value == pytest.approx(-np.mean(np.log([.2, LOGLOSS_EPSILON, .6])))


@pytest.mark.parametrize("family,classes", [("band", [1]), ("band", [0, 1]), ("energy", [.1, .7])])
def test_no_validation_labels_uses_full_budget(tmp_path, family, classes):
    train = sample(classes)
    x, y, m = sample([np.nan])
    m[:] = False
    prediction, record = fit_output(*train, x, y, m, family, SETTING, 41, 1, tmp_path / "model")
    assert record["n_validation"] == 0
    assert not record["validation_score_available"]
    assert record["effective_early_stopping_rounds"] is None
    assert record["fitted_rounds"] == (0 if len(classes) == 1 else 4)
    assert np.isfinite(prediction).all()


@pytest.mark.parametrize("family", ["energy", "ct", "band", "nto"])
def test_no_training_labels_unavailable_not_zero(tmp_path, family):
    x, y, m = sample([np.nan])
    m[:] = False
    validation = sample([0, 1])
    prediction, record = fit_output(x, y, m, *validation, family, SETTING, 41, 1, tmp_path / "model")
    assert np.isnan(prediction).all()
    assert not record["available"]
    assert record["fitted_rounds"] == 0
    assert json.loads((tmp_path / "model.json").read_text())["kind"] == "unavailable"


def test_no_validation_class_overlap_still_trains(tmp_path):
    prediction, record = fit_output(*sample([1, 3]), *sample([0, 2]), "ct", SETTING, 41, 1, tmp_path / "model")
    assert record["n_validation"] == 80
    np.testing.assert_array_equal(prediction[:, [0, 2]], 0)
    assert record["best_iteration"] == 0


@pytest.mark.parametrize("family", ["energy", "logf", "band", "ct", "nto"])
def test_support_coverage_and_independent_score(family):
    y = np.zeros((2, 2, 2))
    mask = np.ones(y.shape, bool)
    support = np.array([True, False])
    classes = 4 if family == "ct" else 2 if family == "band" else 0
    p = np.full((*y.shape, classes) if classes else y.shape, np.nan)
    if classes:
        p[:, :, 0] = 0
        p[:, :, 0, 0] = 1
    else:
        p[:, :, 0] = .1
    score = supported_score(y, mask, p, family, support)
    independent, outputs, n = independent_metrics(y, mask, p, family, support)
    assert score["selection_score"] == pytest.approx(independent)
    assert score["per_output_metric"] == outputs
    assert score["eligible_validation_labels"] == 8
    assert score["scored_validation_labels"] == n == 4
    assert outputs[1] is None
    mask[:] = False
    assert supported_score(y, mask, p, family, support)["no_validation_selection_possible"]
    assert supported_score(y, mask, p, family, support)["selection_score"] is None


@pytest.mark.parametrize("family", ["logf", "peak_logf", "peak_logwidth", "nto", "energy", "peak_energy"])
def test_postprocessing(family):
    values = np.array([-.1, .3, 1.2])
    expected = np.clip(values, 0, 1) if family == "nto" else np.maximum(values, 0) if "log" in family else values
    np.testing.assert_array_equal(postprocess(values, family), expected)


def test_regression_full_support_matches_original_sklearn_path(tmp_path):
    train = sample([.1, .4, .9])
    validation = sample([.2, .5, 1.])
    value, record = fit_output(*train, *validation, "energy", SETTING, 41, 1, tmp_path / "model")
    setting = {k: v for k, v in SETTING.items() if k != "name"}
    model = xgb.XGBRegressor(objective="reg:squarederror", eval_metric="mae", random_state=41,
                             n_jobs=1, tree_method="hist", **setting)
    model.fit(train[0], train[1], eval_set=[validation[:2]], verbose=False)
    np.testing.assert_array_equal(value, model.predict(validation[0]))
    np.testing.assert_array_equal(value, replay_output(tmp_path, record, validation[0]))


def test_masked_labels_never_used_and_no_overwrite(tmp_path):
    x, y, mask = sample([0, 1])
    mask[0] = False
    y[0] = 99
    validation = sample([0, 1])
    _, record = fit_output(x, y, mask, *validation, "band", SETTING, 41, 1, tmp_path / "model")
    assert record["train_class_counts"] == [39, 40]
    with pytest.raises(RuntimeError, match="overwrite"):
        fit_output(x, y, mask, *validation, "band", SETTING, 41, 1, tmp_path / "model")
    mask[:] = True
    with pytest.raises(ValueError, match="class label"):
        fit_output(x, y, mask, *validation, "band", SETTING, 41, 1, tmp_path / "other")


def test_corrupt_estimator_refused(tmp_path):
    values, record = fit_output(*sample([1]), *sample([0, 1]), "band", SETTING, 41, 1, tmp_path / "model")
    assert values.shape == (80, 2)
    record["model_sha256"] = "changed"
    with pytest.raises(ValueError, match="Changed"):
        replay_output(tmp_path, record, sample([0])[0])


def test_invalid_probabilities_rejected():
    with pytest.raises(ValueError, match="probabilities"):
        expanded_probabilities(np.array([1.2]), [0, 2], 4)


def test_log_rounding_requires_independent_decimal_agreement():
    raw = np.array([1., np.nan])
    expected = np.log1p(raw)
    native = expected.copy()
    native[0] = np.nextafter(expected[0], np.inf)
    report = check_targets(native, expected, "peak_logf", raw)
    assert report["rounding_differences"] == 1
    assert report["max_native_ulps_from_decimal"] <= 1
    with pytest.raises(ValueError, match="must match exactly"):
        check_targets(native, expected, "peak_logf", raw, native=True)
    with pytest.raises(ValueError, match="must match exactly"):
        check_targets(native, expected, "energy", raw)
    native[0] = np.nextafter(native[0], np.inf)
    with pytest.raises(ValueError, match="one ULP"):
        check_targets(native, expected, "peak_logf", raw)


def test_target_missingness_and_dtype_cannot_change():
    target = np.array([.5, np.nan])
    assert check_targets(target, target, "energy")["bitwise_equal"]
    with pytest.raises(ValueError, match="dtype"):
        check_targets(target.astype(np.float32), target, "energy")
    with pytest.raises(AssertionError):
        check_targets(np.array([.5, 0.]), target, "energy")
