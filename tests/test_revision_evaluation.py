import json

import numpy as np
import pytest

from revision.evaluation import end_to_end_ct, finite_json, state_metrics


def test_state_metrics_preserve_all_thirty_states():
    truth = np.arange(90, dtype=float).reshape(3, 30)
    metrics = state_metrics(truth, truth + 0.2)
    assert len(metrics) == 30
    assert [m["state"] for m in metrics] == list(range(1, 31))
    for row in metrics:
        assert row["n"] == 3
        assert row["mae"] == pytest.approx(0.2)
        assert row["signed_error"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        state_metrics(truth[:, :29], truth[:, :29])


def test_end_to_end_ct_counts_missed_and_false_visible_bands():
    arrays = {
        "ct_mask": np.array([[True], [False], [False], [True]]),
        "ct_target": np.array([[1], [-1], [-1], [2]]),
        "band_target": np.array([[[1, 1, 0]], [[1, 0, 0]], [[1, 1, 0]], [[1, 1, 0]]]),
        "band_probability": np.array([[[[1, 0.2, 0]], [[1, 0.8, 0]], [[1, 0.7, 0]], [[1, 0.8, 0]]]]),
        "ct_probability": np.array([[[[0, 1, 0, 0]], [[0, 1, 0, 0]], [[0, 1, 0, 0]], [[0, 0, 1, 0]]]]),
    }
    result = end_to_end_ct(arrays, 0)
    assert result["n"] == 3
    assert result["excluded_visible_missing_ct"] == 1
    assert result["accuracy"] == pytest.approx(1 / 3)
    assert result["confusion_matrix"][1, 4] == 1
    assert result["confusion_matrix"][4, 1] == 1
    assert result["confusion_matrix"][2, 2] == 1
    arrays["ct_mask"][1, 0] = True
    with pytest.raises(ValueError):
        end_to_end_ct(arrays, 0)


def test_json_has_no_nonstandard_nan():
    result = finite_json({"a": np.array([np.nan, 1]), "b": np.bool_(True)})
    assert json.loads(json.dumps(result, allow_nan=False)) == {"a": [None, 1.0], "b": True}
