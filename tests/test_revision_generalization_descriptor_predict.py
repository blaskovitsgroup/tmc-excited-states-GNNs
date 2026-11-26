from pathlib import Path

import numpy as np
import pytest

from revision import generalization_descriptor_predict as module


def report_fixture(family="ct", available=True):
    fit = {"engine": "constant_class" if available else "unavailable", "output": 1,
           "model_file": "output_1_shared.json", "model_sha256": "hash",
           "nclasses": 4, "available": available}
    report = {"seed": 123, "family": family, "feature_names": ["x", "solvent_flag"], "fits": [fit]}
    member = {"seed": 123, "model_sha256": {"output_1_shared.json": "hash"}}
    return report, member


def test_solvent_flag_layout_and_nan_features():
    actual = module.shared_feature_matrix([[1, np.nan], [2, 3]], ["x", "y"], ["x", "y", "solvent_flag"])
    np.testing.assert_equal(actual, [[1, np.nan, 0], [1, np.nan, 1], [2, 3, 0], [2, 3, 1]])
    with pytest.raises(ValueError, match="Feature"):
        module.shared_feature_matrix([[1, 2]], ["y", "x"], ["x", "y", "solvent_flag"])
    with pytest.raises(ValueError, match="Feature"):
        module.shared_feature_matrix([[np.inf]], ["x"], ["x", "solvent_flag"])


def test_constant_class_and_unavailable_sentinels(monkeypatch):
    report, member = report_fixture()
    def fake(folder, fit, matrix):
        p = np.zeros((len(matrix), 4))
        p[:, 2] = 1
        return p if fit["available"] else np.full_like(p, np.nan)
    monkeypatch.setattr(module, "replay_output", fake)
    pred, support = module.predict_family(Path("."), report, [[1], [2]], ["x"], member)
    assert pred.shape == (2, 2, 1, 4) and support.all()
    assert (pred.argmax(-1) == 2).all()
    report["fits"][0]["available"] = False
    report["fits"][0]["engine"] = "unavailable"
    pred, support = module.predict_family(Path("."), report, [[1], [2]], ["x"], member)
    assert np.isnan(pred).all() and not support.any()


@pytest.mark.parametrize("mutation", ["seed", "hash", "output", "nclasses"])
def test_membership_and_layout_rejected_before_replay(monkeypatch, mutation):
    report, member = report_fixture()
    if mutation == "seed":
        report["seed"] = 321
    else:
        key = {"hash": "model_sha256", "output": "output", "nclasses": "nclasses"}[mutation]
        report["fits"][0][key] = "changed"
    def forbidden(*args):
        raise AssertionError("Invalid metadata reached estimator replay")
    monkeypatch.setattr(module, "replay_output", forbidden)
    with pytest.raises(ValueError):
        module.predict_family(Path("."), report, [[1]], ["x"], member)


def test_full_anchor_selected_output_mapping(monkeypatch):
    report = {"seed": 123, "family": "band", "feature_names": ["x", "solvent_flag"],
              "solvent_mode": "shared_flag", "fits": [
                  {"output": f"output_{i}_shared", "model_sha256": str(i), "n_train": 3} for i in range(1, 4)]}
    member = {"seed": 123, "model_sha256": {f"output_{i}_shared.ubj": str(i) for i in range(1, 4)}}
    calls = []
    def fake(folder, fit, family, features):
        calls.append(fit["output"])
        p = features[:, -1] * .8 + .1
        return np.column_stack([1 - p, p])
    monkeypatch.setattr(module, "full_anchor_output", fake)
    pred, support = module.predict_family(Path("."), report, [[1], [2]], ["x"], member)
    assert len(calls) == 3 and support.all()
    np.testing.assert_allclose(pred[:, 0, :, 1], .1)
    np.testing.assert_allclose(pred[:, 1, :, 1], .9)
