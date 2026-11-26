import numpy as np
import pandas as pd
import pytest

from revision import generalization_outer_descriptors as module


def fixture():
    features = pd.DataFrame({"a": [1., np.nan], "b": [2., 3.]}, index=["A", "B"])
    available = pd.DataFrame({"tier_available": [True, False], "tier_unavailable": [False, True],
                              "common_complete": [True, False]}, index=["A", "B"])
    return features, available


def test_missing_values_preserved_and_rows_ordered():
    f, a = fixture()
    result, mask = module.validate_features(f, a, ["B", "A"], ["a", "b"])
    assert result.index.tolist() == mask.index.tolist() == ["B", "A"]
    assert np.isnan(result.loc["B", "a"])
    assert len(result) == 2


def test_available_geometry_retains_undefined_empty_angle_summary():
    f, a = fixture()
    f["geom_shell_angle_min"] = np.nan
    result, _ = module.validate_features(f, a, ["A", "B"], f.columns.tolist())
    assert result.geom_shell_angle_min.isna().all()


@pytest.mark.parametrize("case", ["columns", "missing", "extra", "duplicate", "infinity", "false_available", "numeric_mask", "complement", "common"])
def test_invalid_features_fail(case):
    f, a = fixture()
    if case == "columns": f = f[["b", "a"]]
    elif case == "missing": f = f.iloc[:1]
    elif case == "extra": f.loc["C"] = [1, 2]
    elif case == "duplicate": f.index = ["A", "A"]
    elif case == "infinity": f.loc["B", "a"] = np.inf
    elif case == "false_available": a.loc["B", ["tier_available", "tier_unavailable"]] = [True, False]
    elif case == "numeric_mask": a = a.astype(int)
    elif case == "complement": a.loc["A", "tier_unavailable"] = True
    else: a.loc["B", "common_complete"] = True
    with pytest.raises(ValueError):
        module.validate_features(f, a, ["A", "B"], ["a", "b"])


def test_denied_authorization_never_reads_features(tmp_path, monkeypatch):
    def deny(*args): raise ValueError("denied")
    def forbidden(*args, **kwargs): pytest.fail("Unauthorized feature read")
    monkeypatch.setattr(module, "load_outer_table", deny)
    monkeypatch.setattr(module.pd, "read_parquet", forbidden)
    with pytest.raises(ValueError, match="denied"):
        module.load_outer_descriptors(tmp_path, 0, None, "source", "manifest")
