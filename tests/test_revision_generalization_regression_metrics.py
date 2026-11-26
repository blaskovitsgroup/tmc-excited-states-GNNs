import json

import numpy as np
import pandas as pd
import pytest

from revision.generalization_regression_metrics import (
    cohort_groups, matrix_metrics, paired_interval, paired_regression,
    primary_contrasts, regression_metrics, scalar_metrics,
)
from tmqmg_es.provenance import object_sha256, sha256_file


def test_scalar_metrics_independent_values_and_undefined_r2():
    row = scalar_metrics([1, 3], [2, 1])
    assert row == {"n": 2, "mae": 1.5, "rmse": np.sqrt(2.5), "signed_error": -.5, "r2": -1.5}
    assert scalar_metrics([1], [2])["r2"] is None
    assert scalar_metrics([1, 1], [2, 2])["r2"] is None
    assert scalar_metrics([], [])["mae"] is None


def test_label_weighting_distinct_from_molecule_weighting():
    y = np.zeros((2, 3))
    p = np.array([[3., np.nan, np.nan], [0., 0., 0.]])
    mask = np.isfinite(p)
    result = matrix_metrics(y, p, mask)
    assert result["pooled"]["mae"] == .75
    assert result["molecule_weighted_mae"] == 1.5
    assert result["by_output"][0]["n"] == 2


def test_support_and_reference_missingness_are_separate():
    y = np.zeros((2, 2, 2))
    mask = np.ones_like(y, bool)
    mask[0, 0, 0] = False
    support = np.array([[True, False], [False, False]])
    p = np.full_like(y, np.nan)
    p[:, 0, 0] = [np.nan, 2]
    result = regression_metrics(y, mask, p, support)
    assert result["reference_counts"] == [[1, 2], [2, 2]]
    assert result["scored_counts"] == [[1, 0], [0, 0]]
    assert result["unsupported_reference_counts"] == [[0, 2], [2, 2]]
    assert result["solvents"]["acetone"]["pooled"]["mae"] is None
    p[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        regression_metrics(y, mask, p, support)


def test_cluster_bootstrap_matches_direct_resampling_and_is_molecule_weighted():
    delta = np.array([1., 2., 9.])
    groups = np.array(["A", "A", "B"])
    measured = paired_interval(delta, groups, seed=7, resamples=100)
    rng = np.random.default_rng(7)
    draws = []
    members = [delta[:2], delta[2:]]
    for _ in range(100):
        draws.append(np.concatenate([members[i] for i in rng.integers(0, 2, 2)]).mean())
    assert measured["delta_mae"] == 4.
    np.testing.assert_allclose(measured["ci95"], np.quantile(draws, [.025, .975]))
    assert measured["n_identity_geometry_groups"] == 2
    assert paired_interval(delta, ["A"] * 3)["ci95"] is None
    assert paired_interval([], [])["delta_mae"] is None


def test_paired_support_intersection_and_unchanged_direction():
    y = np.zeros((3, 2, 2))
    mask = np.ones_like(y, bool)
    l = np.full_like(y, 3.)
    r = np.full_like(y, 1.)
    ls = np.array([[True, False], [True, True]])
    rs = np.array([[True, True], [False, True]])
    l[:, 0, 1] = np.nan
    r[:, 1, 0] = np.nan
    result = paired_regression(y, mask, l, r, ls, rs, ["A", "A", "B"], resamples=30)
    assert result["paired_label_counts"] == [[3, 0], [0, 3]]
    for solvent in result["solvents"].values():
        assert solvent["delta_mae"] == 2 and solvent["ci95"] == [2, 2]
    r[0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="Nonfinite paired"):
        paired_regression(y, mask, l, r, ls, rs, ["A", "A", "B"])


def test_full_transitive_closure_includes_out_of_cohort_intermediates(tmp_path):
    identities = tmp_path / "outputs/phase1/splits/identity_groups.csv"
    identities.parent.mkdir(parents=True)
    pd.DataFrame({"id": ["A", "B", "C", "D"], "identity_group": ["A", "B", "C", "D"]}).to_csv(identities, index=False)
    overlap = tmp_path / "revision/results/all_geometry_overlap_components.json"
    overlap.parent.mkdir(parents=True)
    overlap.write_text(json.dumps({"all_distinct_id_links": [["A", "B"], ["B", "C"]]}))
    eligibility = tmp_path / "revision/protocol_test_eligibility.json"
    eligibility.write_text(json.dumps({"audit_file": str(overlap.relative_to(tmp_path)), "audit_sha256": sha256_file(overlap)}))
    plan = {"input_sha256": {str(p.relative_to(tmp_path)): sha256_file(p) for p in (identities, eligibility)}}
    cohort = {"ids": ["D", "C", "A"], "n": 3, "ids_sha256": object_sha256(["D", "C", "A"])}
    assert cohort_groups(tmp_path, plan, cohort).tolist() == ["D", "A", "A"]
    cohort["ids"].reverse()
    with pytest.raises(ValueError, match="Cohort"):
        cohort_groups(tmp_path, plan, cohort)
    overlap.write_text("{}")
    with pytest.raises(ValueError, match="Transitive geometry"):
        cohort_groups(tmp_path, plan, cohort)


def test_primary_contrasts_visible_region_and_s1_are_not_state_average():
    ids = ["A", "B", "C"]
    y = {"energy": np.zeros((3, 2, 30)), "peak_energy": np.zeros((3, 2, 3))}
    masks = {k: np.ones_like(v, bool) for k, v in y.items()}
    seeds = [2737188456, 1409281222, 2696188251, 3663425383, 451851728]
    left = {"ids": ids, "seeds": seeds.copy(), "families": {}}
    right = {"ids": ids.copy(), "seeds": seeds.copy(), "families": {}}
    for family, values in y.items():
        support = np.ones(values.shape[1:], bool)
        left["families"][family] = {"mean": np.ones_like(values), "support": support}
        right["families"][family] = {"mean": values.copy(), "support": support.copy()}
    left["families"]["energy"]["mean"][..., 0] = 4
    left["families"]["peak_energy"]["mean"][..., 1] = 7
    result = primary_contrasts(y, masks, left, right, ids, {"seed": 1, "resamples": 20})
    expected = {"S1_MAE_eV": 4., "visible_peak_energy_MAE_eV": 7., "E30_molecule_MAE_eV": 1.1}
    for metric, value in expected.items():
        assert result[metric]["solvents"]["gasphase"]["delta_mae"] == pytest.approx(value)
    left["seeds"] = right["seeds"] = seeds[:3]
    with pytest.raises(ValueError, match="all five"):
        primary_contrasts(y, masks, left, right, ids, {"seed": 1, "resamples": 20})
    left["seeds"] = right["seeds"] = seeds
    left["families"]["energy"]["mean"] = np.zeros((3, 2, 29))
    with pytest.raises(ValueError, match="axes changed"):
        primary_contrasts(y, masks, left, right, ids, {"seed": 1, "resamples": 20})
    right["ids"] = ids[::-1]
    with pytest.raises(ValueError, match="identical ordered"):
        primary_contrasts(y, masks, left, right, ids, {"seed": 1, "resamples": 20})


@pytest.mark.parametrize("delta,groups", [([np.nan], ["A"]), ([1.], [None]), ([1.], [""]), ([1.], [1]), ([1., 2.], ["A"])])
def test_invalid_pair_inputs_rejected(delta, groups):
    with pytest.raises(ValueError):
        paired_interval(delta, groups)
