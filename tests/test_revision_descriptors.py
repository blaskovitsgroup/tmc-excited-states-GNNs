import numpy as np
import pandas as pd
import pytest

from revision.descriptor_baselines import GROUND_SCALARS, feature_frame, selection_score, shared_inputs, target_arrays
from tmqmg_es import config as C
from revision.audit_descriptors import independent_score
from revision.freeze_descriptors import choose
from revision.descriptor_final import task_map


def test_descriptor_tiers_exclude_targets_and_encode_metal():
    parent = pd.DataFrame({name: [1., np.nan] for name in GROUND_SCALARS})
    parent["metal_center"] = ["Fe", "Zr"]
    parent["E_1_acetone_eV"] = [999., -999.]
    for tier, n in [("nine", 9), ("nine_metal", 39), ("all_gs_metal", 54)]:
        x = feature_frame(parent, tier)
        assert x.shape == (2, n)
        assert "E_1_acetone_eV" not in x
        if tier != "nine":
            assert x.loc[0, "metal_Fe"] == 1
            assert x.loc[1, "metal_Fe"] == 0
            assert x.filter(like="metal_").sum(axis=1).tolist() == [1, 1]


def test_shared_solvent_rows_are_paired_with_their_targets():
    x = np.array([[10, 20], [30, 40]])
    y = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    mask = np.ones_like(y, dtype=bool)
    mask[1, 0, 1] = False
    xx, yy, mm = shared_inputs(x, y, mask, 1)
    assert xx.tolist() == [[10, 20, 0], [10, 20, 1], [30, 40, 0], [30, 40, 1]]
    assert yy.tolist() == [2, 4, 6, 8]
    assert mm.tolist() == [True, True, False, True]


def test_state_targets_cover_both_solvents_and_thirty_states():
    table = pd.DataFrame({f"E_{i}_{s}_eV": [i + e, np.nan] for e, s in enumerate(C.SOLVENTS) for i in range(1, 31)})
    y, mask = target_arrays(table, "energy")
    assert y.shape == (2, 2, 30)
    assert y[0, 0].tolist() == list(range(1, 31))
    assert y[0, 1].tolist() == list(range(2, 32))
    assert mask[0].all() and not mask[1].any()


def test_undefined_ct_and_nto_are_not_zero_labels():
    values = {}
    for s in C.SOLVENTS:
        values.update({f"transition_nature_vis_{s}": ["ddT", "none"], f"mask_ct_{s}": [True, False],
                       f"M_frac_occ_{s}": [.7, .9], f"M_frac_virt_{s}": [.8, .6], f"mask_nto_{s}": [True, False]})
    table = pd.DataFrame(values)
    ct, cm = target_arrays(table, "ct")
    nto, nm = target_arrays(table, "nto")
    assert ct[0, 0, 0] == 0 and cm[0].all()
    assert np.isnan(ct[1]).all() and not cm[1].any()
    assert nto.shape == (2, 2, 2) and not nm[1].any()


def test_band_half_probability_threshold_and_masked_regression():
    y = np.ones((2, 2, 3))
    p = np.full((*y.shape, 2), .5)
    score, _, _ = selection_score(y, np.ones_like(y, bool), p, "band")
    assert score == -1
    y = np.array([[[1., np.nan]], [[2., 4.]]])
    p = np.array([[[2., 999.]], [[3., 6.]]])
    score, _, _ = selection_score(y, np.isfinite(y), p, "nto")
    assert score == pytest.approx(4 / 3)


@pytest.mark.parametrize("family,width,classes", [("energy", 30, None), ("ct", 1, 4), ("band", 3, 2)])
def test_independent_audit_score(family, width, classes):
    rng = np.random.default_rng(33)
    y = rng.integers(0, classes, (20, 2, width)) if classes else rng.normal(size=(20, 2, width))
    mask = rng.random(y.shape) > .2
    prediction = rng.random((*y.shape, classes)) if classes else rng.normal(size=y.shape)
    if classes:
        prediction /= prediction.sum(-1, keepdims=True)
    assert independent_score(y, mask, prediction, family) == pytest.approx(selection_score(y, mask, prediction, family)[0])


def test_frozen_selection_uses_protocol_tolerance_and_complexity():
    candidates = [
        {"setting": "a", "score": .1, "total_fitted_trees": 200, "parameters": {"max_depth": 6}},
        {"setting": "b", "score": .1000005, "total_fitted_trees": 100, "parameters": {"max_depth": 8}},
        {"setting": "c", "score": .100002, "total_fitted_trees": 1, "parameters": {"max_depth": 1}},
    ]
    assert choose(candidates, ["a", "b", "c"])["setting"] == "b"
    candidates[1]["total_fitted_trees"] = 200
    assert choose(candidates, ["a", "b", "c"])["setting"] == "a"
    with pytest.raises(ValueError, match="complete"):
        choose(candidates[:2], ["a", "b", "c"])
    candidates[1]["score"] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        choose(candidates, ["a", "b", "c"])


def test_final_tasks_reuse_tuning_seed_and_keep_exact_remaining_seeds():
    p = {"final_seeds": [1, 2, 3, 4, 5], "tuning_seed": 1,
         "initial_tiers": ["nine", "nine_metal", "all_gs_metal"], "solvent_modes": ["separate", "shared_flag"]}
    tasks = task_map(p)
    assert len(tasks) == len(set(tasks)) == 24
    assert {seed for _, _, seed in tasks} == {2, 3, 4, 5}
    with pytest.raises(ValueError, match="four remaining"):
        task_map({**p, "final_seeds": [1, 2, 3, 4, 4]})
