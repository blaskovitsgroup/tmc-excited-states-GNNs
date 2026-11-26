import numpy as np
import pytest

from revision.descriptor_comparison_adapter import SHAPES
from revision.generalization_prediction_arrays import (
    bundle, neural_families, paired_regression_errors, scored_mask,
    support_from_counts, validate_family,
)


def prediction_fixture(kind="descriptor"):
    families, support = {}, {}
    for family, shape in SHAPES.items():
        value = np.ones((5, 3, 2, *shape))
        if family in ("ct", "band"):
            value /= shape[-1]
        support[family] = np.ones((2, shape[0]), bool)
        families[family] = {"ids": ["A", "B", "C"], "seeds": [1, 2, 3, 4, 5], "prediction": value}
    return families, support


def test_training_support_retains_solvent_semantics():
    counts = {family: np.ones((2, shape[0]), dtype=int) for family, shape in SHAPES.items()}
    counts["ct"][0, 0] = 0
    assert not support_from_counts(counts)["ct"][0, 0]
    assert support_from_counts(counts, shared_solvents=True)["ct"].all()
    counts["ct"][1, 0] = 0
    assert not support_from_counts(counts, shared_solvents=True)["ct"].any()


def test_descriptor_missing_is_not_zero_or_partial_ensemble():
    families, support = prediction_fixture()
    support["nto"][:, 1] = False
    families["nto"]["prediction"][..., 1] = np.nan
    out = bundle(families, ["A", "B", "C"], [1, 2, 3, 4, 5], support, "descriptor")
    assert np.isnan(out["families"]["nto"]["mean"][..., 1]).all()
    families["nto"]["prediction"][0, ..., 0] = np.nan
    with pytest.raises(ValueError, match="finite supported"):
        bundle(families, ["A", "B", "C"], [1, 2, 3, 4, 5], support, "descriptor")


def test_neural_unsupported_outputs_must_still_be_finite():
    p = np.ones((5, 3, 2, 2)) * .5
    support = np.zeros((2, 2), bool)
    validate_family(p, "nto", support, 3)
    p[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Every neural"):
        validate_family(p, "nto", support, 3)


def test_frozen_neural_bound_does_not_clip_descriptor_excursions():
    p = np.broadcast_to(np.arange(1, 31), (5, 3, 2, 30)).astype(float).copy()
    support = np.ones((2, 30), bool)
    with pytest.raises(ValueError, match="validity"):
        validate_family(p, "energy", support, 3, kind="neural")
    assert validate_family(p, "energy", support, 3, kind="descriptor").max() == 30
    p[..., 0] = -2
    assert validate_family(p, "energy", support, 3, kind="descriptor").min() == -2


def test_ct_axes_and_probability_validity():
    p = np.full((5, 3, 2, 1, 4), .25)
    support = np.ones((2, 1), bool)
    validate_family(p, "ct", support, 3)
    with pytest.raises(ValueError, match="axes"):
        validate_family(np.repeat(p, 30, axis=3), "ct", support, 3)
    p[0, 0, 0, 0, 0] = .3
    with pytest.raises(ValueError, match="sum"):
        validate_family(p, "ct", support, 3)


@pytest.mark.parametrize("family", ["logf", "peak_logf", "peak_logwidth", "nto"])
def test_constrained_output_bounds(family):
    p = np.full((5, 3, 2, *SHAPES[family]), -.1)
    with pytest.raises(ValueError, match="Negative"):
        validate_family(p, family, np.ones((2, SHAPES[family][0]), bool), 3)


def test_family_row_and_seed_order_are_not_inferred():
    families, support = prediction_fixture()
    families["energy"]["ids"] = ["C", "B", "A"]
    with pytest.raises(ValueError, match="order"):
        bundle(families, ["A", "B", "C"], [1, 2, 3, 4, 5], support, "descriptor")


def test_neural_mapping_retains_single_visible_ct_and_binary_band():
    arrays = {}
    for family, shape in SHAPES.items():
        if family == "ct":
            arrays["ct_probability"] = np.full((5, 3, 2, 4), .25)
        elif family == "band":
            arrays["band_probability"] = np.full((5, 3, 2, 3), .3)
        else:
            arrays[family + "_prediction"] = np.ones((5, 3, 2, *shape))
    result = neural_families(arrays)
    assert result["ct"].shape == (5, 3, 2, 1, 4)
    assert result["band"].shape == (5, 3, 2, 3, 2)
    np.testing.assert_allclose(result["band"][..., 0], .7)


def test_pairwise_mask_is_reference_and_training_support_only():
    y = np.ones((3, 2, 2))
    mask = np.ones_like(y, dtype=bool)
    mask[0, 0, 0] = False
    left, right = y + 2, y + 1
    ls, rs = np.ones((2, 2), bool), np.ones((2, 2), bool)
    rs[1, 1] = False
    result = paired_regression_errors(y, mask, left, right, ls, rs)
    np.testing.assert_array_equal(result["label_counts_by_solvent_output"], [[2, 3], [3, 0]])
    np.testing.assert_equal(result["molecule_delta_by_solvent"], 1)
    left[2, 0, 0] = np.nan
    with pytest.raises(ValueError, match="row exclusion"):
        paired_regression_errors(y, mask, left, right, ls, rs)


def test_empty_supported_set_remains_undefined():
    y = np.full((3, 2, 2), np.nan)
    mask = np.zeros_like(y, dtype=bool)
    support = np.zeros((2, 2), bool)
    result = paired_regression_errors(y, mask, y, y, support, support)
    assert not result["mask"].any() and np.isnan(result["molecule_delta_by_solvent"]).all()
    mask[0, 0, 0] = True
    with pytest.raises(ValueError, match="reference-valid"):
        scored_mask(y, mask, support)
