import numpy as np
import pytest

from revision.descriptor_comparison_adapter import SHAPES, adapt_predictions


def fixture():
    ids, seeds = ["A", "B"], [1, 2, 3, 4, 5]
    families = {}
    for family, tail in SHAPES.items():
        x = np.ones((5, 2, 2, *tail))
        if family in ("ct", "band"):
            x /= tail[-1]
        families[family] = {"ids": ids.copy(), "seeds": seeds.copy(), "prediction": x}
    return families, ids, seeds


def test_axes_and_no_mutation():
    families, ids, seeds = fixture()
    families["band"]["prediction"][..., 0] = .2
    families["band"]["prediction"][..., 1] = .8
    result = adapt_predictions(families, ids, seeds)
    assert result["ct_probability"].shape == (5, 2, 2, 4)
    assert result["energy_prediction"].shape == (5, 2, 2, 30)
    assert result["nto_prediction"].shape == (5, 2, 2, 2)
    np.testing.assert_array_equal(result["band_probability"], .8)
    result["energy_prediction"][:] = 0
    assert np.all(families["energy"]["prediction"] == 1)


@pytest.mark.parametrize("change", ["ids", "seeds", "missing", "states", "nan", "probability"])
def test_reject_corruption(change):
    families, ids, seeds = fixture()
    if change == "ids":
        families["nto"]["ids"].reverse()
    elif change == "seeds":
        families["energy"]["seeds"].reverse()
    elif change == "missing":
        del families["logf"]
    elif change == "states":
        families["energy"]["prediction"] = np.ones((5, 2, 2, 29))
    elif change == "nan":
        families["peak_energy"]["prediction"][0, 0, 0, 0] = np.nan
    else:
        families["ct"]["prediction"] *= 2
    with pytest.raises(ValueError):
        adapt_predictions(families, ids, seeds)


def test_descriptor_metadata_without_neural_epochs():
    from revision.richer_comparison_inputs import member_summary
    families, ids, seeds = fixture()
    arrays = adapt_predictions(families, ids, seeds)
    validation = {"energy": (np.zeros((2, 2, 30)), np.ones((2, 2, 30), bool))}
    manifest = {"kind": "richer_descriptor", "members": [
        {"seed": seed, "families": {"energy": {"setting": "fixed"}}} for seed in seeds]}
    rows = member_summary(arrays, validation, seeds, manifest)
    assert len(rows) == 5
    assert all("best_epoch" not in row and "descriptor_families" in row for row in rows)
    manifest["members"].reverse()
    with pytest.raises(ValueError):
        member_summary(arrays, validation, seeds, manifest)


def test_shared_comparison_default_unchanged():
    import inspect
    from revision import readout_comparison, audit_readout_comparison
    from revision.xtb_training_comparison import member_records
    for module in (readout_comparison, audit_readout_comparison):
        assert inspect.signature(module.main).parameters["member_summary"].default is member_records
