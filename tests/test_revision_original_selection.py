import pytest

from revision.audit_original_selection import replay


def test_min_delta_not_absolute_minimum():
    rows = [{"epoch": i, "val_joint_molecule_mae_eV": x} for i, x in enumerate([1., .9, .89995])]
    config = {"epochs": 3, "patience": 40, "min_delta": .0001}
    assert replay(rows, config, False) == (1, .9)


def test_eligibility_and_stop():
    rows = [{"epoch": i, "val_joint_molecule_mae_eV": x, "validation_output_valid": valid}
            for i, (x, valid) in enumerate([(1., True), (.5, False), (.4, False)])]
    config = {"epochs": 10, "patience": 2, "min_delta": .0001, "require_valid_checkpoint": True}
    assert replay(rows, config, True) == (0, 1.)
    with pytest.raises(ValueError, match="early-stop"):
        replay(rows + [{"epoch": 3, "val_joint_molecule_mae_eV": .3, "validation_output_valid": True}], config, True)


def test_incomplete_history_rejected():
    with pytest.raises(ValueError, match="stopping criterion"):
        replay([{"epoch": 0, "val_joint_molecule_mae_eV": 1.}],
               {"epochs": 300, "patience": 40, "min_delta": .0001}, False)
