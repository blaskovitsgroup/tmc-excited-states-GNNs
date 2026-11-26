from copy import deepcopy

import pytest

from revision.richer_ensembles import check_members


def fixture():
    choice = dict(tier="geometry", solvent_mode="separate", family="energy",
                  setting="original_fixed", parameters={"max_depth": 6}, seed=1)
    return choice, [{**choice, "seed": s} for s in range(1, 6)]


def test_all_fixed_members():
    choice, rows = fixture()
    check_members(rows, [1, 2, 3, 4, 5], choice)


@pytest.mark.parametrize("mutation", ["missing", "reordered", "seed", "setting", "family", "parameters"])
def test_changed_members_rejected(mutation):
    choice, rows = fixture()
    rows = deepcopy(rows)
    if mutation == "missing":
        rows.pop()
    elif mutation == "reordered":
        rows.reverse()
    else:
        rows[0][mutation] = "changed"
    with pytest.raises(ValueError):
        check_members(rows, [1, 2, 3, 4, 5], choice)
