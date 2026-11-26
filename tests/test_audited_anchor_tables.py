import pytest

from revision.build_audited_anchor_tables import check_pair


def test_pair_point_and_denominator():
    check_pair({'delta_mae': -0.05, 'ci95': [-0.06, -0.04], 'n_molecules': 3046}, 0.16, 0.21, 3046)


@pytest.mark.parametrize('score', [
    {'delta_mae': 0.05, 'ci95': [-0.06, 0.06], 'n_molecules': 3046},
    {'delta_mae': -0.05, 'ci95': [-0.06, -0.04], 'n_molecules': 7424},
    {'delta_mae': -0.05, 'ci95': [0.04, 0.06], 'n_molecules': 3046}])
def test_wrong_direction_denominator_or_interval_rejected(score):
    with pytest.raises(ValueError):
        check_pair(score, 0.16, 0.21, 3046)
