import pytest
from revision.prepare_topology_outer_coverage_20261021 import checked_ids


def test_fixed_ids():
    ids = [f'ID{i}' for i in range(7424)]
    assert checked_ids({'eligible_test_ids':ids}, {'train':['TRAIN'], 'val':['VAL']}) == ids


@pytest.mark.parametrize('bad', ['duplicate','kadcoi','overlap'])
def test_reject_invalid_scope(bad):
    ids = [f'ID{i}' for i in range(7424)]
    if bad=='duplicate': ids[0]=ids[1]
    if bad=='kadcoi': ids[0]='KADCOI'
    split={'train':['ID0' if bad=='overlap' else 'TRAIN'], 'val':[]}
    with pytest.raises(ValueError): checked_ids({'eligible_test_ids':ids},split)
