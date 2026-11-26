import pytest
from revision.summarize_topology_cost_20261021 import timing


def test_timing():
    result=timing([{'epoch':0,'seconds':2.1},{'epoch':1,'seconds':3.2}],0)
    assert result['total_epoch_seconds']==pytest.approx(5.3)
    assert result['seconds_through_selected_epoch']==2.1


@pytest.mark.parametrize('history,selected', [([],0),([{'epoch':1,'seconds':1}],0),
    ([{'epoch':0,'seconds':float('nan')}],0),([{'epoch':0,'seconds':1}],1)])
def test_invalid(history,selected):
    with pytest.raises(ValueError): timing(history,selected)
