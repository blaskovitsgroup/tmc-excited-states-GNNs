import pytest
from revision.audit_xtb_training_cost import timing


def test_cost_includes_epochs_after_selected_checkpoint():
    result=timing(dict(best_epoch=0,history=[dict(epoch=0,seconds=10.1),dict(epoch=1,seconds=20.2)]))
    assert result["recorded_epoch_seconds"]==pytest.approx(30.3)
    assert result["recorded_seconds_through_best"]==10.1


@pytest.mark.parametrize("history",[[],[dict(epoch=1,seconds=2)],[dict(epoch=0,seconds=float('nan'))],[dict(epoch=0,seconds=-1)]])
def test_bad_timing_rejected(history):
    with pytest.raises(ValueError):timing(dict(best_epoch=0,history=history))
