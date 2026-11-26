import numpy as np
import pytest
from revision.compare_stda_states_20261021 import scores

def test_small_positive_energy_retained():
    p=np.ones((60,30)); y=p.copy(); p[0,0]=.0017
    result=scores(p,y)
    assert result['n_molecules']==60 and result['n_labels']==1800
    assert result['S1_mae']==pytest.approx(.9983/60)
    assert result['all30_mae']==pytest.approx(.9983/1800)

@pytest.mark.parametrize('kind',['shape','nan_pred','nan_target'])
def test_no_silent_dropping(kind):
    p=np.ones((60,30)); y=p.copy()
    if kind=='shape': p=p[:,:29]
    if kind=='nan_pred': p[0,0]=np.nan
    if kind=='nan_target': y[0,0]=np.nan
    with pytest.raises(ValueError): scores(p,y)
