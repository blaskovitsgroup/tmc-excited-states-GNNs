import copy
import pytest
from revision.build_audited_learning_tables import check_row, check_contrast


def row():
    return dict(n=7424, visible_n=3046, solvent='acetone', train_n=784,
                actual_fraction=784/59417, ids_sha256='same', all30=.3, s1=.4, visible=.5)


def test_row():
    check_row(row())


@pytest.mark.parametrize('key,value', [('n',7425),('visible_n',7424),('all30',float('nan')),('actual_fraction',.01)])
def test_invalid_row(key,value):
    r=row(); r[key]=value
    with pytest.raises(ValueError): check_row(r)


def test_negative_contrast_retained():
    left,right=row(),row(); left['all30']=.2
    check_contrast(dict(n_molecules=7424,delta_mae=-.1,ci95=[-.12,-.08]),left,right,'all30')


@pytest.mark.parametrize('change', ['cohort','count','delta'])
def test_contrast_rejects_mismatch(change):
    left,right=row(),row()
    score=dict(n_molecules=7424,delta_mae=0,ci95=[-.01,.01])
    if change=='cohort': right['ids_sha256']='other'
    if change=='count': score['n_molecules']=7425
    if change=='delta': score['delta_mae']=.1
    with pytest.raises(ValueError): check_contrast(score,left,right,'all30')
