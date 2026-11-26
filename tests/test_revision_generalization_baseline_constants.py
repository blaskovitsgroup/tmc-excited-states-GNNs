import copy

import numpy as np
import pytest

from revision.generalization_baseline_constants import independent_constants
from revision.trivial_baselines import fit


def training_data():
    rng=np.random.default_rng(19)
    data={}
    for family,width in (("energy",30),("logf",30),("peak_energy",3),("peak_logf",3),("peak_logwidth",3),("nto",2)):
        y=rng.uniform(.1,2,(7,2,width));data[family]=(y,np.ones_like(y,bool))
    data["raw_f"]=(np.expm1(data["logf"][0]),data["logf"][1].copy())
    data["energy"][0][0,1,0]=np.nan;data["energy"][1][0,1,0]=False
    band=np.ones((7,2,3));band[0,:,1]=0
    ct=np.zeros((7,2,1));cm=np.ones_like(ct,bool);cm[0]=False;ct[0]=np.nan
    cm[:,1]=False;ct[:,1]=np.nan
    data["ct"]=(ct,cm);data["band"]=(band,np.ones_like(band,bool))
    data["nto"][0][:,1,0]=np.nan;data["nto"][1][:,1,0]=False
    return data


def test_independent_constants_missing_labels_and_absent_classes():
    data=training_data();fitted=fit(data)
    checks=independent_constants(data,fitted)
    assert all(checks.values())
    assert fitted["classification"]["acetone"]["ct_majority"] is None
    assert fitted["spectra"]["acetone"]["complete_training_spectra"]==6
    assert np.isnan(fitted["continuous"]["nto"]["mean"][1,0])
    assert fitted["shift_counts"][0]==6


@pytest.mark.parametrize("field",["continuous","classification","spectra","shift"])
def test_independent_constants_detect_changed_values(field):
    data=training_data();fitted=copy.deepcopy(fit(data))
    if field=="continuous":fitted[field]["energy"]["mean"][0,0]+=.1
    elif field=="classification":fitted[field]["gasphase"]["ct_majority"]=2
    elif field=="spectra":fitted[field]["gasphase"]["training_average"][4]+=.1
    else:fitted["shift_mean"][4]+=.1
    with pytest.raises((ValueError,AssertionError)):
        independent_constants(data,fitted)
