import numpy as np
import pandas as pd
import pytest
import torch

from revision.cheap_topology_adapter import topology_data
from revision.cheap_topology_targets import attach_targets
from tmqmg_es import config as C


def target_row():
    row = {"id": "synthetic", "charge": 2, "n_atoms": 9}
    for solvent in C.SOLVENTS:
        for state in range(1, 31):
            row[f"E_{state}_{solvent}_eV"] = state / 10
            row[f"logf_{state}_{solvent}"] = state / 100
        for region in C.REGIONS:
            row[f"mask_peak_{region}_{solvent}"] = False
        row[f"transition_nature_vis_{solvent}"] = None
        row[f"mask_ct_{solvent}"] = False
        row[f"mask_nto_{solvent}"] = False
    return pd.Series(row)


def test_target_shapes_and_missing_masks_leave_inputs_unchanged():
    graph = topology_data("synthetic", "N->[Cu+2]<-N", 2)
    result = attach_targets(graph, target_row())
    assert "E" not in graph
    assert result.E.shape == result.logf.shape == (1, 2, 30)
    torch.testing.assert_close(result.E[0, 0], torch.arange(1, 31) / 10)
    assert result.ct.shape == (1, 2)
    assert (result.ct == -1).all()
    assert not result.ct_mask.any() and not result.nto_mask.any()
    assert not result.peak_mask.any()
    assert result.mfrac.shape == (1, 2, 2)
    assert torch.isnan(result.mfrac).all()
    assert torch.isnan(result.peak_E).all()
    torch.testing.assert_close(graph.nq_x, result.nq_x)
    assert "pos" not in result and "z" not in result


def test_visible_targets_keep_original_encodings():
    row = target_row()
    for solvent in C.SOLVENTS:
        row[f"transition_nature_vis_{solvent}"] = C.CT_CLASSES[0]
        row[f"mask_ct_{solvent}"] = True
        row[f"mask_nto_{solvent}"] = True
        row[f"M_frac_occ_{solvent}"] = .2
        row[f"M_frac_virt_{solvent}"] = .3
        row[f"mask_peak_vis_{solvent}"] = True
        row[f"f_max_vis_{solvent}"] = .5
    result = attach_targets(topology_data("synthetic", "N->[Cu+2]<-N", 2), row)
    assert (result.ct == 0).all() and result.ct_mask.all()
    assert result.nto_mask.all()
    torch.testing.assert_close(result.mfrac[0, 0], torch.tensor([.2, .3]))
    assert result.peak_f[0, 0, C.REGIONS.index("vis")].item() == pytest.approx(np.log1p(.5))


@pytest.mark.parametrize("key,value", [("id", "other"), ("charge", 1), ("n_atoms", 8)])
def test_identity_mismatches_fail(key, value):
    row = target_row()
    row[key] = value
    with pytest.raises(ValueError):
        attach_targets(topology_data("synthetic", "N->[Cu+2]<-N", 2), row)


def test_cannot_overwrite_supervision():
    result = attach_targets(topology_data("synthetic", "N->[Cu+2]<-N", 2), target_row())
    with pytest.raises(ValueError, match="already attached"):
        attach_targets(result, target_row())
