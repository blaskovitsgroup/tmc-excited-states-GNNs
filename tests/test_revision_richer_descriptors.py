import json

import numpy as np
import pandas as pd
import pytest

from revision.richer_descriptors import (EXTRA_SCALARS, assemble_features, availability,
                                         load_protocol, subset_scores, task_map)
from tmqmg_es import config as C


@pytest.fixture
def sources():
    protocol = load_protocol(C.REPO_ROOT)
    summary = json.loads((C.REPO_ROOT / "revision/data/structural_features/summary.json").read_text())
    blocks = summary["blocks"]
    columns = [n for names in blocks.values() for n in names]
    structural = pd.DataFrame(1., index=["a", "b", "c"], columns=columns, dtype=np.float32)
    parent = pd.DataFrame(2., index=structural.index, columns=EXTRA_SCALARS)
    parent["E_1_acetone_eV"] = 1234567.
    preparation = pd.DataFrame("available", index=structural.index, columns=[f"{b}_status" for b in blocks])
    return protocol, blocks, structural, parent, preparation


def test_five_nested_tiers_have_exact_dimensions_and_no_targets(sources):
    protocol, blocks, structural, parent, _ = sources
    previous = []
    for tier in protocol["tiers"]:
        frame = assemble_features(structural, blocks, parent, tier)
        assert frame.shape == (3, tier["n_molecular_features"])
        assert frame.columns[:len(previous)].tolist() == previous
        assert not any("E_1_acetone" in n for n in frame)
        assert all(dt == np.float32 for dt in frame.dtypes)
        previous = frame.columns.tolist()
    assert len(EXTRA_SCALARS) == 20
    assert not any(n in EXTRA_SCALARS for n in ("charge", "molecular_mass", "n_atoms", "n_electrons"))


def test_unavailable_blocks_stay_nan_not_zero_and_rows_not_dropped(sources):
    protocol, blocks, structural, parent, _ = sources
    structural.loc["b", blocks["smiles_morgan"]] = np.nan
    frame = assemble_features(structural, blocks, parent, protocol["tiers"][-1])
    assert frame.index.tolist() == ["a", "b", "c"]
    assert frame.loc["b", blocks["smiles_morgan"]].isna().all()
    assert frame.loc["b", blocks["geometry"]].notna().all()


def test_common_complete_cohort_is_identical_across_tiers(sources):
    protocol, blocks, _, parent, preparation = sources
    preparation.loc["b", "smiles_morgan_status"] = "missing"
    parent.loc["c", EXTRA_SCALARS[0]] = np.nan
    for tier in protocol["tiers"]:
        groups = availability(preparation, parent, tier, blocks)
        assert groups.common_complete.tolist() == [True, False, False]
        assert (groups.tier_available != groups.tier_unavailable).all()
        if tier["name"] == "geometry":
            assert groups.tier_available.all()
        if tier["name"] == "structure_nbo_gs":
            assert groups.tier_available.tolist() == [True, False, False]


def test_richer_features_reject_misordered_rows_duplicate_columns_and_inf(sources):
    protocol, blocks, structural, parent, _ = sources
    tier = protocol["tiers"][0]
    with pytest.raises(ValueError, match="source row order"):
        assemble_features(structural, blocks, parent.iloc[::-1], tier)
    with pytest.raises(ValueError, match="Duplicate feature"):
        assemble_features(structural, blocks, parent, {**tier, "blocks": ["geometry", "geometry"]})
    structural.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="dimensions/values"):
        assemble_features(structural, blocks, parent, tier)


def test_richer_search_is_bounded_and_smoke_not_candidate(sources):
    protocol, *_ = sources
    tasks = task_map(protocol)
    assert len(tasks) == len(set(tasks)) == 40
    assert task_map(protocol, True) == [("structure_nbo_gs", m, "original_fixed") for m in protocol["solvent_modes"]]
    assert protocol["final_seeds"] == [2737188456, 1409281222, 2696188251, 3663425383, 451851728]
    assert protocol["families"] == ["energy", "logf", "band", "peak_energy", "peak_logf", "peak_logwidth", "ct", "nto"]
    assert not protocol["test_inference_authorized"]


def test_coverage_subsets_respect_target_masks_and_empty_groups():
    y = np.ones((3, 2, 2))
    p = y.copy()
    p[0] += .1
    p[1] += .3
    p[2] += 100.
    mask = np.ones_like(y, dtype=bool)
    mask[2] = False
    groups = pd.DataFrame({"two": [True, True, False], "all": [True]*3, "empty": [False]*3, "unlabeled": [False, False, True]})
    result = subset_scores(y, mask, p, "nto", groups)
    assert result["two"]["score"] == pytest.approx(.2)
    assert result["all"]["score"] == pytest.approx(.2)
    assert result["empty"]["score"] is None
    assert result["unlabeled"]["score"] is None
    assert result["all"]["labels_by_solvent_output"] == [[2, 2], [2, 2]]
