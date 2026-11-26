from pathlib import Path

import pytest

from revision.prepare_original_anchors import runtime_configuration


def config():
    return dict(model_id="graph_baseline", regime="G", subset=None, cutoff=5.,
                use_ct=True, use_nto=True, use_peak=True, use_band=True,
                seed=2737188456, hidden=192, resume=True, cache_dir="old_cache",
                out_dir="old_output", development_table="old_table",
                development_split="old_split", data_fingerprint_file="old_fingerprint")


def test_only_io_relocated():
    original = config()
    changed = runtime_configuration(original, Path("/scratch/ismael/V3_After_Rev"))
    allowed = {"cache_dir", "out_dir", "development_table", "development_split", "data_fingerprint_file"}
    assert {k for k in original if original[k] != changed[k]} == allowed
    assert original == config()
    assert all(changed[k].startswith("/scratch/ismael/V3_After_Rev/") for k in allowed)


@pytest.mark.parametrize("changes", [dict(model_id="painn_3d"), dict(regime="A"),
                                     dict(subset=32), dict(revision_readout="mean"),
                                     dict(cutoff=6.), dict(use_ct=False)])
def test_scope_changes_rejected(changes):
    with pytest.raises(ValueError):
        runtime_configuration({**config(), **changes}, Path("/scratch/ismael/V3_After_Rev"))
