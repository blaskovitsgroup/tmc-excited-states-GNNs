import copy

import numpy as np
import pytest

from revision.export_original_anchors import energy_replay, select_member
from tmqmg_es import config as C


def protocol():
    return {"scope": "original_validation_only", "test_inference_authorized": False,
            "held_domain_inference_authorized": False, "training_authorized": False,
            "members": [{"model": "graph_baseline", "seed": 1}]}


def test_member_scope():
    p = protocol()
    assert select_member(p, "graph_baseline", 1) == p["members"][0]
    with pytest.raises(ValueError):
        select_member(p, "graph_baseline", 2)
    for key in ("test_inference_authorized", "held_domain_inference_authorized", "training_authorized"):
        with pytest.raises(ValueError):
            select_member({**p, key: True}, "graph_baseline", 1)
    with pytest.raises(ValueError):
        select_member({**p, "members": p["members"] * 2}, "graph_baseline", 1)


def test_replay_checks_both_solvents_and_last_state():
    arrays = {"energy_prediction": np.ones((1, 3, 2, 30), dtype=np.float32)}
    saved = {f"{s}_prediction": np.ones((3, 30), dtype=np.float32) for s in C.SOLVENTS}
    assert energy_replay(arrays, saved) == {s: 0. for s in C.SOLVENTS}
    for i in range(2):
        bad = copy.deepcopy(arrays)
        bad["energy_prediction"][0, 2, i, 29] = 1.1
        with pytest.raises(AssertionError):
            energy_replay(bad, saved)
