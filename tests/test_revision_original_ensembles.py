from copy import deepcopy

import pytest

from revision.original_anchor_ensembles import EXPORT_SHA, PROTOCOL_SHA, check_receipts


def receipts():
    common = dict(model="graph_baseline", seed=1, scope="original_validation_only",
                  protocol_sha256=PROTOCOL_SHA, source_manifest_sha256=EXPORT_SHA,
                  checkpoint_sha256="checkpoint", validation_molecules=7431, state_count=30,
                  ids_sha256={"train": "t", "val": "v"}, test_or_held_domain_data_used=False,
                  prediction_sha256="prediction", configuration_reconciliation={},
                  saved_energy_metrics={}, energy_replay_max_difference={})
    return ({**common, "status": "passed_native_all_head_export", "runtime": {"git_dirty": False}},
            {**common, "status": "passed_independent_local_all_head_audit", "native_receipt_sha256": "native"})


def check(native, local):
    check_receipts(native, local, "graph_baseline", 1, {"train": "t", "val": "v"},
                   "native", "prediction", "checkpoint")


def test_valid_receipts():
    check(*receipts())


@pytest.mark.parametrize("key,value", [("seed", 2), ("state_count", 1),
                                      ("test_or_held_domain_data_used", True),
                                      ("prediction_sha256", "changed"),
                                      ("status", "pending")])
def test_changed_native_or_local_rejected(key, value):
    for side in range(2):
        pair = deepcopy(receipts())
        pair[side][key] = value
        with pytest.raises(ValueError):
            check(*pair)
