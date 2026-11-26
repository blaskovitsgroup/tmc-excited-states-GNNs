import argparse
import copy
from itertools import product
import json
from pathlib import Path

import numpy as np
import pytest

from revision import richer_final
from revision.audit_richer_final import check_native_receipt, check_task
from revision.freeze_descriptors import choose
from revision.freeze_richer_selection import SEARCH_SHA, check_selection, verify_selection_files
from revision.richer_descriptors import load_protocol


def test_independent_auditor_bound_to_later_frozen_preparation(monkeypatch, tmp_path):
    from revision import freeze_richer_selection as module
    from tmqmg_es.provenance import sha256_file
    path = tmp_path / "revision/executions" / module.AUDIT_EXECUTION / "revision/audit_richer_predictions.py"
    path.parent.mkdir(parents=True)
    path.write_text("frozen auditor")
    calls = []
    monkeypatch.setattr(module, "verify_snapshot", lambda *args: calls.append(args))
    digest = sha256_file(path)
    assert module.verify_auditor_source(tmp_path, {"script_sha256": digest}) == digest
    assert calls == [(tmp_path, module.AUDIT_EXECUTION, module.AUDIT_SOURCE_SHA)]
    with pytest.raises(ValueError, match="audit source"):
        module.verify_auditor_source(tmp_path, {"script_sha256": "changed"})
    def corrupt_snapshot(*args):
        raise ValueError("Corrupt snapshot")
    monkeypatch.setattr(module, "verify_snapshot", corrupt_snapshot)
    with pytest.raises(ValueError, match="Corrupt snapshot"):
        module.verify_auditor_source(tmp_path, {"script_sha256": digest})


@pytest.fixture
def selected():
    protocol = load_protocol(Path(__file__).resolve().parents[1])
    order = [s["name"] for s in protocol["settings"]]
    candidates, winners = [], []
    for ti, mode, family in product(range(len(protocol["tiers"])), protocol["solvent_modes"], protocol["families"]):
        tier = protocol["tiers"][ti]["name"]
        rows = []
        best = (ti + protocol["families"].index(family) + protocol["solvent_modes"].index(mode)) % 4
        for si, setting in enumerate(protocol["settings"]):
            rows.append({"tier": tier, "solvent_mode": mode, "family": family, "setting": setting["name"],
                         "parameters": {k: v for k, v in setting.items() if k != "name"},
                         "seed": protocol["tuning_seed"], "score": 0.1 if si == best else 0.2,
                         "total_fitted_trees": 300, "native_replay_max_difference": 0,
                         "folder": f"revision/results/richer_descriptor_search/{tier}_{mode}_{setting['name']}/{family}"})
        candidates.extend(rows)
        winners.append(copy.deepcopy(choose(rows, order)))
    selection = {"status": "frozen_validation_selection", "scope": "richer_training_validation_only",
                 "test_data_used": False, "test_inference_authorized": False, "final_seeds": protocol["final_seeds"],
                 "tuning_seed": protocol["tuning_seed"], "search_source_manifest_sha256": SEARCH_SHA,
                 "source_parent_sha256": protocol["source_parent_sha256"], "candidates": candidates, "selected": winners}
    return protocol, selection


def test_complete_selection_and_only_remaining_fixed_seeds(selected):
    protocol, selection = selected
    check_selection(selection, protocol)
    assert len(selection["candidates"]) == 320
    assert len(selection["selected"]) == 80
    tasks = richer_final.task_map(protocol)
    assert len(tasks) == len(set(tasks)) == 40
    assert not any(seed == protocol["tuning_seed"] for _, _, seed in tasks)
    assert {s for _, _, s in tasks} == set(protocol["final_seeds"]) - {protocol["tuning_seed"]}
    for i, task in enumerate(tasks):
        identity, choices = richer_final.choices_for_task(protocol, selection, i)
        assert identity == task
        assert [c["family"] for c in choices] == protocol["families"]
        assert len({c["setting"] for c in choices}) == 4


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "nan", "winner", "params", "seed", "scope", "test",
                                    "source", "folder", "replay", "complexity", "order"])
def test_selection_rejects_changed_or_incomplete_evidence(selected, mutation):
    protocol, selection = selected
    row = selection["candidates"][0]
    if mutation == "missing":
        selection["candidates"].pop()
    elif mutation == "duplicate":
        selection["candidates"][-1] = copy.deepcopy(row)
    elif mutation == "nan":
        row["score"] = np.nan
    elif mutation == "winner":
        selection["selected"][0] = copy.deepcopy(selection["candidates"][1])
    elif mutation == "params":
        row["parameters"]["max_depth"] += 1
    elif mutation == "seed":
        row["seed"] = protocol["final_seeds"][1]
    elif mutation == "scope":
        selection["scope"] = "test"
    elif mutation == "test":
        selection["test_inference_authorized"] = True
    elif mutation == "source":
        selection["search_source_manifest_sha256"] = "changed"
    elif mutation == "folder":
        row["folder"] = "../outside"
    elif mutation == "replay":
        row["native_replay_max_difference"] = 1e-8
    elif mutation == "complexity":
        row["total_fitted_trees"] = -1
    else:
        selection["selected"].reverse()
    with pytest.raises(ValueError):
        check_selection(selection, protocol)


def test_original_tie_rule_and_independent_family_choice(selected):
    protocol, selection = selected
    rows = selection["candidates"][:4]
    for i, row in enumerate(rows):
        row["score"] = 0.1 + i * 1e-7
        row["total_fitted_trees"] = 300 if i < 2 else 600
    selection["selected"][0] = copy.deepcopy(rows[0])
    check_selection(selection, protocol)
    rows[1]["total_fitted_trees"] = 100
    with pytest.raises(ValueError, match="winner"):
        check_selection(selection, protocol)
    selection["selected"][0] = copy.deepcopy(rows[1])
    check_selection(selection, protocol)


@pytest.mark.parametrize("seeds", [[1, 2, 3, 4], [1, 2, 3, 4, 4], [1, 2, 3, 4, 5]])
def test_no_seed_replacement_or_extra_refit(selected, seeds):
    protocol, _ = selected
    with pytest.raises(ValueError, match="five unique"):
        richer_final.task_map({**protocol, "final_seeds": seeds})


def test_evidence_bindings_required_before_any_file_read(selected, monkeypatch, tmp_path):
    protocol, selection = selected
    monkeypatch.setattr("revision.freeze_richer_selection.load_protocol", lambda _: protocol)
    selection["verified_files_sha256"] = {}
    with pytest.raises(ValueError, match="Incomplete selection evidence"):
        verify_selection_files(tmp_path, selection)


def test_fit_arguments_keep_identical_fit_and_feature_path(selected, tmp_path):
    protocol, selection = selected
    identity, choices = richer_final.choices_for_task(protocol, selection, 0)
    args = richer_final.fit_arguments(tmp_path, tmp_path / "parent.csv", identity, choices[0], tmp_path / "out", 8)
    assert args.richer_features and not args.smoke and not args.smoke_full_data
    assert args.seed != protocol["tuning_seed"]
    assert args.setting == choices[0]["setting"]
    assert args.out == tmp_path / "out" / choices[0]["family"]
    for index in (-1, 40):
        with pytest.raises(ValueError):
            richer_final.choices_for_task(protocol, selection, index)


def test_task_and_native_receipt_require_all_families_and_exact_replay(selected):
    protocol, selection = selected
    identity, choices = richer_final.choices_for_task(protocol, selection, 0)
    tier, mode, seed = identity
    task = {"status": "fitted_pending_audit", "scope": "training_validation_only", "test_data_used": False,
            "test_inference_authorized": False, "smoke": False, "task": 0, "tier": tier,
            "solvent_mode": mode, "seed": seed, "completed": protocol["families"],
            "settings_by_family": {c["family"]: c["setting"] for c in choices},
            "selection_sha256": "s", "source_manifest_sha256": "e", "protocol_sha256": "p"}
    check_task(task, identity, choices, protocol, 0, "s", "e", "p", True)
    for patch in ({"seed": protocol["tuning_seed"]}, {"completed": []}, {"status": "running"}, {"test_data_used": True}):
        with pytest.raises(ValueError):
            check_task({**task, **patch}, identity, choices, protocol, 0, "s", "e", "p", True)
    audit = {"status": "passed_native_replay", "scope": "training_validation_only", "test_data_used": False,
             "test_inference_authorized": False, "n_task_families": 8, "selection_sha256": "s",
             "source_manifest_sha256": "e", "protocol_sha256": "p", "native_validation_replay": "exact_array_equality",
             "rows": [{"tier": tier, "solvent_mode": mode, "seed": seed, "family": c["family"],
                       "setting": c["setting"], "native_replay_max_difference": 0} for c in choices]}
    check_native_receipt(audit, identity, choices, "s", "e", "p")
    audit["rows"][0]["native_replay_max_difference"] = 1e-12
    with pytest.raises(ValueError, match="exact"):
        check_native_receipt(audit, identity, choices, "s", "e", "p")
    audit["rows"][-1] = audit["rows"][0]
    with pytest.raises(ValueError, match="duplicated"):
        check_native_receipt(audit, identity, choices, "s", "e", "p")


def test_main_preserves_failure_and_refuses_overwrite(selected, monkeypatch, tmp_path):
    protocol, selection = selected
    root = tmp_path / "V3_After_Rev"
    (root / "revision").mkdir(parents=True)
    (root / "revision/protocol_richer_descriptors.json").write_text(json.dumps(protocol))
    (root / "revision/protocol_richer_selection.json").write_text(json.dumps(selection))
    monkeypatch.setattr(richer_final, "check_gate", lambda _: (protocol, selection, root / "parent", "source"))
    calls = []

    def failing_fit(args):
        calls.append(args)
        if len(calls) == 2:
            raise RuntimeError("preserve this fit failure")

    monkeypatch.setattr(richer_final, "fit", failing_fit)
    args = argparse.Namespace(project_root=root, task=0, threads=8)
    with pytest.raises(RuntimeError, match="preserve this fit failure"):
        richer_final.main(args)
    paths = list((root / "revision/results/richer_descriptor_final").glob("*/task.json"))
    record = json.loads(paths[0].read_text())
    assert record["status"] == "failed"
    assert record["completed"] == protocol["families"][:1]
    assert "preserve this fit failure" in record["traceback"]
    assert not record["test_data_used"]
    with pytest.raises(RuntimeError, match="Refusing to replace"):
        richer_final.main(args)
    assert len(calls) == 2


def test_final_guard_cannot_run_from_working_tree(tmp_path):
    with pytest.raises(ValueError, match="isolated frozen"):
        richer_final.check_gate(tmp_path / "V3_After_Rev")
