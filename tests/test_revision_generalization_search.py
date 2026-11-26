from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from revision.audit_generalization_descriptors import check_boosting_history
from revision.freeze_generalization_descriptors import choose
from revision.generalization_descriptor_runs import check_selection, specification, task_map
from revision.generalization_descriptors import fit_output
from revision.generalization_inputs import PROTOCOL_HASH

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "revision/protocol_generalization.json").read_text())


def test_all_search_and_remaining_seed_tasks_are_prespecified():
    search, final = task_map(PROTOCOL, "search"), task_map(PROTOCOL, "final")
    assert len(search) == len(set(search)) == len(final) == len(set(final)) == 88
    assert "learning_1.0" not in {s for s, _, _ in search}
    assert PROTOCOL["descriptor_training"]["tuning_seed"] not in {s for _, _, s in final}
    for i, (study, tier, name) in enumerate(search):
        s, t, seed, settings, selection_hash, folder = specification(ROOT, PROTOCOL, "search", i)
        assert (s, t) == (study, tier) and folder.name == name and selection_hash is None
        assert seed == PROTOCOL["seeds"][0]
        assert set(settings) == set(PROTOCOL["families"])
        assert all(p["name"] == name for p in settings.values())
    for i in (-1, 88):
        with pytest.raises(ValueError):
            specification(ROOT, PROTOCOL, "search", i)


def candidates():
    settings = PROTOCOL["descriptor_training"]["candidate_settings"]
    rows = [{"setting": s["name"], "parameters": s, "score": .2,
             "total_fitted_trees": 100} for s in settings]
    return rows, settings


def test_selection_score_then_fitted_tree_depth_protocol_order_ties():
    rows, settings = candidates()
    assert choose(rows, settings)["setting"] == "original_fixed"
    rows[0]["total_fitted_trees"] = 101
    assert choose(rows, settings)["setting"] == "depth6_es"
    rows[-1]["score"] = .2 - .5e-6
    assert choose(rows, settings)["setting"] == "depth6_es"
    rows[-1]["score"] = .2 - 2e-6
    assert choose(rows, settings)["setting"] == "depth10_es"
    rows[-1]["score"] = .2
    rows[-1]["total_fitted_trees"] = 99
    assert choose(rows, settings)["setting"] == "depth10_es"


def test_undefined_selection_falls_back_without_discarding_failed_candidates():
    rows, settings = candidates()
    for row in rows:
        row["score"] = None
    selected = choose(rows, settings)
    assert selected["setting"] == "original_fixed" and selected["untuned_no_validation_labels"]
    for value in (.2, np.nan, np.inf):
        bad = deepcopy(rows)
        bad[0]["score"] = value
        with pytest.raises(ValueError):
            choose(bad, settings)
    with pytest.raises(ValueError):
        choose(rows[:-1], settings)
    with pytest.raises(ValueError):
        choose(rows[:3] + [rows[0]], settings)


def selection_record():
    studies = [s for s, v in PROTOCOL["studies"].items() if v["new_training_required"]]
    setting = PROTOCOL["descriptor_training"]["candidate_settings"][0]
    return {"status": "frozen_inner_validation_selection", "protocol_sha256": PROTOCOL_HASH,
            "test_data_used": False, "held_domain_targets_used": False,
            "test_inference_authorized": False, "held_domain_inference_authorized": False,
            "seeds": PROTOCOL["seeds"], "candidate_tasks_audited": 88, "candidate_families_audited": 704,
            "selected": [{"study": s, "tier": t["name"], "family": f, "parameters": setting,
                          "setting": setting["name"], "seed": PROTOCOL["seeds"][0], "score": .2,
                          "untuned_no_validation_labels": False}
                         for s in studies for t in PROTOCOL["descriptor_training"]["tiers"] for f in PROTOCOL["families"]]}


def test_final_selection_requires_complete_frozen_family_settings():
    record = selection_record()
    check_selection(record, PROTOCOL)
    for key, value in (("test_data_used", True), ("held_domain_inference_authorized", True),
                       ("candidate_tasks_audited", 87), ("seeds", PROTOCOL["seeds"][:-1])):
        with pytest.raises(ValueError):
            check_selection(record | {key: value}, PROTOCOL)
    for change in ("missing", "duplicate", "wrong_seed", "nan", "undefined_tuned"):
        bad = deepcopy(record)
        if change == "missing":
            bad["selected"].pop()
        elif change == "duplicate":
            bad["selected"][-1] = bad["selected"][0]
        elif change == "wrong_seed":
            bad["selected"][0]["seed"] = PROTOCOL["seeds"][1]
        elif change == "nan":
            bad["selected"][0]["score"] = np.nan
        else:
            bad["selected"][0]["score"] = None
        with pytest.raises(ValueError):
            check_selection(bad, PROTOCOL)


@pytest.mark.parametrize("family,classes", [("energy", [.1, .2]), ("band", [0, 1]),
                                            ("ct", [0, 1, 2, 3]), ("ct", [0, 2]),
                                            ("ct", [0, 1, 3]), ("ct", [3])])
@pytest.mark.parametrize("early,validation", [(None, True), (2, True), (2, False)])
def test_native_fitted_history_and_rounds_are_independently_reproduced(tmp_path, family, classes, early, validation):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 3)).astype(np.float32)
    y = np.resize(np.array(classes, dtype=float), 60)
    mask = np.ones(60, bool)
    setting = dict(name="unit", n_estimators=5, early_stopping_rounds=early,
                   max_depth=2, learning_rate=.05, subsample=.8, colsample_bytree=.8)
    _, record = fit_output(x, y, mask, x, y, mask if validation else ~mask,
                          family, setting, 42, 1, tmp_path / "model")
    check_boosting_history(record, setting)
    for key in ("selected_rounds", "fitted_rounds", "fitted_trees"):
        bad = deepcopy(record)
        bad[key] += 1
        with pytest.raises(ValueError):
            check_boosting_history(bad, setting)


def test_no_training_support_has_no_trees_or_history(tmp_path):
    x = np.zeros((4, 2))
    y, mask = np.zeros(4), np.zeros(4, bool)
    setting = dict(name="unit", n_estimators=5, early_stopping_rounds=2,
                   max_depth=2, learning_rate=.05, subsample=.8, colsample_bytree=.8)
    _, record = fit_output(x, y, mask, x, y, ~mask, "energy", setting, 42, 1, tmp_path / "model")
    check_boosting_history(record, setting)


def test_history_cannot_continue_after_the_first_stopping_point():
    fit = {"engine": "sklearn_regressor", "effective_early_stopping_rounds": 2, "n_validation": 10,
           "nclasses": 0, "observed_classes": None, "fitted_rounds": 5, "fitted_trees": 5,
           "best_iteration": 3, "selected_rounds": 4,
           "evaluation_history": {"validation_0": {"mae": [1., 1., 1., .5, .6]}}}
    with pytest.raises(ValueError, match="first stopping"):
        check_boosting_history(fit, {"early_stopping_rounds": 2, "n_estimators": 5})
