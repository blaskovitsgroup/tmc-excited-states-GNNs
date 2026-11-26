import numpy as np
import pytest
import xgboost as xgb

from revision.audit_descriptor_final import replay, validate_final_task, verify_prediction
from tmqmg_es import config as C


@pytest.mark.parametrize("family", ["energy", "logf", "band", "ct", "nto"])
@pytest.mark.parametrize("mode", ["separate", "shared_flag"])
def test_native_booster_replay_matches_saved_wrapper_outputs(tmp_path, family, mode):
    rng = np.random.default_rng(41)
    x = rng.normal(size=(16, 3)).astype(np.float32)
    classes = 4 if family == "ct" else 2
    classification = family in ("band", "ct")
    shape = (16, 2, 1, classes) if classification else (16, 2, 1)
    prediction = np.empty(shape)
    fits = []
    for env in ([None] if mode == "shared_flag" else range(2)):
        xx = np.column_stack([np.repeat(x, 2, 0), np.tile([0., 1.], len(x))]) if env is None else x
        y = np.arange(len(xx)) % classes if classification else rng.normal(size=len(xx))
        model_type = xgb.XGBClassifier if classification else xgb.XGBRegressor
        model = model_type(n_estimators=4, n_jobs=1, max_depth=2, tree_method="hist")
        model.fit(xx, y)
        raw = model.predict_proba(xx) if classification else model.predict(xx)
        p = np.clip(raw, 0, 1) if family == "nto" else np.maximum(raw, 0) if family == "logf" else raw.copy()
        name = f"output_1_{'shared' if env is None else C.SOLVENTS[env]}"
        model.save_model(tmp_path / f"{name}.ubj")
        fits.append({"output": name, "best_iteration": 3, "unclipped_min": float(raw.min()),
                     "unclipped_max": float(raw.max()), "n_clipped": int(np.sum(raw != p))})
        if env is None:
            prediction[:, :, 0] = p.reshape((16, 2, classes) if classification else (16, 2))
        else:
            prediction[:, env, 0] = p
    report = {"family": family, "solvent_mode": mode, "fits": fits}
    assert replay(tmp_path, report, x, prediction) == 0
    prediction[0, 0, 0] += .001
    with pytest.raises(AssertionError):
        replay(tmp_path, report, x, prediction)


def test_prediction_audit_detects_wrong_ids_masks_shapes_and_nonfinite():
    y = np.ones((3, 2, 30))
    mask = np.ones_like(y, bool)
    saved = {"molecule_ids": np.array(["a", "b", "c"]), "target": y, "mask": mask, "prediction": y + .1}
    assert verify_prediction(saved, ["a", "b", "c"], y, mask, "energy") == pytest.approx(.1)
    with pytest.raises(ValueError, match="row order"):
        verify_prediction(saved, ["b", "a", "c"], y, mask, "energy")
    with pytest.raises(AssertionError):
        verify_prediction({**saved, "mask": ~mask}, ["a", "b", "c"], y, mask, "energy")
    for bad in (y[:, :, :1], np.full_like(y, np.nan)):
        with pytest.raises(ValueError, match="prediction"):
            verify_prediction({**saved, "prediction": bad}, ["a", "b", "c"], y, mask, "energy")


def test_final_audit_rejects_incomplete_tasks_changed_seeds_and_sources():
    protocol = {"final_seeds": [1, 2, 3, 4, 5], "tuning_seed": 1,
                "initial_tiers": ["nine"], "solvent_modes": ["separate"], "families": ["energy", "ct"]}
    task = {"status": "complete", "scope": "training_validation_only", "test_data_used": False,
            "tier": "nine", "solvent_mode": "separate", "seed": 2, "task": 0,
            "selection_sha256": "selection", "source_manifest_sha256": "source", "script_sha256": "script",
            "completed": protocol["families"]}
    validate_final_task(task, protocol, "selection", "source", "script", "nine", "separate", 2)
    for patch in ({"completed": ["energy"]}, {"seed": 3}, {"source_manifest_sha256": "changed"},
                  {"test_data_used": True}, {"status": "running"}):
        with pytest.raises(ValueError, match="scope, completion or execution"):
            validate_final_task({**task, **patch}, protocol, "selection", "source", "script", "nine", "separate", 2)
