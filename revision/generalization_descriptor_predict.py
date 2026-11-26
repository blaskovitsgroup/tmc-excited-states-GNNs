"""Target-free inference from hash-bound, previously selected shared-solvent fits.

Callers own cohort authorization and input provenance. This module does not load
any cohort, target table or cache and has no outer-inference command-line entry.
"""

import json

import numpy as np

from revision.descriptor_comparison_adapter import SHAPES
from revision.generalization_descriptors import postprocess, replay_output
from revision.generalization_prediction_arrays import validate_family
from tmqmg_es.provenance import sha256_file


def shared_feature_matrix(features, feature_names, expected_names):
    values = np.asarray(features)
    if (values.ndim != 2 or not len(values) or values.dtype.kind not in "fiu"
            or np.isinf(values).any() or len(feature_names) != values.shape[1]
            or len(set(feature_names)) != len(feature_names)
            or list(feature_names) + ["solvent_flag"] != expected_names):
        raise ValueError("Feature names/order/width or finite-value policy changed")
    # Keep the training layout: adjacent gasphase/acetone rows for each molecule.
    return np.column_stack((np.repeat(values, 2, axis=0), np.tile([0., 1.], len(values))))


def full_anchor_output(folder, fit, family, features):
    import xgboost as xgb

    model_path = folder / (fit["output"] + ".ubj")
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if model_path.parent != folder or sha256_file(model_path) != fit["model_sha256"]:
        raise ValueError("Full-data estimator hash/path changed")
    booster = xgb.Booster(params={"nthread": 1})
    booster.load_model(model_path)
    rounds = fit["best_iteration"] + 1
    if not 1 <= rounds <= booster.num_boosted_rounds():
        raise ValueError("Selected tree iteration is outside the saved model")
    raw = booster.predict(xgb.DMatrix(features, nthread=1), iteration_range=(0, rounds))
    if family == "band":
        raw = np.column_stack((1 - raw, raw))
    return raw


def predict_family(folder, report, features, names, member):
    family = report["family"]
    width = SHAPES[family][0]
    if report["seed"] != member["seed"]:
        raise ValueError("Selected family seed differs from report")
    matrix = shared_feature_matrix(features, names, report["feature_names"])
    fits = report["fits"]
    if len(fits) != width:
        raise ValueError("Missing/duplicated fitted outputs")
    reduced = all("engine" in f for f in fits)
    keys = [f["output"] for f in fits]
    expected = list(range(1, width + 1)) if reduced else [f"output_{k + 1}_shared" for k in range(width)]
    if keys != expected or (not reduced and report.get("solvent_mode") != "shared_flag"):
        raise ValueError("Wrong estimator layout or solvent mode")
    hashes = {(f["model_file"] if reduced else f["output"] + ".ubj"): f["model_sha256"] for f in fits}
    if hashes != member["model_sha256"]:
        raise ValueError("Model file inventory differs from frozen membership")
    classification = family in ("ct", "band")
    nclasses = 4 if family == "ct" else 2 if family == "band" else 0
    result = np.full((len(features), 2, *SHAPES[family]), np.nan)
    support = np.empty((2, width), dtype=bool)
    for column, fit in enumerate(fits):
        if reduced:
            if fit["nclasses"] != nclasses:
                raise ValueError("Class count changed")
            raw = replay_output(folder, fit, matrix)
            available = fit["available"]
        else:
            raw = full_anchor_output(folder, fit, family, matrix)
            available = fit["n_train"] > 0
        processed = postprocess(raw, family)
        tail = (len(features), 2, nclasses) if classification else (len(features), 2)
        if np.asarray(processed).shape != ((len(features) * 2, nclasses) if classification else (len(features) * 2,)):
            raise ValueError("Predictor changed output axes")
        result[:, :, column] = processed.reshape(tail)
        support[:, column] = available
    validate_family(result[None], family, support, len(features), members=1, kind="descriptor")
    return result, support


def predict_member(root, task, family, member_index, features, ids):
    if task["kind"] != "descriptor" or family not in SHAPES or not 0 <= member_index < 5:
        raise ValueError("Unspecified descriptor member/family")
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if not ids or len(set(ids)) != len(ids) or features.index.tolist() != list(ids):
        raise ValueError("Input feature row order changed")
    member = task["selection"]["family_members"][family][member_index]
    folder = (root / member["folder"]).resolve()
    # Check where the resolved path points before using it. A relative path can still lead outside
    # the expected directory.
    if not folder.is_relative_to((root / "revision/results").resolve()):
        raise ValueError("Model folder outside revision results")
    path = folder / "report.json"
    if sha256_file(path) != member["report_sha256"]:
        raise ValueError("Frozen fit report changed")
    report = json.loads(path.read_text())
    if (report["family"] != family or report["train_ids_sha256"] != task["inner_ids_sha256"]["train"]
            or report["validation_ids_sha256"] != task["inner_ids_sha256"]["val"]):
        raise ValueError("Family or selected model's fitting partitions changed")
    return predict_family(folder, report, features.to_numpy(), features.columns.tolist(), member)
