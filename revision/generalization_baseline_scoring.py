"""Frozen study constants and support-matched continuous baseline comparisons."""

import json

import numpy as np

from revision.generalization_regression_metrics import paired_regression, regression_metrics
from revision.generalization_secondary_metrics import (
    class_report, classification_metrics, raw_f, solvent_shift_metrics, spectrum_metrics,
)
from revision.generalization_regression_metrics import matrix_metrics
from tmqmg_es import config as C
from revision.trivial_baselines import CONTINUOUS
from tmqmg_es.provenance import sha256_file

REGISTRY = "revision/protocol_generalization_baseline_constants.json"
REGISTRY_SHA = "5292bee4ce818f1bc50a8ead4a99ac5177317fcc38ef0cc82546826b2ac125f5"


def load_constants(root, task):
    """Read constants only; this is neither an outer-data loader nor authorization."""
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / REGISTRY) != REGISTRY_SHA:
        raise ValueError("Frozen baseline registry changed")
    registry = json.loads((root / REGISTRY).read_text())
    for path, key in (("revision/protocol_generalization_evaluation.json", "parent_evaluation_protocol_sha256"),
                      ("revision/protocol_test_eligibility.json", "test_eligibility_sha256")):
        if sha256_file(root / path) != registry[key]:
            raise ValueError("Baseline parent protocol changed")
    plan = json.loads((root / "revision/protocol_generalization_evaluation.json").read_text())
    if task not in plan["tasks"]:
        raise ValueError("Task is not an exact frozen evaluation task")
    record = registry["studies"][task["study"]]
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if record["train_n"] != task["train_n"] or record["inner_ids_sha256"] != task["inner_ids_sha256"]:
        raise ValueError("Baseline training partition differs from task")
    for relative, digest in registry["verified_files_sha256"].items():
        path = (root / relative).resolve()
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if not path.is_relative_to((root / "revision").resolve()) or sha256_file(path) != digest:
            raise ValueError("Baseline evidence changed or escaped revision")
    path = root / record["fitted_constants"]
    if sha256_file(path) != record["fitted_constants_sha256"]:
        raise ValueError("Study constants changed")
    return json.loads(path.read_text())


def constant_prediction(mean, counts, shape):
    mean, counts = np.asarray(mean, dtype=float), np.asarray(counts)
    if (len(shape) != 3 or shape[1] != 2 or mean.shape != shape[1:] or counts.shape != mean.shape
            or counts.dtype.kind not in "iu" or np.any(counts < 0)):
        raise ValueError("Invalid baseline counts or axes")
    support = counts > 0
    if not np.isfinite(mean[support]).all() or np.isfinite(mean[~support]).any():
        raise ValueError("Baseline values disagree with training support")
    # Reuse the same values across the requested dimensions so they line up with the entries being
    # compared.
    return np.broadcast_to(mean, shape), support


def continuous_comparisons(targets, masks, families, fitted, groups, bootstrap):
    """Model-minus-training-mean errors; never fit to evaluation labels."""
    result = {}
    for name in CONTINUOUS:
        family = "logf" if name == "raw_f" else name
        y, mask = np.asarray(targets[family]), np.asarray(masks[family])
        model = families[family]
        prediction, support = np.asarray(model["mean"]), np.asarray(model["support"])
        if name == "raw_f":
            y = raw_f(y, mask)
            prediction = raw_f(prediction, np.broadcast_to(support[None], prediction.shape))
        constants = fitted["continuous"][name]
        baseline, bs = constant_prediction(constants["mean"], constants["counts"], y.shape)
        result[name] = {
            "training_mean": regression_metrics(y, mask, baseline, bs),
            "paired_model_minus_training_mean": paired_regression(
                y, mask, prediction, baseline, support, bs, groups,
                bootstrap["seed"], bootstrap["resamples"]),
        }
    return result


def majority_label(label, counts, classes):
    counts = np.asarray(counts)
    if counts.shape != (classes,) or counts.dtype.kind not in "iu" or (counts < 0).any():
        raise ValueError("Invalid training class counts")
    supported = bool(counts.sum())
    if supported:
        if type(label) is not int or label != int(counts.argmax()):
            raise ValueError("Majority label differs from frozen class counts")
    elif label is not None:
        raise ValueError("Unsupported majority must be undefined")
    return (label if supported else 0), supported


def classification_controls(targets, masks, fitted):
    n = len(targets["ct"])
    families = {"ct": {"mean": np.zeros((n, 2, 1, 4)), "support": np.zeros((2, 1), bool)},
                "band": {"mean": np.zeros((n, 2, 3, 2)), "support": np.zeros((2, 3), bool)}}
    for s, solvent in enumerate(C.SOLVENTS):
        row = fitted["classification"][solvent]
        label, supported = majority_label(row["ct_majority"], row["ct_counts"], 4)
        families["ct"]["mean"][:, s, 0, label] = 1
        families["ct"]["support"][s, 0] = supported
        if len(row["band_majority"]) != 3 or len(row["band_counts"]) != 3:
            raise ValueError("Band baseline axes changed")
        for j in range(3):
            label, supported = majority_label(row["band_majority"][j], row["band_counts"][j], 2)
            families["band"]["mean"][:, s, j, label] = 1
            families["band"]["support"][s, j] = supported
    result = classification_metrics(targets, masks, families)
    for s, solvent in enumerate(C.SOLVENTS):
        row = fitted["classification"][solvent]
        ct, band = np.asarray(targets["ct"]), np.asarray(targets["band"])
        cm, bm = np.asarray(masks["ct"]), np.asarray(masks["band"])
        visible = band[:, s, 1] == 1
        eligible = bm[:, s, 1] & (~visible | cm[:, s, 0])
        label, supported = majority_label(row["end_to_end_majority"], row["end_to_end_counts"], 5)
        block = result["solvents"][solvent]
        block["ct_direct_five_class_majority"] = class_report(
            np.where(visible, ct[:, s, 0], 4), np.full(n, label), eligible, supported, 5)
        block["band_always_present"] = {}
        for j, region in enumerate(C.REGIONS):
            score = class_report(band[:, s, j], np.ones(n, int), bm[:, s, j], True, 2)
            score.update(positive_f1=score["per_class_f1"][1], specificity=score["per_class_recall"][0])
            block["band_always_present"][region] = score
    result["definition"] = "Frozen training majorities; model-gated CT requires support for both heads; direct five-class majority is a separate control"
    return result


def shift_controls(target, mask, prediction, support, fitted):
    result = solvent_shift_metrics(target, mask, prediction, support)
    target, mask, prediction, support = map(np.asarray, (target, mask, prediction, support))
    mean = np.asarray(fitted["shift_mean"], dtype=float)
    counts = np.asarray(fitted["shift_counts"])
    baseline, bs = constant_prediction(np.stack([mean, mean]), np.stack([counts, counts]), target.shape)
    actual = target[:, 1].astype(float) - target[:, 0].astype(float)
    predicted = prediction[:, 1].astype(float) - prediction[:, 0].astype(float)
    # A measured shift needs a reference in both solvents. Keep that same molecule and state on both
    # sides of the subtraction.
    reference = mask[:, 0] & mask[:, 1]
    common = reference & support[0] & support[1] & bs[0]
    result["training_mean_all_supported"] = matrix_metrics(actual, baseline[:, 0], reference & bs[0])
    result["training_mean_support"] = bs[0].tolist()
    result["common_label_counts"] = common.sum(0).tolist()
    result["common_support_model"] = matrix_metrics(actual, predicted, common)
    result["common_support_training_mean"] = matrix_metrics(actual, baseline[:, 0], common)
    result["common_support_zero"] = matrix_metrics(actual, np.zeros_like(actual), common)
    return result


def baseline_comparisons(targets, masks, families, fitted, groups, bootstrap):
    """Assemble controls on supplied arrays; callers must enforce data-access gates."""
    return {
        "continuous": continuous_comparisons(targets, masks, families, fitted, groups, bootstrap),
        "classification": classification_controls(targets, masks, fitted),
        "state_index_solvent_shift": shift_controls(targets["energy"], masks["energy"],
            families["energy"]["mean"], families["energy"]["support"], fitted),
        "spectra": spectrum_metrics(targets, masks, families, fitted["spectra"]),
    }
