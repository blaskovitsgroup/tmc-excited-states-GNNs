"""Support-aware continuous metrics and prespecified paired primary contrasts."""

import json

import numpy as np
import pandas as pd

from revision.audit_geometry import paired_group_interval
from revision.development_split_design import merged_groups
from revision.generalization_prediction_arrays import paired_regression_errors, scored_mask
from tmqmg_es.provenance import object_sha256, sha256_file


def scalar_metrics(target, prediction):
    target, prediction = np.asarray(target, dtype=float), np.asarray(prediction, dtype=float)
    if target.ndim != 1 or prediction.shape != target.shape or not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("Finite matched continuous vectors required")
    if not len(target):
        return dict(n=0, mae=None, rmse=None, signed_error=None, r2=None)
    delta = prediction - target
    square = delta ** 2
    if not np.isfinite(square).all():
        raise ValueError("Continuous error arithmetic overflow")
    denominator = float(np.sum((target - target.mean()) ** 2))
    return {"n": len(target), "mae": float(np.abs(delta).mean()), "rmse": float(np.sqrt(square.mean())),
            "signed_error": float(delta.mean()),
            "r2": float(1 - square.sum() / denominator) if len(target) > 1 and denominator > 0 else None}


def matrix_metrics(target, prediction, mask):
    target, prediction, mask = np.asarray(target), np.asarray(prediction), np.asarray(mask)
    if target.ndim != 2 or prediction.shape != target.shape or mask.shape != target.shape or mask.dtype != bool:
        raise ValueError("Matched molecule/output arrays and boolean mask required")
    pooled = scalar_metrics(target[mask], prediction[mask])
    by_output = [scalar_metrics(target[:, j][mask[:, j]], prediction[:, j][mask[:, j]]) for j in range(target.shape[1])]
    count = mask.sum(-1)
    errors = np.zeros(target.shape, dtype=float)
    errors[mask] = np.abs(prediction[mask].astype(float) - target[mask].astype(float))
    per_molecule = np.full(len(target), np.nan)
    np.divide(errors.sum(-1), count, out=per_molecule, where=count > 0)
    return {"pooled": pooled, "by_output": by_output, "n_molecules": int((count > 0).sum()),
            "molecule_weighted_mae": float(per_molecule[count > 0].mean()) if (count > 0).any() else None}


def regression_metrics(target, reference_mask, prediction, support):
    target, prediction = np.asarray(target), np.asarray(prediction)
    reference_mask, support = np.asarray(reference_mask), np.asarray(support)
    if target.shape != prediction.shape:
        raise ValueError("Prediction/target axes differ")
    mask = scored_mask(target, reference_mask, support)
    # A bad eligible prediction is a failed evaluation, never an exclusion rule.
    if not np.isfinite(prediction[mask]).all():
        raise ValueError("Nonfinite supported prediction")
    return {"reference_counts": np.asarray(reference_mask).sum(0).tolist(),
            "scored_counts": mask.sum(0).tolist(), "training_support": np.asarray(support).tolist(),
            "unsupported_reference_counts": (reference_mask & ~support[None]).sum(0).tolist(),
            "solvents": {name: matrix_metrics(target[:, s], prediction[:, s], mask[:, s])
                         for s, name in enumerate(("gasphase", "acetone"))}}


def cohort_groups(root, plan, cohort):
    """Close links over ALL IDs first, including intermediates outside a cohort."""
    identity_path = "outputs/phase1/splits/identity_groups.csv"
    overlap_path = "revision/results/all_geometry_overlap_components.json"
    eligibility_path = "revision/protocol_test_eligibility.json"
    for relative in (identity_path, eligibility_path):
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(root / relative) != plan["input_sha256"][relative]:
            raise ValueError("Identity/geometry grouping evidence changed")
    eligibility = json.loads((root / eligibility_path).read_text())
    if (eligibility["audit_file"] != overlap_path
            or sha256_file(root / overlap_path) != eligibility["audit_sha256"]):
        raise ValueError("Transitive geometry grouping evidence changed")
    ids = cohort["ids"]
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if len(ids) != cohort["n"] or len(ids) != len(set(ids)) or object_sha256(ids) != cohort["ids_sha256"]:
        raise ValueError("Cohort identity/order changed")
    identity = pd.read_csv(root / identity_path).set_index("id", verify_integrity=True, drop=False)
    links = json.loads((root / overlap_path).read_text())["all_distinct_id_links"]
    groups = merged_groups(identity, links)
    if set(ids) - set(groups):
        raise ValueError("Cohort IDs absent from identity closure")
    return np.asarray([groups[m] for m in ids], dtype=str)


def paired_interval(delta, groups, seed=20261013, resamples=2000):
    delta, groups = np.asarray(delta, dtype=float), np.asarray(groups)
    if (delta.ndim != 1 or groups.shape != delta.shape or not np.isfinite(delta).all()
            or any(not isinstance(g, (str, np.str_)) or not g for g in groups)
            or type(seed) is not int or type(resamples) is not int or resamples < 2):
        raise ValueError("Finite paired errors, named groups and valid bootstrap settings required")
    n_groups = len(set(groups.tolist()))
    if n_groups < 2:
        return {"delta_mae": float(delta.mean()) if len(delta) else None, "ci95": None,
                "n_molecules": len(delta), "n_identity_geometry_groups": n_groups, "resamples": 0}
    measured = paired_group_interval(delta, groups, seed=seed, resamples=resamples)
    return {"delta_mae": measured["delta_mae_eV"], "ci95": measured["ci95"],
            "n_molecules": len(delta), "n_identity_geometry_groups": n_groups, "resamples": resamples}


def paired_regression(target, reference_mask, left, right, left_support, right_support, groups,
                      seed=20261013, resamples=2000):
    paired = paired_regression_errors(target, reference_mask, left, right, left_support, right_support)
    groups = np.asarray(groups)
    if groups.shape != (len(target),):
        raise ValueError("Groups do not follow the complete molecule axis")
    if any(not isinstance(g, (str, np.str_)) or not g for g in groups):
        raise ValueError("Missing or invalid identity/geometry group")
    result = {"paired_label_counts": paired["label_counts_by_solvent_output"].tolist(), "solvents": {}}
    for s, name in enumerate(("gasphase", "acetone")):
        eligible = paired["molecule_valid_by_solvent"][:, s]
        result["solvents"][name] = paired_interval(paired["molecule_delta_by_solvent"][eligible, s],
                                                  groups[eligible], seed, resamples)
    return result


def primary_contrasts(targets, masks, left, right, groups, bootstrap):
    """Left-minus-right MAE using the frozen contrast direction and cohort order."""
    ids = left["ids"]
    if ids != right["ids"] or left["seeds"] != right["seeds"]:
        raise ValueError("Pair requires identical ordered molecules and fixed seeds")
    if left["seeds"] != [2737188456, 1409281222, 2696188251, 3663425383, 451851728]:
        raise ValueError("Pair requires all five prespecified ordered seeds")
    if len(groups) != len(ids) or len(ids) != len(set(ids)):
        raise ValueError("Pair cohort/group alignment changed")
    for family, width in (("energy", 30), ("peak_energy", 3)):
        shape = (len(ids), 2, width)
        if np.shape(targets[family]) != shape or np.shape(masks[family]) != shape:
            raise ValueError("Primary target axes changed")
        for model in (left, right):
            if (np.shape(model["families"][family]["mean"]) != shape
                    or np.shape(model["families"][family]["support"]) != shape[1:]):
                raise ValueError("Primary prediction/support axes changed")
    result = {}
    for label, family, selection in (("S1_MAE_eV", "energy", slice(0, 1)),
                                      ("visible_peak_energy_MAE_eV", "peak_energy", slice(1, 2)),
                                      ("E30_molecule_MAE_eV", "energy", slice(None))):
        l, r = left["families"][family], right["families"][family]
        result[label] = paired_regression(targets[family][..., selection], masks[family][..., selection],
            l["mean"][..., selection], r["mean"][..., selection], l["support"][..., selection],
            r["support"][..., selection], groups, bootstrap["seed"], bootstrap["resamples"])
    return result
