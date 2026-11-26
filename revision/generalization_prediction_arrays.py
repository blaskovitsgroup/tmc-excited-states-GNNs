"""Prediction contracts with explicit training support, independent of targets."""

import numpy as np

from revision.descriptor_comparison_adapter import SHAPES


def validate_ids_seeds(ids, seeds):
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if (not ids or len(ids) != len(set(ids)) or len(seeds) != 5
            or len(set(seeds)) != 5):
        raise ValueError("Nonempty unique IDs and exactly five unique seeds required")


def support_from_counts(counts, shared_solvents=False):
    result = {}
    if set(counts) != set(SHAPES):
        raise ValueError("All eight training-support families required")
    for family, shape in SHAPES.items():
        values = np.asarray(counts[family])
        if (values.shape != (2, shape[0]) or values.dtype.kind not in "iu"
                or (values < 0).any()):
            raise ValueError("Invalid training-support counts")
        # Reuse the same values across the requested dimensions so they line up with the entries
        # being compared.
        result[family] = (np.broadcast_to(values.any(0), values.shape).copy()
                          if shared_solvents else values > 0)
    return result


def validate_family(values, family, support, n, members=5, kind="neural"):
    if family not in SHAPES or kind not in ("neural", "descriptor"):
        raise ValueError("Unknown prediction family or model kind")
    array = np.asarray(values)
    support = np.asarray(support)
    if (array.shape != (members, n, 2, *SHAPES[family])
            or support.shape != (2, SHAPES[family][0]) or support.dtype != bool):
        raise ValueError("Prediction/support axes differ from the fixed contract")
    classification = family in ("ct", "band")
    expanded = support[..., None] if classification else support
    mask = np.broadcast_to(expanded, array.shape)
    if kind == "neural":
        if not np.isfinite(array).all():
            raise ValueError("Every neural output must be finite, including unsupported heads")
    elif not np.isfinite(array[mask]).all() or not np.isnan(array[~mask]).all():
        raise ValueError("Descriptors require finite supported and NaN unavailable outputs")
    if classification:
        finite = np.isfinite(array)
        if np.any((array[finite] < 0) | (array[finite] > 1)):
            raise ValueError("Probability outside [0,1]")
        sums = array.sum(-1)
        checked = np.ones(sums.shape, bool) if kind == "neural" else np.broadcast_to(support, sums.shape)
        if not np.allclose(sums[checked], 1, rtol=1e-6, atol=1e-6):
            raise ValueError("Class probabilities do not sum to one")
    finite_values = array[np.isfinite(array)]
    if family in ("logf", "peak_logf", "peak_logwidth", "nto") and (finite_values < 0).any():
        raise ValueError("Negative constrained output")
    if family == "nto" and (finite_values > 1).any():
        raise ValueError("NTO fraction above one")
    if family == "energy" and kind == "neural":
        if (array <= 0).any() or (array > 15).any() or (np.diff(array, axis=-1) < 0).any():
            raise ValueError("Neural energy validity/order bound violated")
    # Descriptor energy excursions/inversions are evidence, not clipping criteria.
    return array.astype(np.float64, copy=False)


def neural_families(arrays):
    result = {}
    for family in SHAPES:
        key = family + ("_probability" if family in ("ct", "band") else "_prediction")
        value = np.asarray(arrays[key])
        if family == "ct":
            value = value[..., None, :]
        elif family == "band":
            value = np.stack((1 - value, value), axis=-1)
        result[family] = value
    return result


def bundle(families, ids, seeds, support, kind):
    validate_ids_seeds(ids, seeds)
    if set(families) != set(SHAPES) or set(support) != set(SHAPES):
        raise ValueError("Incomplete prediction/support families")
    result = {"ids": list(ids), "seeds": list(seeds), "kind": kind, "families": {}}
    for family, record in families.items():
        if record["ids"] != list(ids) or record["seeds"] != list(seeds):
            raise ValueError("Family ID/seed order changed")
        values = validate_family(record["prediction"], family, support[family], len(ids), kind=kind)
        result["families"][family] = {"members": values, "mean": values.mean(0),
                                      "support": np.asarray(support[family]).copy()}
    return result


def scored_mask(target, reference_mask, support):
    target, mask, support = np.asarray(target), np.asarray(reference_mask), np.asarray(support)
    if (target.ndim != 3 or target.shape[1] != 2 or mask.dtype != bool or support.dtype != bool
            or mask.shape != target.shape or support.shape != target.shape[1:]):
        raise ValueError("Invalid target/mask/support axes")
    if not np.isfinite(target[mask]).all():
        raise ValueError("A reference-valid label is nonfinite")
    return mask & support[None]


def paired_regression_errors(target, reference_mask, left, right, left_support, right_support):
    """Pair on labels/support only; never filter on prediction errors or finiteness."""
    target, left, right = map(np.asarray, (target, left, right))
    if left.shape != target.shape or right.shape != target.shape:
        raise ValueError("Paired predictions have different axes")
    mask = scored_mask(target, reference_mask, left_support) & scored_mask(target, reference_mask, right_support)
    if not np.isfinite(left[mask]).all() or not np.isfinite(right[mask]).all():
        raise ValueError("Nonfinite paired prediction; refusing error-based row exclusion")
    delta = np.full(target.shape, np.nan, dtype=np.float64)
    delta[mask] = np.abs(left[mask] - target[mask]) - np.abs(right[mask] - target[mask])
    counts = mask.sum(-1)
    molecule_delta = np.full(counts.shape, np.nan, dtype=np.float64)
    np.divide(np.where(mask, delta, 0).sum(-1), counts, out=molecule_delta, where=counts > 0)
    return {"mask": mask, "label_counts_by_solvent_output": mask.sum(0),
            "molecule_delta_by_solvent": molecule_delta, "molecule_valid_by_solvent": counts > 0}
