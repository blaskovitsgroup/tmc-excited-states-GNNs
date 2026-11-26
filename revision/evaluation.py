"""Additional metrics without fitting parameters to evaluation labels."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, r2_score

from tmqmg_es import config as C
from tmqmg_es.train.locked_eval import _neural_secondary


# Recursively convert numerical values into a JSON-safe representation, including values that cannot
# be reported as finite numbers.
def finite_json(value):
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


# Calculate errors state by state. Keeping states separate can reveal a pattern that the overall
# energy average hides.
def state_metrics(y, pred):
    if y.shape != pred.shape or y.ndim != 2 or y.shape[1] != C.N_STATES:
        raise ValueError("State metrics require matched [molecules, 30] arrays")
    rows = []
    for i in range(C.N_STATES):
        valid = np.isfinite(y[:, i]) & np.isfinite(pred[:, i])
        yt, yp = y[valid, i], pred[valid, i]
        delta = yp - yt
        rows.append({"state": i + 1, "n": len(yt),
                     "mae": np.mean(np.abs(delta)) if len(yt) else np.nan,
                     "rmse": np.sqrt(np.mean(delta ** 2)) if len(yt) else np.nan,
                     "signed_error": np.mean(delta) if len(yt) else np.nan,
                     "r2": r2_score(yt, yp, force_finite=False) if len(yt) > 1 and np.var(yt) > 0 else np.nan})
    return rows


# Combine the decision about whether a visible band exists with the predicted charge-transfer class,
# so a missed or spurious band affects the score.
def end_to_end_ct(arrays, solvent_index):
    ct_mask = arrays["ct_mask"][:, solvent_index].astype(bool)
    present = arrays["band_target"][:, solvent_index, 1].astype(bool)
    eligible = ~present | ct_mask
    if np.any(ct_mask & ~present):
        raise ValueError("CT labels present without qualifying visible region")
    y = np.where(present, arrays["ct_target"][:, solvent_index], 4).astype(int)
    predicted_present = arrays["band_probability"].mean(0)[:, solvent_index, 1] >= 0.5
    predicted_class = arrays["ct_probability"].mean(0)[:, solvent_index].argmax(-1)
    pred = np.where(predicted_present, predicted_class, 4)
    y, pred = y[eligible], pred[eligible]
    labels = list(range(5))
    return {"classes": [*C.CT_CLASSES, "no_qualifying_visible_band"],
            "n": len(y), "excluded_visible_missing_ct": int((present & ~ct_mask).sum()),
            "reference_counts": np.bincount(y, minlength=5),
            "accuracy": accuracy_score(y, pred),
            "macro_f1_five_classes": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
            "per_class_f1": f1_score(y, pred, labels=labels, average=None, zero_division=0),
            "confusion_matrix": confusion_matrix(y, pred, labels=labels),
            "definition": "Wrong/missed/false-positive visible-band decisions count as errors; distinct five-class task, not directly comparable to four-class conditional macro-F1."}


# Average the ensemble's energy predictions, compare them with reference energies and compute the
# variance across members.
def evaluate_arrays(arrays, variance_scale):
    ep = arrays["energy_prediction"].mean(0)
    ey = arrays["energy_target"]
    result = {"n_molecules": len(ey), "secondary_legacy_definitions": _neural_secondary(arrays), "solvents": {}}
    for s, solvent in enumerate(C.SOLVENTS):
        residual = ep[:, s] - ey[:, s]
        variance = np.asarray(arrays["energy_prediction"][:, :, s], dtype=float).var(0)
        uncertainty = {}
        # Translate ensemble spread into intervals, both raw and with the supplied calibration. Count
        # how often each interval contains the reference.
        for name, scale in (("raw", 1.0), ("original_validation_scaled", variance_scale)):
            std = np.sqrt(np.maximum(variance, 0.0) * scale)
            uncertainty[name] = {"coverage_68": float(np.mean(np.abs(residual) <= std)),
                                 "coverage_95": float(np.mean(np.abs(residual) <= 1.96 * std)),
                                 "mean_95_interval_width_eV": float(np.mean(3.92 * std))}
        lp = arrays["logf_prediction"].mean(0)[:, s]
        ly = arrays["logf_target"][:, s]
        # Assemble the solvent-specific property scores and return the report.
        result["solvents"][solvent] = {
            "energy_mae_eV": float(np.mean(np.abs(residual))),
            "energy_by_state": state_metrics(ey[:, s], ep[:, s]),
            "logf_by_state": state_metrics(ly, lp),
            "raw_f_by_state": state_metrics(np.expm1(ly), np.expm1(lp)),
            "raw_f_ensemble_definition": "expm1(mean member log1p predictions), consistent with released ensemble",
            "end_to_end_ct": end_to_end_ct(arrays, s), "uncertainty": uncertainty}
    result["state_index_solvent_shift"] = state_metrics(ey[:, 1] - ey[:, 0], ep[:, 1] - ep[:, 0])
    return finite_json(result)
