"""Secondary metrics with reference masks and training-only support decisions."""

import numpy as np

from revision.evaluation import finite_json
from revision.generalization_prediction_arrays import scored_mask
from revision.generalization_regression_metrics import matrix_metrics, regression_metrics
from revision.trivial_baselines import confusion, spectrum, spectrum_scores
from revision.uncertainty_diagnostics import coverage, rank_correlation
from tmqmg_es import config as C

SOLVENTS = ("gasphase", "acetone")


def probabilities(values, support, n, width, classes):
    values, support = np.asarray(values), np.asarray(support)
    if values.shape != (n, 2, width, classes) or support.shape != (2, width) or support.dtype != bool:
        raise ValueError("Probability/support axes changed")
    # Reuse the same values across the requested dimensions so they line up with the entries being
    # compared.
    checked = np.broadcast_to(support[None, ..., None], values.shape)
    if (not np.isfinite(values[checked]).all() or (values[checked] < 0).any()
            or (values[checked] > 1).any()):
        raise ValueError("Invalid supported probabilities")
    totals = values.sum(-1)[np.broadcast_to(support[None], values.shape[:-1])]
    if not np.allclose(totals, 1, rtol=1e-6, atol=1e-6):
        raise ValueError("Supported probabilities do not sum to one")
    return values


def class_report(y, predicted, reference, supported, classes):
    y, predicted, reference = np.asarray(y), np.asarray(predicted), np.asarray(reference)
    if y.ndim != 1 or predicted.shape != y.shape or reference.shape != y.shape or reference.dtype != bool:
        raise ValueError("Classification axes changed")
    if not isinstance(supported, (bool, np.bool_)):
        raise ValueError("Training support must be boolean")
    counts = confusion(y[reference], y[reference], classes)["reference_counts"]
    mask = reference & supported
    result = confusion(y[mask], predicted[mask], classes)
    result.update(reference_valid_n=int(reference.sum()), unsupported_reference_n=int((reference & (not bool(supported))).sum()),
                  reference_valid_class_counts=counts,
                  reference_valid_priors=counts / counts.sum() if counts.sum() else np.full(classes, np.nan),
                  training_supported=bool(supported))
    return finite_json(result)


def classification_metrics(targets, masks, families):
    ct, band = np.asarray(targets["ct"]), np.asarray(targets["band"])
    cm, bm = np.asarray(masks["ct"]), np.asarray(masks["band"])
    cs, bs = families["ct"]["support"], families["band"]["support"]
    if ct.shape != (len(ct), 2, 1) or band.shape != (len(ct), 2, 3):
        raise ValueError("Classification target axes changed")
    scored_mask(ct, cm, cs)
    scored_mask(band, bm, bs)
    cp = probabilities(families["ct"]["mean"], cs, len(ct), 1, 4).argmax(-1)[..., 0]
    bp = probabilities(families["band"]["mean"], bs, len(ct), 3, 2)[..., 1] >= .5
    result = {"solvents": {}, "ct_classes": ["ddT", "LLCT", "MLCT", "LMCT"],
              "end_to_end_fifth_class": "no_qualifying_visible_band"}
    for s, solvent in enumerate(SOLVENTS):
        visible = band[:, s, 1] == 1
        if np.any(cm[:, s, 0] & (~bm[:, s, 1] | ~visible)):
            raise ValueError("CT annotation without known qualifying visible band")
        conditional = class_report(ct[:, s, 0], cp[:, s], cm[:, s, 0], cs[s, 0], 4)
        eligible = bm[:, s, 1] & (~visible | cm[:, s, 0])
        reference = np.where(visible, ct[:, s, 0], 4)
        predicted = np.where(bp[:, s, 1], cp[:, s], 4)
        # Both heads must be trained, irrespective of what a model predicts.
        joint = class_report(reference, predicted, eligible, cs[s, 0] & bs[s, 1], 5)
        bands = {}
        for j, region in enumerate(C.REGIONS):
            row = class_report(band[:, s, j], bp[:, s, j].astype(int), bm[:, s, j], bs[s, j], 2)
            row.update(positive_f1=row["per_class_f1"][1], specificity=row["per_class_recall"][0])
            bands[region] = row
        result["solvents"][solvent] = {"ct_conditional": conditional, "ct_model_gated": joint,
            "excluded_visible_without_ct": int((bm[:, s, 1] & visible & ~cm[:, s, 0]).sum()),
            "unknown_visible_band_reference": int((~bm[:, s, 1]).sum()), "band": bands}
    return result


def raw_f(values, mask):
    values, mask = np.asarray(values, dtype=np.float64), np.asarray(mask)
    if values.shape != mask.shape or mask.dtype != bool or not np.isfinite(values[mask]).all() or (values[mask] < 0).any():
        raise ValueError("Invalid supported log oscillator strength")
    result = np.full(values.shape, np.nan)
    with np.errstate(over="ignore"):
        # Undo the log(1 + x) transform before working in the original units.
        result[mask] = np.expm1(values[mask])
    if not np.isfinite(result[mask]).all():
        raise ValueError("Oscillator-strength transform overflow; no clipping")
    return result


def raw_f_metrics(target, mask, log_prediction, support):
    eligible = scored_mask(target, mask, support)
    return regression_metrics(raw_f(target, mask), mask, raw_f(log_prediction, eligible), support)


def solvent_shift_metrics(target, mask, prediction, support):
    target, prediction = np.asarray(target), np.asarray(prediction)
    scored = scored_mask(target, mask, support)
    if target.shape[-1] != 30 or prediction.shape != target.shape or not np.isfinite(prediction[scored]).all():
        raise ValueError("Invalid state-index solvent-shift inputs")
    # A measured shift needs a reference in both solvents. Keep that same molecule and state on both
    # sides of the subtraction.
    reference = mask[:, 0] & mask[:, 1]
    valid = scored[:, 0] & scored[:, 1]
    actual = target[:, 1].astype(float) - target[:, 0].astype(float)
    predicted = prediction[:, 1].astype(float) - prediction[:, 0].astype(float)
    return {"definition": "acetone minus gasphase at the same energy-ranked state index; not character-tracked",
            "reference_counts": reference.sum(0).tolist(), "scored_counts": valid.sum(0).tolist(),
            "model": matrix_metrics(actual, predicted, valid),
            "zero_shift": matrix_metrics(actual, np.zeros_like(actual), valid)}


def energy_uncertainty(target, mask, members, support, ids, variance_scale):
    members = np.asarray(members, dtype=np.float64)
    eligible = scored_mask(target, mask, support)
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if (np.shape(target) != (len(ids), 2, 30) or members.shape != (5, len(ids), 2, 30)
            or len(set(ids)) != len(ids) or any(not isinstance(i, str) or not i for i in ids)
            or not np.isfinite(members[:, eligible]).all() or not np.isfinite(variance_scale) or variance_scale <= 0):
        raise ValueError("Invalid uncertainty inputs or frozen variance scale")
    mean, variance = members.mean(0), members.var(0, ddof=0)
    error, std = np.abs(mean - target), np.sqrt(variance)
    if not np.isfinite(error[eligible]).all() or not np.isfinite(std[eligible]).all():
        raise ValueError("Uncertainty arithmetic overflow")
    result = {"frozen_variance_scale": float(variance_scale), "member_variance_ddof": 0,
              "variance_floor_applied_at_evaluation": False, "solvents": {}}
    ids = np.asarray(ids)
    for s, solvent in enumerate(SOLVENTS):
        valid = eligible[:, s]
        block = {"reference_counts": mask[:, s].sum(0).tolist(), "scored_counts": valid.sum(0).tolist(), "intervals": {}}
        for label, factor in (("raw", 1.), ("frozen_validation_scaled", np.sqrt(variance_scale))):
            def score(selected):
                e, sigma = error[:, s][selected], std[:, s][selected] * factor
                return coverage(e, sigma) if len(e) else {"n": 0, "coverage_68": None, "coverage_95": None,
                                                         "mean_95_full_width_eV": None, "zero_std_count": 0}
            block["intervals"][label] = {"pooled": score(valid), "by_state": []}
            for j in range(30):
                selected = np.zeros_like(valid)
                selected[:, j] = valid[:, j]
                block["intervals"][label]["by_state"].append(score(selected))
        for label, cols in (("molecule_mean30", slice(None)), ("s1", slice(0, 1))):
            selected = valid[:, cols]
            count = selected.sum(-1)
            keep = count > 0
            err = np.where(selected, error[:, s, cols], 0).sum(-1)[keep] / count[keep]
            spread = np.where(selected, std[:, s, cols], 0).sum(-1)[keep] / count[keep]
            order = np.lexsort((ids[keep], spread))
            bins = [{"bin": i + 1, "n": len(ix), "mae_eV": float(err[ix].mean()) if len(ix) else None,
                     "mean_raw_std_eV": float(spread[ix].mean()) if len(ix) else None}
                    for i, ix in enumerate(np.array_split(order, 10))]
            block[label] = {"n": int(keep.sum()), "spearman_error_spread": rank_correlation(spread, err),
                            "equal_count_spread_bins": bins, "tie_break": "lexicographic molecule ID"}
        result["solvents"][solvent] = block
    return result


def spectrum_metrics(targets, masks, families, fitted_spectra=None):
    energy, logf = np.asarray(targets["energy"]), np.asarray(targets["logf"])
    es, fs = families["energy"]["support"], families["logf"]["support"]
    ev, fv = scored_mask(energy, masks["energy"], es), scored_mask(logf, masks["logf"], fs)
    if energy.shape != logf.shape or energy.shape[-1] != 30:
        raise ValueError("Spectra require all30 state axes")
    result = {"solvents": {}, "grid_eV": [.5, 8.], "grid_points": 256, "sigma_eV": .2}
    for s, solvent in enumerate(SOLVENTS):
        reference = (masks["energy"][:, s] & masks["logf"][:, s]).all(-1)
        valid = (ev[:, s] & fv[:, s]).all(-1)
        block = {"reference_complete_n": int(reference.sum()), "scored_n": int(valid.sum()),
                 "unsupported_complete_n": int((reference & ~valid).sum()), "curves": {}}
        if valid.any():
            e, lf = energy[valid, s], logf[valid, s]
            ep, lp = families["energy"]["mean"][valid, s], families["logf"]["mean"][valid, s]
            true = spectrum(e, raw_f(lf, np.ones(lf.shape, bool)))
            curves = {"model_energies_learned_f": spectrum(ep, raw_f(lp, np.ones(lp.shape, bool)))}
            if fitted_spectra is not None:
                fitted = fitted_spectra[solvent]
                uniform, average = fitted["uniform_f"], np.asarray(fitted["training_average"])
                if not np.isfinite(uniform) or uniform <= 0 or average.shape != (256,):
                    raise ValueError("Invalid training-only spectral constants")
                amplitude = np.full(e.shape, uniform)
                curves.update(model_energies_uniform_training_f=spectrum(ep, amplitude),
                              exact_TDDFT_energies_uniform_training_f_oracle=spectrum(e, amplitude),
                              single_training_average_spectrum=np.broadcast_to(average, true.shape))
            block.update(reference_norm_le_1e_minus12=int((np.linalg.norm(true, axis=1) <= 1e-12).sum()),
                         reference_area_sum_le_1e_minus12=int((true.sum(1) <= 1e-12).sum()))
            for name, curve in curves.items():
                cosine, iae = spectrum_scores(curve, true)
                block["curves"][name] = {"cosine": float(cosine.mean()), "iae": float(iae.mean())}
        result["solvents"][solvent] = block
    return result
