"""Training-only constants and oracle spectral controls for validation context."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from revision.descriptor_baselines import target_arrays
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.metrics import gaussian_spectrum

PROTOCOL = "revision/protocol_trivial_baselines.json"
AMENDMENT = "revision/protocol_trivial_baselines_missing_label.json"
CONTINUOUS = ("energy", "logf", "peak_energy", "peak_logf", "peak_logwidth", "nto", "raw_f")
GRID = np.linspace(0.5, 8.0, 256)
SIGMA = 0.2


def masked_mean(y, mask):
    if y.ndim != 3 or y.shape != mask.shape or mask.dtype != bool:
        raise ValueError("Expected matched molecule/environment/output arrays")
    if not np.isfinite(y[mask]).all():
        raise ValueError("Nonfinite unmasked target")
    count = mask.sum(0)
    mean = np.divide(np.where(mask, y, 0.).sum(0), count,
                     out=np.full(y.shape[1:], np.nan), where=count > 0)
    return mean, count


def confusion(y, p, nclasses):
    y, p = np.asarray(y), np.asarray(p)
    if (y.ndim != 1 or y.shape != p.shape or not np.isfinite(y).all()
            or not np.isfinite(p).all() or np.any(y != y.astype(int))
            or np.any(p != p.astype(int)) or np.any(y < 0) or np.any(y >= nclasses)
            or np.any(p < 0) or np.any(p >= nclasses)):
        raise ValueError("Invalid classification labels")
    matrix = np.bincount(y.astype(int) * nclasses + p.astype(int),
                         minlength=nclasses ** 2).reshape(nclasses, nclasses)
    tp, reference, predicted = matrix.diagonal(), matrix.sum(1), matrix.sum(0)
    f1 = np.divide(2 * tp, reference + predicted, out=np.zeros(nclasses), where=reference + predicted > 0)
    precision = np.divide(tp, predicted, out=np.full(nclasses, np.nan), where=predicted > 0)
    recall = np.divide(tp, reference, out=np.full(nclasses, np.nan), where=reference > 0)
    return {"n": len(y), "reference_counts": reference, "predicted_counts": predicted,
            "confusion_matrix": matrix, "accuracy": float(tp.sum() / len(y)) if len(y) else None,
            "macro_f1": float(f1.mean()) if len(y) else None, "per_class_f1": f1,
            "per_class_precision": precision, "per_class_recall": recall}


def majority(y, nclasses):
    counts = confusion(y, y, nclasses)["reference_counts"]
    return (int(counts.argmax()) if counts.sum() else None), counts


def regression(y, mask, prediction):
    # Reuse the same values across the requested dimensions so they line up with the entries being
    # compared.
    p = np.broadcast_to(prediction, y.shape)
    valid = mask & np.isfinite(p)
    if not np.isfinite(y[mask]).all():
        raise ValueError("Nonfinite unmasked reference")

    def score(t, v):
        d = v - t
        denom = np.sum((t - t.mean()) ** 2) if len(t) else 0.
        return {"n": len(t), "mae": np.abs(d).mean() if len(t) else None,
                "rmse": np.sqrt(np.mean(d ** 2)) if len(t) else None,
                "signed_error": d.mean() if len(t) else None,
                "r2": 1 - np.sum(d ** 2) / denom if len(t) > 1 and denom > 0 else None}

    pooled = score(y[valid], p[valid])
    rows = [dict(output=i + 1, **score(y[:, i][valid[:, i]], p[:, i][valid[:, i]])) for i in range(y.shape[1])]
    return {"pooled": pooled, "by_output": rows, "unsupported_labels": int((mask & ~np.isfinite(p)).sum())}


def spectrum_scores(prediction, reference):
    if prediction.shape != reference.shape or prediction.ndim != 2:
        raise ValueError("Matched spectra required")
    if not np.isfinite(prediction).all() or not np.isfinite(reference).all() or np.any(reference < 0) or np.any(prediction < 0):
        raise ValueError("Invalid spectra")
    cosine = (prediction * reference).sum(1) / (np.linalg.norm(prediction, axis=1) * np.linalg.norm(reference, axis=1) + 1e-12)
    iae = np.abs(prediction - reference).sum(1) / (reference.sum(1) + 1e-12)
    return cosine, iae


def spectrum(E, f):
    if E.shape != f.shape or E.ndim != 2 or E.shape[1] != 30:
        raise ValueError("Spectra require all30 matching state outputs")
    if not np.isfinite(E).all() or not np.isfinite(f).all() or np.any(f < 0) or np.any(f > 1e6):
        raise ValueError("Invalid transition data; no silent clipping")
    return gaussian_spectrum(E, f, GRID, SIGMA)


def mean_spectrum(E, f, batch=256):
    if len(E) == 0 or batch < 1:
        raise ValueError("Nonempty training set and positive batch required")
    total = np.zeros(len(GRID), dtype=np.float64)
    for start in range(0, len(E), batch):
        total += spectrum(E[start:start + batch], f[start:start + batch]).sum(0)
    return total / len(E)


def targets(table, families):
    result = {name: target_arrays(table, name) for name in families}
    logf, mask = result["logf"]
    if not mask.all() or np.any(logf < 0):
        raise ValueError("Complete finite30-state logf labels required")
    # Undo the log(1 + x) transform before working in the original units.
    result["raw_f"] = (np.expm1(logf), mask.copy())
    return result


def ct_labels(data, s, end_to_end=False):
    y, mask = data["ct"]
    visible = data["band"][0][:, s, 1].astype(bool)
    defined = mask[:, s, 0]
    if np.any(defined & ~visible):
        raise ValueError("CT annotation without qualifying visible band")
    eligible = ~visible | defined if end_to_end else defined
    labels = np.where(visible, y[:, s, 0], 4) if end_to_end else y[:, s, 0]
    return labels[eligible].astype(int), eligible, int((visible & ~defined).sum())


def fit(training):
    fitted = {"continuous": {}, "classification": {}, "spectra": {}}
    for name in CONTINUOUS:
        mean, count = masked_mean(*training[name])
        fitted["continuous"][name] = {"mean": mean, "counts": count}
    energy = training["energy"][0]
    paired = training["energy"][1][:, 1] & training["energy"][1][:, 0]
    shift, counts = masked_mean((energy[:, 1] - energy[:, 0])[:, None], paired[:, None])
    fitted["shift_mean"], fitted["shift_counts"] = shift[0], counts[0]
    for s, solvent in enumerate(C.SOLVENTS):
        ct, _, _ = ct_labels(training, s)
        end, _, missing = ct_labels(training, s, True)
        ct_major, ct_counts = majority(ct, 4)
        end_major, end_counts = majority(end, 5)
        band = [majority(training["band"][0][:, s, i], 2) for i in range(3)]
        fitted["classification"][solvent] = {
            "ct_majority": ct_major, "ct_counts": ct_counts,
            "end_to_end_majority": end_major, "end_to_end_counts": end_counts,
            "visible_without_ct": missing, "band_majority": [x[0] for x in band],
            "band_counts": [x[1] for x in band]}
        f = training["raw_f"][0][:, s]
        amplitude = float(f.mean())
        if amplitude <= 0:
            raise ValueError("Uniform training intensity must be positive")
        complete = training["energy"][1][:, s].all(-1) & training["raw_f"][1][:, s].all(-1)
        fitted["spectra"][solvent] = {"uniform_f": amplitude,
            "complete_training_spectra": int(complete.sum()),
            "excluded_incomplete_training_spectra": int((~complete).sum()),
            "training_average": mean_spectrum(energy[complete, s], f[complete])}
    return fitted


def evaluate(validation, fitted):
    if not validation["energy"][1].all() or not validation["logf"][1].all():
        raise ValueError("Validation spectra require all30 finite energy/logf labels")
    result, arrays = {"solvents": {}, "ct_classes": list(C.CT_CLASSES),
                      "end_to_end_classes": [*C.CT_CLASSES, "no_qualifying_visible_band"]}, {}
    for s, solvent in enumerate(C.SOLVENTS):
        block = {"regression_training_mean": {}, "band": {}}
        for name in CONTINUOUS:
            y, mask = validation[name]
            mean = fitted["continuous"][name]["mean"][s]
            block["regression_training_mean"][name] = regression(y[:, s], mask[:, s], mean)
        classes = fitted["classification"][solvent]
        for end, name in ((False, "ct_conditional"), (True, "ct_end_to_end")):
            y, eligible, missing = ct_labels(validation, s, end)
            majority_label = classes["end_to_end_majority" if end else "ct_majority"]
            if majority_label is None:
                raise ValueError("No training class support")
            block[name] = confusion(y, np.full(len(y), majority_label), 5 if end else 4)
            block[name]["training_majority_class"] = majority_label
            block[name]["excluded_visible_without_ct"] = missing
            if end:
                joint = classes["ct_majority"] if classes["band_majority"][1] == 1 else 4
                block["ct_end_to_end_two_head_majority"] = confusion(y, np.full(len(y), joint), 5)
        for i, region in enumerate(C.REGIONS):
            y = validation["band"][0][:, s, i]
            block["band"][region] = {}
            for name, label in (("training_majority", classes["band_majority"][i]), ("always_present", 1)):
                score = confusion(y, np.full(len(y), label), 2)
                score.update(positive_f1=score["per_class_f1"][1],
                             specificity=score["per_class_recall"][0])
                block["band"][region][name] = score
        E, f = validation["energy"][0][:, s], validation["raw_f"][0][:, s]
        actual = spectrum(E, f)
        controls = {"exact_TDDFT_energies_uniform_training_f_oracle": spectrum(E, np.full_like(f, fitted["spectra"][solvent]["uniform_f"])),
                    "single_training_average_spectrum": np.broadcast_to(fitted["spectra"][solvent]["training_average"], actual.shape)}
        block["spectrum"] = {"n": len(E), "reference_norm_le_1e_minus12": int((np.linalg.norm(actual, axis=1) <= 1e-12).sum()),
                              "reference_area_sum_le_1e_minus12": int((actual.sum(1) <= 1e-12).sum())}
        for name, curve in controls.items():
            cosine, iae = spectrum_scores(curve, actual)
            block["spectrum"][name] = {"cosine": cosine.mean(), "iae": iae.mean()}
            arrays[f"{solvent}__{name}__cosine"] = cosine
            arrays[f"{solvent}__{name}__iae"] = iae
        result["solvents"][solvent] = block
    shift = validation["energy"][0][:, 1] - validation["energy"][0][:, 0]
    result["state_index_solvent_shift"] = {
        "zero": regression(shift, np.isfinite(shift), np.zeros(30)),
        "training_mean": regression(shift, np.isfinite(shift), fitted["shift_mean"])}
    return finite_json(result), arrays


def context(root):
    protocol_path = root / PROTOCOL
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or sha256_file(protocol_path) != sha256_file(C.REPO_ROOT / PROTOCOL):
        raise ValueError("Wrong project or protocol differs from frozen source")
    protocol = json.loads(protocol_path.read_text())
    if protocol["test_inference_authorized"] or protocol["held_domain_inference_authorized"]:
        raise ValueError("This implementation is validation-only")
    if (protocol["states"] != 30 or protocol["solvents"] != list(C.SOLVENTS)
            or protocol["spectrum"]["grid_eV"] != [float(GRID[0]), float(GRID[-1])]
            or protocol["spectrum"]["grid_points"] != len(GRID)
            or protocol["spectrum"]["sigma_eV"] != SIGMA):
        raise ValueError("Baseline scope/grid differs from frozen definition")
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / AMENDMENT) != sha256_file(C.REPO_ROOT / AMENDMENT):
        raise ValueError("Missing-label amendment differs from frozen source")
    amendment = json.loads((root / AMENDMENT).read_text())
    if (amendment["parent_protocol_sha256"] != sha256_file(protocol_path)
            or amendment["test_inference_authorized"] or amendment["held_domain_inference_authorized"]):
        raise ValueError("Wrong missing-label amendment/scope")
    # Verify that the inputs are the same files used to define this calculation.
    for name, digest in protocol["input_sha256"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("Changed development input: " + name)
    table, split = load_development(root)
    if ({p: object_sha256(split[p]) for p in ("train", "val")} != protocol["ids_sha256"]
            or {p: len(split[p]) for p in ("train", "val")} != protocol["counts"]):
        raise ValueError("Wrong development partitions")
    energy, mask = target_arrays(table.loc[split["train"]], "energy")
    missing = [{"id": split["train"][i], "solvent": C.SOLVENTS[s], "state": k + 1}
               for i, s, k in np.argwhere(~mask)]
    if missing != amendment["missing_training_state_energy"]:
        raise ValueError("Missing-label evidence differs from frozen amendment")
    return protocol, table, split


def main(args):
    root = args.project_root.resolve()
    source = C.REPO_ROOT / "source_manifest.json"
    verify_snapshot(root, C.REPO_ROOT.name, sha256_file(source))
    if git_is_dirty(C.REPO_ROOT):
        raise ValueError("Clean immutable execution required")
    protocol, table, split = context(root)
    out = root / "revision/results/trivial_baselines_validation"
    if out.exists():
        raise ValueError("Refusing to overwrite baseline results")
    start = time.monotonic()
    training = targets(table.loc[split["train"]], protocol["families"])
    fitted = fit(training)
    validation = targets(table.loc[split["val"]], protocol["families"])
    metrics, arrays = evaluate(validation, fitted)
    out.mkdir()
    for name, value in (("fitted_constants.json", fitted), ("metrics.json", metrics)):
        (out / name).write_text(json.dumps(finite_json(value), indent=2, allow_nan=False) + "\n")
    np.savez_compressed(out / "per_complex_spectrum_scores.npz", molecule_ids=np.asarray(split["val"]), **arrays)
    record = {"status": "computed_pending_independent_audit", "scope": "validation_only",
              "test_data_used": False, "held_domain_targets_used": False,
              "protocol_sha256": sha256_file(root / PROTOCOL), "ids_sha256": protocol["ids_sha256"],
              "missing_label_amendment_sha256": sha256_file(root / AMENDMENT),
              "input_sha256": protocol["input_sha256"], "source_manifest_sha256": sha256_file(source),
              "runtime": runtime_manifest(C.REPO_ROOT), "elapsed_seconds": time.monotonic() - start,
              "outputs_sha256": {p.name: sha256_file(p) for p in out.iterdir()}}
    (out / "manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": record["status"], "out": str(out), "seconds": record["elapsed_seconds"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    main(parser.parse_args())
