"""Independent sklearn/state-sum checks and full cross-runtime metric replay."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score

from revision.audit_trivial_baselines import independent_spectra
from revision.audit_xtb_ensemble import close
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.model_baseline_comparison import (AVERAGE, BASELINE, LEARNED, ORACLE, OUTPUT, PROTOCOL,
    UNIFORM, context, ensemble, evaluate, load_run)
from revision.trivial_baselines import CONTINUOUS, targets
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, runtime_manifest, sha256_file


def check_regression(y, mask, p, record):
    for label, truth, predicted in [("pooled", y[mask], p[mask])] + [
            (i, y[:, i][mask[:, i]], p[:, i][mask[:, i]]) for i in range(y.shape[1])]:
        row = record["pooled"] if label == "pooled" else record["by_output"][label]
        if row["n"] != len(truth):
            raise ValueError("Wrong regression denominator")
        if len(truth):
            close(row["mae"], mean_absolute_error(truth, predicted))
            close(row["rmse"], np.sqrt(mean_squared_error(truth, predicted)))
            close(row["signed_error"], np.mean(predicted - truth))
            if len(truth) > 1 and np.var(truth) > 0:
                close(row["r2"], r2_score(truth, predicted, force_finite=False))
            elif row["r2"] is not None:
                raise ValueError("Constant/singleton target R2 must be undefined")
        elif any(row[key] is not None for key in ("mae", "rmse", "signed_error", "r2")):
            raise ValueError("Unsupported target scored")


def check_classification(y, p, nclasses, record):
    labels = np.arange(nclasses)
    matrix = confusion_matrix(y, p, labels=labels)
    np.testing.assert_array_equal(record["confusion_matrix"], matrix)
    np.testing.assert_array_equal(record["reference_counts"], matrix.sum(1))
    np.testing.assert_array_equal(record["predicted_counts"], matrix.sum(0))
    if record["n"] != len(y):
        raise ValueError("Wrong classification denominator")
    close(record["accuracy"], np.mean(y == p) if len(y) else None)
    f1 = f1_score(y, p, labels=labels, average=None, zero_division=0)
    close(record["per_class_f1"], f1.tolist())
    close(record["macro_f1"], float(f1.mean()) if len(y) else None)
    for k in labels:
        precision = matrix[k, k] / matrix[:, k].sum() if matrix[:, k].sum() else None
        recall = matrix[k, k] / matrix[k].sum() if matrix[k].sum() else None
        close(record["per_class_precision"][k], precision)
        close(record["per_class_recall"][k], recall)


def independent_checks(validation, prediction, fitted, report, scores):
    for s, solvent in enumerate(C.SOLVENTS):
        block = report["solvents"][solvent]
        for name in CONTINUOUS:
            y, mask = validation[name]
            check_regression(y[:, s], mask[:, s], prediction[name + "_prediction"][:, s], block["regression"][name])
        visible = validation["band"][0][:, s, 1] == 1
        defined = validation["ct"][1][:, s, 0]
        ct = prediction["ct_probability"][:, s].argmax(-1)
        for end, key in ((False, "ct_conditional"), (True, "ct_end_to_end")):
            eligible = (defined | ~visible) if end else defined
            truth = validation["ct"][0][:, s, 0].copy()
            pred = ct.copy()
            if end:
                truth[~visible] = 4
                pred[prediction["band_probability"][:, s, 1] < .5] = 4
            check_classification(truth[eligible].astype(int), pred[eligible], 5 if end else 4, block[key])
            if block[key]["excluded_visible_without_ct"] != int((visible & ~defined).sum()):
                raise ValueError("Wrong CT exclusion count")
        for i, region in enumerate(C.REGIONS):
            truth = validation["band"][0][:, s, i].astype(int)
            pred = (prediction["band_probability"][:, s, i] >= .5).astype(int)
            check_classification(truth, pred, 2, block["band"][region])
            close(block["band"][region]["positive_f1"], block["band"][region]["per_class_f1"][1])
            close(block["band"][region]["specificity"], block["band"][region]["per_class_recall"][0])
        E, f = validation["energy"][0][:, s], validation["raw_f"][0][:, s]
        reference = independent_spectra(E, f)
        Ep, fp = prediction["energy_prediction"][:, s], prediction["raw_f_prediction"][:, s]
        uniform = np.full_like(f, fitted["spectra"][solvent]["uniform_f"])
        controls = {LEARNED: independent_spectra(Ep, fp), UNIFORM: independent_spectra(Ep, uniform),
                    ORACLE: independent_spectra(E, uniform),
                    AVERAGE: np.broadcast_to(fitted["spectra"][solvent]["training_average"], reference.shape)}
        for name, curve in controls.items():
            cos = np.einsum("ij,ij->i", curve, reference) / (np.sqrt(np.einsum("ij,ij->i", curve, curve)) *
                  np.sqrt(np.einsum("ij,ij->i", reference, reference)) + 1e-12)
            iae = np.abs(curve - reference).sum(1) / (reference.sum(1) + 1e-12)
            for metric, values in (("cosine", cos), ("iae", iae)):
                np.testing.assert_allclose(scores[f"{solvent}__{name}__{metric}"], values, atol=1e-12, rtol=1e-12)
                close(block["spectrum"]["curves"][name][metric], values.mean())
    E, Ep = validation["energy"][0], prediction["energy_prediction"]
    shift = E[:, 1] - E[:, 0]
    check_regression(shift, np.isfinite(shift), Ep[:, 1] - Ep[:, 0], report["state_index_solvent_shift"])


def main(args):
    root = args.project_root.resolve()
    protocol, bp, table, split, groups = context(root)
    folder = root / OUTPUT
    out = folder / ("native_audit.json" if args.native else "local_audit.json")
    source_hash = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source_hash)
    if out.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("No audit overwrite; clean execution required")
    record = json.loads((folder / "manifest.json").read_text())
    if (record["scope"] != "saved_validation_only" or record["test_data_used"] or record["held_domain_targets_used"]
            or record["new_model_inference"] or record["status"] != "computed_pending_independent_audit"
            or record["source_manifest_sha256"] != source_hash or record["runtime"]["git_dirty"]
            or record["protocol_sha256"] != sha256_file(root / PROTOCOL) or record["ids_sha256"] != bp["ids_sha256"]
            or record["input_sha256"] != protocol["input_sha256"] or record["runs"] != protocol["runs"]
            or set(record["outputs_sha256"]) != {"metrics.json", "per_complex_spectrum_scores.npz"}):
        raise ValueError("Comparison provenance mismatch")
    for name, digest in record["outputs_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError("Changed comparison artifact")
    if not args.native:
        native = json.loads((folder / "native_audit.json").read_text())
        if native["status"] != "passed" or native["manifest_sha256"] != sha256_file(folder / "manifest.json"):
            raise ValueError("Missing/different native audit")
    fitted = json.loads((root / BASELINE / "fitted_constants.json").read_text())
    validation = targets(table.loc[split["val"]], bp["families"])
    reports = json.loads((folder / "metrics.json").read_text())
    baseline = json.loads((root / BASELINE / "metrics.json").read_text())
    if set(reports) != set(protocol["runs"]):
        raise ValueError("Missing/unexpected model condition")
    with np.load(folder / "per_complex_spectrum_scores.npz", allow_pickle=False) as saved:
        if saved["molecule_ids"].tolist() != split["val"]:
            raise ValueError("Wrong saved molecule order")
        expected_keys = {"molecule_ids"}
        for name in protocol["runs"]:
            arrays = load_run(root, name, protocol, table, split["val"])
            pred = ensemble(arrays)
            report, scores = evaluate(validation, pred, fitted, groups, protocol["bootstrap"])
            close(reports[name], report)
            for key, values in scores.items():
                expected_keys.add(f"{name}__{key}")
                np.testing.assert_allclose(saved[f"{name}__{key}"], values, atol=1e-12, rtol=1e-12)
            independent_checks(validation, pred, fitted, report, scores)
            for solvent in C.SOLVENTS:
                for control in (ORACLE, AVERAGE):
                    close(report["solvents"][solvent]["spectrum"]["curves"][control], baseline["solvents"][solvent]["spectrum"][control])
            print("Audited " + name, flush=True)
        if set(saved.files) != expected_keys:
            raise ValueError("Unexpected per-complex artifact keys")
    receipt = {"status": "passed", "scope": "saved_validation_only", "new_test_evaluation": False,
               "new_model_inference": False, "held_domain_targets_used": False,
               "manifest_sha256": sha256_file(folder / "manifest.json"), "source_manifest_sha256": source_hash,
               "protocol_sha256": sha256_file(root / PROTOCOL), "outputs_sha256": record["outputs_sha256"],
               "n_validation_molecules": len(split["val"]), "state_count": 30, "models": list(protocol["runs"]),
               "checks": "All5 members, labels/masks and IDs; all-family sklearn regression, confusion/F1, independent30-state Gaussian sums; training-only oracle/average controls match audited baseline. Full metric/bootstrap replay within1e-12. Bootstrap interval algorithm replayed, not independently reimplemented here.",
               "runtime": runtime_manifest(C.REPO_ROOT)}
    out.write_text(json.dumps(finite_json(receipt), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    main(parser.parse_args())
