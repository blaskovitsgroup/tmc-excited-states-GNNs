"""Independent arithmetic and cross-runtime replay of validation baselines."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score

from revision.audit_xtb_ensemble import close
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.trivial_baselines import AMENDMENT, CONTINUOUS, GRID, PROTOCOL, SIGMA, context, ct_labels, evaluate, fit, targets
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, runtime_manifest, sha256_file


def independent_spectra(E, f):
    result = np.zeros((len(E), len(GRID)))
    for state in range(30):
        result += f[:, state, None] * np.exp(-0.5 * ((GRID[None, :] - E[:, state, None]) / SIGMA) ** 2)
    return result


def independent_checks(training, validation, fitted, metrics, scores):
    for name in CONTINUOUS:
        y, mask = training[name]
        expected = np.full(y.shape[1:], np.nan)
        for s in range(2):
            for k in range(y.shape[2]):
                values = y[:, s, k][mask[:, s, k]]
                if len(values):
                    expected[s, k] = math.fsum(map(float, values)) / len(values)
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(fitted["continuous"][name]["mean"], expected, atol=1e-12, rtol=1e-12, equal_nan=True)
        np.testing.assert_array_equal(fitted["continuous"][name]["counts"], mask.sum(0))
        for s, solvent in enumerate(C.SOLVENTS):
            yv, mv = validation[name]
            rows = metrics["solvents"][solvent]["regression_training_mean"][name]["by_output"]
            for k in range(yv.shape[2]):
                yy = yv[:, s, k][mv[:, s, k]]
                if len(yy) and np.isfinite(expected[s, k]):
                    pp = np.full(len(yy), expected[s, k])
                    close(rows[k]["mae"], mean_absolute_error(yy, pp))
                    close(rows[k]["rmse"], math.sqrt(mean_squared_error(yy, pp)))
                    if len(yy) > 1 and np.var(yy) > 0:
                        close(rows[k]["r2"], r2_score(yy, pp, force_finite=False))
    for s, solvent in enumerate(C.SOLVENTS):
        f, E = training["raw_f"][0][:, s], training["energy"][0][:, s]
        close(fitted["spectra"][solvent]["uniform_f"], math.fsum(map(float, f.flat)) / f.size)
        complete = np.isfinite(E).all(1) & np.isfinite(f).all(1)
        if fitted["spectra"][solvent]["complete_training_spectra"] != int(complete.sum()):
            raise ValueError("Incorrect complete-spectrum count")
        E, f = E[complete], f[complete]
        total = np.zeros(len(GRID))
        for i in range(0, len(E), 128):
            total += independent_spectra(E[i:i + 128], f[i:i + 128]).sum(0)
        np.testing.assert_allclose(fitted["spectra"][solvent]["training_average"], total / len(E), atol=1e-12, rtol=1e-12)
        Ev, fv = validation["energy"][0][:, s], validation["raw_f"][0][:, s]
        truth = independent_spectra(Ev, fv)
        controls = {"exact_TDDFT_energies_uniform_training_f_oracle": independent_spectra(Ev, np.full_like(fv, fitted["spectra"][solvent]["uniform_f"])),
                    "single_training_average_spectrum": np.broadcast_to(total / len(E), truth.shape)}
        for name, pred in controls.items():
            cos = np.einsum("ij,ij->i", pred, truth) / (np.sqrt(np.einsum("ij,ij->i", pred, pred)) * np.sqrt(np.einsum("ij,ij->i", truth, truth)) + 1e-12)
            iae = np.abs(pred - truth).sum(1) / (truth.sum(1) + 1e-12)
            for metric, values in (("cosine", cos), ("iae", iae)):
                np.testing.assert_allclose(scores[f"{solvent}__{name}__{metric}"], values, atol=1e-12, rtol=1e-12)
        for end, key in ((False, "ct_conditional"), (True, "ct_end_to_end")):
            train_y, _, _ = ct_labels(training, s, end)
            vals, counts = np.unique(train_y, return_counts=True)
            label = int(vals[np.argmax(counts)])
            val_y, _, _ = ct_labels(validation, s, end)
            pred = np.full(len(val_y), label)
            report = metrics["solvents"][solvent][key]
            np.testing.assert_array_equal(report["confusion_matrix"], confusion_matrix(val_y, pred, labels=np.arange(5 if end else 4)))
            close(report["accuracy"], np.mean(val_y == pred))
            close(report["macro_f1"], f1_score(val_y, pred, labels=np.arange(5 if end else 4), average="macro", zero_division=0))
    return {"masked_training_means_scalar_fsum": True, "training_uniform_f_scalar_fsum": True,
            "statewise_regression_sklearn": True, "ct_priors_majority_sklearn": True,
            "all_training_and_validation_spectra_independent_state_sum": True,
            "scope_limit": "Band/shift/pooled metrics additionally replayed by original routines; not independent second implementations. No model inference or test access."}


def main(args):
    root = args.project_root.resolve()
    protocol, table, split = context(root)
    folder = root / "revision/results/trivial_baselines_validation"
    out = folder / ("native_audit.json" if args.native else "local_audit.json")
    if out.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("No audit overwrite; clean execution required")
    manifest_path = folder / "manifest.json"
    record = json.loads(manifest_path.read_text())
    source_hash = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source_hash)
    if (record["source_manifest_sha256"] != source_hash or record["runtime"]["git_dirty"]
            or record["status"] != "computed_pending_independent_audit" or record["scope"] != "validation_only"
            or record["test_data_used"] or record["held_domain_targets_used"]
            or record["protocol_sha256"] != sha256_file(root / PROTOCOL)
            or record["missing_label_amendment_sha256"] != sha256_file(root / AMENDMENT)
            or record["ids_sha256"] != protocol["ids_sha256"] or record["input_sha256"] != protocol["input_sha256"]):
        raise ValueError("Baseline evidence/protocol/source mismatch")
    if set(record["outputs_sha256"]) != {"metrics.json", "fitted_constants.json", "per_complex_spectrum_scores.npz"}:
        raise ValueError("Unexpected baseline artifact set")
    for name, digest in record["outputs_sha256"].items():
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(folder / name) != digest:
            raise ValueError("Changed baseline artifact")
    if not args.native:
        native = json.loads((folder / "native_audit.json").read_text())
        if native["status"] != "passed" or native["manifest_sha256"] != sha256_file(manifest_path):
            raise ValueError("Missing/different native audit")
    training = targets(table.loc[split["train"]], protocol["families"])
    validation = targets(table.loc[split["val"]], protocol["families"])
    fitted = fit(training)
    metrics, arrays = evaluate(validation, fitted)
    close(json.loads((folder / "fitted_constants.json").read_text()), finite_json(fitted))
    close(json.loads((folder / "metrics.json").read_text()), metrics)
    with np.load(folder / "per_complex_spectrum_scores.npz", allow_pickle=False) as saved:
        # Check the requested molecule IDs against the recorded IDs before using positions to match
        # the rows.
        if saved["molecule_ids"].tolist() != split["val"] or set(saved.files) != {*arrays, "molecule_ids"}:
            raise ValueError("Wrong saved score labels or molecules")
        for name, values in arrays.items():
            np.testing.assert_allclose(saved[name], values, atol=1e-12, rtol=1e-12)
        independent = independent_checks(training, validation, fitted, metrics, saved)
    audit = {"status": "passed", "scope": "saved_validation_baselines_only", "new_test_evaluation": False,
             "manifest_sha256": sha256_file(manifest_path), "protocol_sha256": sha256_file(root / PROTOCOL),
             "missing_label_amendment_sha256": sha256_file(root / AMENDMENT),
             "source_manifest_sha256": source_hash, "outputs_sha256": record["outputs_sha256"],
             "counts": protocol["counts"], "independent_checks": independent,
             "full_metric_replay": "all values within1e-12 absolute/relative", "runtime": runtime_manifest(C.REPO_ROOT)}
    out.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "passed", "native": args.native}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", required=True, type=Path)
    parser.add_argument("--native", action="store_true")
    main(parser.parse_args())
