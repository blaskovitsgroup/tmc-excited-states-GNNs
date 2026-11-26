"""Independent regression, classification, spectra and paired-group checks."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision.audit_model_baseline_comparison import independent_checks
from revision.audit_xtb_ensemble import close
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.model_baseline_comparison import BASELINE, LEARNED, ensemble, evaluate
from revision.trivial_baselines import targets
from revision.xtb_training_comparison import OUTPUT, PROTOCOL, context, load_condition, measurements, member_records
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, runtime_manifest, sha256_file


def independent_measurements(validation, prediction, spectral, s):
    result = {}
    n = len(validation["energy"][0])
    for family in ("energy", "logf", "raw_f", "peak_energy", "peak_logf", "peak_logwidth", "nto"):
        y, mask = validation[family]
        p = prediction[family + "_prediction"][:, s]
        columns = []
        for j in range(y.shape[-1]):
            good = mask[:, s, j]
            value = np.full(n, np.nan)
            value[good] = np.abs(p[good, j] - y[good, s, j])
            columns.append(value)
            if family == "energy" or family.startswith("peak_") or family == "nto":
                result[f"{family}_{j+1:02d}_absolute_error"] = value
        if family in ("energy", "logf", "raw_f", "nto"):
            values = np.stack(columns, axis=1)
            result[family + "_molecule_mean_absolute_error"] = np.asarray([
                row[np.isfinite(row)].mean() if np.isfinite(row).any() else np.nan for row in values])
    visible = validation["band"][0][:, s, 1].astype(bool)
    labeled = validation["ct"][1][:, s, 0]
    truth = validation["ct"][0][:, s, 0].copy()
    pred = prediction["ct_probability"][:, s].argmax(axis=1)
    result["ct_conditional_error"] = np.full(n, np.nan)
    result["ct_conditional_error"][labeled] = (pred[labeled] != truth[labeled]).astype(float)
    truth[~visible] = 4
    pred[prediction["band_probability"][:, s, 1] < .5] = 4
    eligible = labeled | ~visible
    result["ct_end_to_end_error"] = np.full(n, np.nan)
    result["ct_end_to_end_error"][eligible] = (pred[eligible] != truth[eligible]).astype(float)
    for j, region in enumerate(C.REGIONS):
        result["band_" + region + "_error"] = np.abs((prediction["band_probability"][:, s, j] >= .5).astype(int)
            - validation["band"][0][:, s, j])
    for metric in ("cosine", "iae"):
        result["spectrum_" + metric] = spectral[f"{C.SOLVENTS[s]}__{LEARNED}__{metric}"]
    return result


def reference_intervals(values, groups, bootstrap):
    masks, output = {}, {}
    for name, row in values.items():
        masks.setdefault(tuple(np.flatnonzero(np.isfinite(row))), []).append(name)
    for indices, names in masks.items():
        ix = np.asarray(indices, dtype=int)
        selected = groups[ix]
        unique = sorted(set(selected))
        data = np.stack([values[name][ix] for name in names], axis=1)
        point = data.sum(axis=0) / len(ix) if len(ix) else [None] * len(names)
        ci = [None] * len(names)
        if len(unique) >= 2:
            counts = np.asarray([np.count_nonzero(selected == group) for group in unique])
            sums = np.asarray([data[selected == group].sum(axis=0) for group in unique])
            rng = np.random.default_rng(bootstrap["seed"])
            estimates = []
            for _ in range(bootstrap["resamples"]):
                sample = rng.integers(len(unique), size=len(unique))
                estimates.append(sums[sample].sum(axis=0) / counts[sample].sum())
            ci = np.percentile(estimates, [2.5, 97.5], axis=0).T.tolist()
        for j, name in enumerate(names):
            output[name] = {"mean_difference": point[j], "ci95": ci[j], "n_molecules": len(ix),
                            "n_identity_groups": len(unique), "resamples": bootstrap["resamples"] if len(unique) >= 2 else 0}
    return finite_json(output)


def main(args):
    root = args.project_root.resolve()
    protocol, parent, bp, table, split, groups = context(root)
    folder = root / OUTPUT
    out = folder / ("native_audit.json" if args.native else "local_audit.json")
    source_hash = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source_hash)
    if out.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("Clean source and new audit required")
    record = json.loads((folder / "manifest.json").read_text())
    if (record["scope"] != "saved_validation_only" or record["test_data_used"] or record["held_domain_targets_used"]
            or record["new_model_inference"] or record["status"] != "computed_pending_independent_audit"
            or record["source_manifest_sha256"] != source_hash or record["runtime"]["git_dirty"]
            or record["runtime"]["git_commit"] != git_commit(C.REPO_ROOT)
            or record["protocol_sha256"] != sha256_file(root / PROTOCOL) or record["ids_sha256"] != bp["ids_sha256"]
            or record["input_sha256"] != protocol["input_sha256"]
            or set(record["outputs_sha256"]) != {"metrics.json", "paired.json", "members.json", "per_complex_spectrum_scores.npz"}):
        raise ValueError("Changed comparison provenance")
    for name, digest in record["outputs_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError("Changed comparison artifact")
    if not args.native:
        native = json.loads((folder / "native_audit.json").read_text())
        if native["status"] != "passed" or native["manifest_sha256"] != sha256_file(folder / "manifest.json"):
            raise ValueError("Missing native audit")
    validation = targets(table.loc[split["val"]], bp["families"])
    fitted = json.loads((root / BASELINE / "fitted_constants.json").read_text())
    reports = json.loads((folder / "metrics.json").read_text())
    paired = json.loads((folder / "paired.json").read_text())
    members = json.loads((folder / "members.json").read_text())
    if set(reports) != set(protocol["conditions"]) or set(members) != set(reports):
        raise ValueError("Missing condition/member summary")
    measured = {}
    with np.load(folder / "per_complex_spectrum_scores.npz", allow_pickle=False) as saved:
        if saved["molecule_ids"].tolist() != split["val"]:
            raise ValueError("Wrong molecule order")
        expected_keys = {"molecule_ids"}
        for name in protocol["conditions"]:
            arrays, manifest = load_condition(root, name, parent, table, split)
            prediction = ensemble(arrays)
            report, spectral = evaluate(validation, prediction, fitted, groups, protocol["bootstrap"])
            close(reports[name], report)
            close(members[name], member_records(arrays, validation, parent["seeds"], manifest))
            for i, member in enumerate(members[name]):
                for s, solvent in enumerate(C.SOLVENTS):
                    actual = [np.abs(arrays["energy_prediction"][i, :, s, j] - validation["energy"][0][:, s, j]).mean() for j in range(30)]
                    close(member["energy"][solvent]["mae_by_state_eV"], actual)
            for key, values in spectral.items():
                expected_keys.add(f"{name}__{key}")
                np.testing.assert_allclose(saved[f"{name}__{key}"], values, rtol=1e-12, atol=1e-12)
            independent_checks(validation, prediction, fitted, report, spectral)
            measured[name] = {}
            for s, solvent in enumerate(C.SOLVENTS):
                measured[name][solvent] = independent_measurements(validation, prediction, spectral, s)
                other = measurements(validation, prediction, spectral, s)
                if other.keys() != measured[name][solvent].keys():
                    raise ValueError("Missing paired measurement")
                for key in other:
                    np.testing.assert_allclose(other[key], measured[name][solvent][key], rtol=1e-12, atol=1e-12, equal_nan=True)
            print("Audited all heads/spectra " + name, flush=True)
        if expected_keys != set(saved.files):
            raise ValueError("Unexpected per-complex score keys")
    expected = {first + "_minus_" + second for first, second in protocol["contrasts"]}
    if set(paired) != expected:
        raise ValueError("Missing paired contrast")
    for first, second in protocol["contrasts"]:
        name = first + "_minus_" + second
        if set(paired[name]) != set(C.SOLVENTS):
            raise ValueError("Missing solvent contrast")
        for solvent in C.SOLVENTS:
            delta = {k: measured[first][solvent][k] - measured[second][solvent][k] for k in measured[first][solvent]}
            close(paired[name][solvent], reference_intervals(delta, groups, protocol["bootstrap"]))
        print("Independently audited paired intervals " + name, flush=True)
    receipt = {"status": "passed", "scope": "saved_validation_only", "new_model_inference": False,
               "test_data_used": False, "held_domain_targets_used": False,
               "manifest_sha256": sha256_file(folder / "manifest.json"), "source_manifest_sha256": source_hash,
               "protocol_sha256": sha256_file(root / PROTOCOL), "outputs_sha256": record["outputs_sha256"],
               "n_validation_molecules": len(split["val"]), "state_count": 30,
               "checks": "Four conditions, all5 fixed seeds and frozen evidence; canonical labels/masks; all-family sklearn regression/confusion/F1; independent30-state Gaussian sums; independent paired error/decision construction and identity-group resampling of all6 contrasts; all values matched within1e-12.",
               "runtime": runtime_manifest(C.REPO_ROOT)}
    out.write_text(json.dumps(finite_json(receipt), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    main(parser.parse_args())
