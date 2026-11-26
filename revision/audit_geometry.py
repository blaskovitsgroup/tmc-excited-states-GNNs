"""Independent provenance, target-alignment and metric audit of geometry runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revision.evaluation import finite_json
from revision.geometry_inputs import revision_output
from revision.predict_geometry import PREDICTION_HEADS, TARGET_HEADS, load_development
from revision.run_geometry_batch import task_map
from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file


def load_run(folder, expected_ids):
    record = json.loads((folder / "run.json").read_text())
    if record["status"] != "complete" or record["scope"] != "validation_only" or record["test_information_used"]:
        raise ValueError(f"Invalid run scope: {folder}")
    if record["smoke_limit"] is not None:
        raise ValueError("A smoke run is not a full evaluation")
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(folder / "predictions.npz") != record["predictions_sha256"]:
        raise ValueError(f"Prediction hash mismatch: {folder}")
    if sha256_file(C.REPO_ROOT / "manifests/final_ensemble_manifest.json") != record["ensemble_sha256"]:
        raise ValueError("Original ensemble changed")
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(folder / "predictions.npz", allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    if arrays["molecule_ids"].tolist() != expected_ids:
        raise ValueError("Validation IDs or ordering changed")
    for key in PREDICTION_HEADS:
        if arrays[key].shape[:2] != (5, len(expected_ids)) or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Invalid prediction member shape/numerics: {key}")
    if arrays["energy_prediction"].shape != (5, len(expected_ids), 2, 30):
        raise ValueError("Missing environment/state energy outputs")
    if arrays["logf_prediction"].shape != (5, len(expected_ids), 2, 30):
        raise ValueError("Missing environment/state oscillator outputs")
    return arrays, record


def paired_group_interval(delta, groups, seed=20261013, resamples=2000):
    # Assign each distinct value an integer index. Repeated values share an index and can be
    # accumulated together.
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=delta, minlength=len(unique))
    counts = np.bincount(inverse, minlength=len(unique))
    # Start the random draws from the recorded seed so the same calculation can be repeated.
    rng = np.random.default_rng(seed)
    draws = np.empty(resamples)
    for i in range(resamples):
        ix = rng.integers(0, len(unique), len(unique))
        draws[i] = sums[ix].sum() / counts[ix].sum()
    return {"delta_mae_eV": float(np.mean(delta)), "ci95": np.quantile(draws, [.025, .975]).tolist(),
            "n_identity_groups": len(unique), "resamples": resamples}


def subset(arrays, ids):
    lookup = {m: i for i, m in enumerate(arrays["molecule_ids"])}
    ix = [lookup[m] for m in ids]
    return {key: (value[:, ix] if key in PREDICTION_HEADS else value[ix]) for key, value in arrays.items()}


def compare(arrays, reference, groups):
    for key in TARGET_HEADS:
        np.testing.assert_equal(arrays[key], reference[key], err_msg=f"Target changed: {key}")
    # Float64 accumulation is independent of the float32 summary implementation.
    prediction = arrays["energy_prediction"].astype(float).mean(0)
    reference_prediction = reference["energy_prediction"].astype(float).mean(0)
    target = arrays["energy_target"].astype(float)
    error = np.abs(prediction - target)
    original_error = np.abs(reference_prediction - target)
    valid = np.isfinite(target)
    if not valid.all():
        raise ValueError("Geometry validation target missing: define weighting before analysis")
    result = {"n": len(target), "n_energy_outside_0_15": int(((prediction <= 0) | (prediction > 15)).sum()),
              "n_energy_order_inversions": int((np.diff(prediction, axis=-1) < 0).sum()), "solvents": {}}
    for s, solvent in enumerate(C.SOLVENTS):
        delta = error[:, s].mean(-1) - original_error[:, s].mean(-1)
        result["solvents"][solvent] = {"energy_mae_eV": float(error[:, s].mean()),
              "s1_mae_eV": float(error[:, s, 0].mean()), "state_mae_eV": error[:, s].mean(0).tolist(),
              "paired_difference_from_dft": paired_group_interval(delta, groups),
              "logf_mae": float(np.mean(np.abs(arrays["logf_prediction"].astype(float).mean(0)[:, s] - arrays["logf_target"][:, s])))}
    return result


def main(args):
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Refusing to replace an audit")
    _, split = load_development(C.REPO_ROOT)
    ids = split["val"]
    identities = pd.read_csv(C.REPO_ROOT / "outputs/phase1/splits/identity_groups.csv").set_index("id", verify_integrity=True)
    if not (identities.loc[ids, "partition"] == "val").all():
        raise ValueError("Group table does not identify the validation partition")
    report = {"scope": "validation_only", "selection_uses_test": False, "runs": {}, "negative_controls": {},
              "numerical_review_required": [],
              "uncertainty_definition": "Paired identity-group bootstrap, 2000 resamples, seed 20261013; duplicate entries remain together. Individual noise replicates are not treated as independent molecules."}
    baseline = {}
    for model in ("schnet_3d", "painn_3d"):
        baseline[model], _ = load_run(args.results / f"{model}_dft_r0", ids)
    protocol_sha = sha256_file(C.REPO_ROOT / "revision/protocol_geometry.json")
    for model, condition, replicate in task_map():
        name = f"{model}_{condition}_r{replicate}"
        arrays, run = load_run(args.results / name, ids)
        if run["protocol_sha256"] != protocol_sha or (run["model"], run["condition"], run["replicate"]) != (model, condition, replicate):
            raise ValueError("Run task/protocol mismatch")
        result = compare(arrays, baseline[model], identities.loc[ids, "identity_group"].to_numpy())
        stored = json.loads((args.results / name / "metrics.json").read_text())
        for s in C.SOLVENTS:
            # Compare the recomputed numbers with their reference values, allowing the stated
            # numerical tolerance.
            np.testing.assert_allclose(result["solvents"][s]["energy_mae_eV"], stored["solvents"][s]["energy_mae_eV"], atol=1e-7, rtol=1e-6)
        if condition in ("rigid", "permuted"):
            maximum = {}
            for key in PREDICTION_HEADS:
                maximum[key] = float(np.abs(arrays[key] - baseline[model][key]).max())
                reference_values = baseline[model][key]
                tolerance = (1e-5 if key == "energy_prediction" else 1e-4) + 1e-5 * np.abs(reference_values)
                violations = np.argwhere(np.abs(arrays[key] - reference_values) > tolerance)
                if len(violations):
                    report["numerical_review_required"].append({"run": name, "head": key, "n_violations": len(violations),
                        "examples": [{"index": ix.tolist(), "id": ids[ix[1]], "difference": float(np.abs(arrays[key] - reference_values)[tuple(ix)])} for ix in violations[:20]]})
            maximum["changed_member_ct_argmax"] = int(np.sum(arrays["ct_probability"].argmax(-1) != baseline[model]["ct_probability"].argmax(-1)))
            maximum["changed_member_band_decisions"] = int(np.sum((arrays["band_probability"] >= .5) != (baseline[model]["band_probability"] >= .5)))
            report["negative_controls"][name] = maximum
        report["runs"][name] = result
        print(f"Audited {name}", flush=True)
    if args.csd:
        extraction = pd.read_csv(C.REPO_ROOT / "revision/data/csd_geometries/extraction.csv").set_index("id")
        csd_ids = [m for m in ids if extraction.loc[m, "status"] == "extracted"]
        csd_sha = sha256_file(C.REPO_ROOT / "revision/protocol_csd.json")
        for model in baseline:
            csd, run = load_run(args.csd / model, csd_ids)
            if run["protocol_sha256"] != csd_sha:
                raise ValueError("CSD protocol mismatch")
            dft = subset(baseline[model], csd_ids)
            xtb, _ = load_run(args.results / f"{model}_xtb_r0", ids)
            for label, arrays in (("csd", csd), ("dft", dft), ("xtb", subset(xtb, csd_ids))):
                report["runs"][f"{model}_{label}_csd_subset"] = compare(arrays, dft, identities.loc[csd_ids, "identity_group"].to_numpy())
    report["status"] = "requires_precision_review" if report["numerical_review_required"] else "passed"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(finite_json(report), indent=2, allow_nan=False) + "\n")
    print(f"Geometry validation audit: {report['status']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=C.REPO_ROOT / "revision/results/geometry_validation")
    parser.add_argument("--csd", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
