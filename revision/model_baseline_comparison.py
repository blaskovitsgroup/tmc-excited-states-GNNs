"""Paired validation context for original coordinate models and trivial baselines."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revision.audit_geometry import paired_group_interval
from revision.audit_neural_validation import check_arrays
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.predict_geometry import PREDICTION_HEADS
from revision.trivial_baselines import (CONTINUOUS, context as baseline_context, confusion,
    ct_labels, regression, spectrum, spectrum_scores, targets)
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, runtime_manifest, sha256_file
from tmqmg_es.train.locked_eval import _validate_prediction_arrays

PROTOCOL = "revision/protocol_model_baseline_comparison.json"
OUTPUT = "revision/results/model_baseline_comparison_validation"
BASELINE = "revision/results/trivial_baselines_validation"
LEARNED = "model_energies_learned_f"
UNIFORM = "model_energies_uniform_training_f"
ORACLE = "exact_TDDFT_energies_uniform_training_f_oracle"
AVERAGE = "single_training_average_spectrum"


def paired(delta, groups, bootstrap):
    delta, groups = np.asarray(delta), np.asarray(groups)
    if delta.ndim != 1 or delta.shape != groups.shape or not len(delta) or not np.isfinite(delta).all():
        raise ValueError("Paired comparisons require finite matched molecule/group arrays")
    result = paired_group_interval(delta, groups, bootstrap["seed"], bootstrap["resamples"])
    result["mean_difference"] = result.pop("delta_mae_eV")
    result["n_molecules"] = len(delta)
    return result


def ensemble(arrays):
    result = {key: arrays[key].astype(np.float64).mean(0) for key in PREDICTION_HEADS}
    # Undo the log(1 + x) transform before working in the original units.
    result["raw_f_prediction"] = np.expm1(result["logf_prediction"])
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("Nonfinite ensemble output; no clipping")
    return result


def classify(validation, prediction, s):
    ct = prediction["ct_probability"][:, s].argmax(-1)
    bands = prediction["band_probability"][:, s] >= .5
    result = {"band": {}}
    for end, key in ((False, "ct_conditional"), (True, "ct_end_to_end")):
        y, eligible, missing = ct_labels(validation, s, end)
        p = np.where(bands[:, 1], ct, 4) if end else ct
        result[key] = confusion(y, p[eligible], 5 if end else 4)
        result[key]["excluded_visible_without_ct"] = missing
    for i, region in enumerate(C.REGIONS):
        y = validation["band"][0][:, s, i]
        result["band"][region] = confusion(y, bands[:, i].astype(int), 2)
        score = result["band"][region]
        score.update(positive_f1=score["per_class_f1"][1], specificity=score["per_class_recall"][0])
    return result


def evaluate(validation, prediction, fitted, groups, bootstrap):
    if not validation["energy"][1].all() or not validation["raw_f"][1].all():
        raise ValueError("All30 validation energies and intensities are required")
    result, scores = {"solvents": {}}, {}
    for s, solvent in enumerate(C.SOLVENTS):
        block = classify(validation, prediction, s)
        block["regression"] = {}
        for name in CONTINUOUS:
            y, mask = validation[name]
            block["regression"][name] = regression(y[:, s], mask[:, s], prediction[name + "_prediction"][:, s])
        E, f = validation["energy"][0][:, s], validation["raw_f"][0][:, s]
        Ep, fp = prediction["energy_prediction"][:, s], prediction["raw_f_prediction"][:, s]
        reference = spectrum(E, f)
        uniform = np.full_like(f, fitted["spectra"][solvent]["uniform_f"])
        curves = {LEARNED: spectrum(Ep, fp), UNIFORM: spectrum(Ep, uniform),
                  ORACLE: spectrum(E, uniform),
                  AVERAGE: np.broadcast_to(fitted["spectra"][solvent]["training_average"], reference.shape)}
        block["spectrum"] = {"n": len(E), "reference_norm_le_1e_minus12": int((np.linalg.norm(reference, axis=1) <= 1e-12).sum()),
                             "reference_area_sum_le_1e_minus12": int((reference.sum(1) <= 1e-12).sum()),
                             "curves": {}, "paired_learned_minus_control": {}}
        for name, curve in curves.items():
            cosine, iae = spectrum_scores(curve, reference)
            block["spectrum"]["curves"][name] = {"cosine": cosine.mean(), "iae": iae.mean()}
            for metric, values in (("cosine", cosine), ("iae", iae)):
                scores[f"{solvent}__{name}__{metric}"] = values
        for name in (UNIFORM, ORACLE, AVERAGE):
            block["spectrum"]["paired_learned_minus_control"][name] = {
                metric: paired(scores[f"{solvent}__{LEARNED}__{metric}"] - scores[f"{solvent}__{name}__{metric}"], groups, bootstrap)
                for metric in ("cosine", "iae")}
        result["solvents"][solvent] = block
    E = validation["energy"][0]
    shift = E[:, 1] - E[:, 0]
    predicted = prediction["energy_prediction"][:, 1] - prediction["energy_prediction"][:, 0]
    result["state_index_solvent_shift"] = regression(shift, np.isfinite(shift), predicted)
    return finite_json(result), scores


def context(root):
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / PROTOCOL) != sha256_file(C.REPO_ROOT / PROTOCOL):
        raise ValueError("Comparison protocol differs from frozen execution")
    protocol = json.loads((root / PROTOCOL).read_text())
    bp, table, split = baseline_context(root)
    if (protocol["test_inference_authorized"] or protocol["held_domain_inference_authorized"]
            or protocol["states"] != 30 or protocol["solvents"] != list(C.SOLVENTS)
            or protocol["baseline_protocol_sha256"] != sha256_file(root / "revision/protocol_trivial_baselines.json")):
        raise ValueError("Wrong comparison scope")
    # Verify that the inputs are the same files used to define this calculation.
    for name, digest in protocol["input_sha256"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("Changed comparison input: " + name)
    original = json.loads((root / "manifests/final_ensemble_manifest.json").read_text())
    if original["fixed_seeds"] != protocol["seeds"]:
        raise ValueError("Changed fixed seed list")
    for model in ("painn_3d", "schnet_3d"):
        members = original["models"][model]["members"]
        if ([m["seed"] for m in members] != protocol["seeds"]
                or any(m["status"] != "valid" for m in members)):
            raise ValueError("Original member order/status differs")
        for member in members:
            if sha256_file(root / member["artifact"]) != member["artifact_sha256"]:
                raise ValueError("Original checkpoint changed")
    baseline_manifest = json.loads((root / BASELINE / "manifest.json").read_text())
    if (baseline_manifest["scope"] != "validation_only" or baseline_manifest["test_data_used"]
            or baseline_manifest["held_domain_targets_used"] or baseline_manifest["ids_sha256"] != bp["ids_sha256"]):
        raise ValueError("Wrong baseline scope/IDs")
    for name in ("native_audit.json", "local_audit.json"):
        audit = json.loads((root / BASELINE / name).read_text())
        if audit["status"] != "passed" or audit["manifest_sha256"] != sha256_file(root / BASELINE / "manifest.json"):
            raise ValueError("Baseline independent audit missing")
    identities = pd.read_csv(root / "outputs/phase1/splits/identity_groups.csv").set_index("id", verify_integrity=True)
    if not (identities.loc[split["val"], "partition"] == "val").all():
        raise ValueError("Incorrect validation identity groups")
    groups = identities.loc[split["val"], "identity_group"].to_numpy()
    if pd.isna(groups).any():
        raise ValueError("Missing identity group")
    return protocol, bp, table, split, groups


def load_run(root, name, protocol, table, ids):
    folder = root / "revision/results/geometry_validation" / name
    expected = protocol["runs"][name]
    if sha256_file(folder / "run.json") != expected["run_sha256"] or sha256_file(folder / "predictions.npz") != expected["prediction_sha256"]:
        raise ValueError("Changed saved model evidence: " + name)
    record = json.loads((folder / "run.json").read_text())
    if (record["status"] != "complete" or record["scope"] != "validation_only" or record["test_information_used"]
            or record["smoke_limit"] is not None or record["n"] != len(ids)
            or record["excluded_unmatched_validation"] != 0 or record["predictions_sha256"] != expected["prediction_sha256"]
            or record["ensemble_sha256"] != protocol["input_sha256"]["manifests/final_ensemble_manifest.json"]
            or f'{record["model"]}_{record["condition"]}_r{record["replicate"]}' != name):
        raise ValueError("Wrong prediction scope/ensemble/condition")
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
        arrays = {k: saved[k] for k in saved.files}
    _validate_prediction_arrays(arrays, record["model"], len(protocol["seeds"]), len(ids))
    for member in range(len(protocol["seeds"])):
        single = {k: v[member:member+1] if k in PREDICTION_HEADS else v for k, v in arrays.items()}
        check_arrays(single, table, ids)
    return arrays


def main(args):
    root = args.project_root.resolve()
    protocol, bp, table, split, groups = context(root)
    source_hash = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source_hash)
    folder = root / OUTPUT
    if folder.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("No output overwrite; clean execution required")
    fitted = json.loads((root / BASELINE / "fitted_constants.json").read_text())
    validation = targets(table.loc[split["val"]], bp["families"])
    results, scores = {}, {"molecule_ids": np.asarray(split["val"])}
    start = time.perf_counter()
    for name in protocol["runs"]:
        arrays = load_run(root, name, protocol, table, split["val"])
        results[name], per_complex = evaluate(validation, ensemble(arrays), fitted, groups, protocol["bootstrap"])
        scores.update({f"{name}__{k}": v for k, v in per_complex.items()})
        print("Compared " + name, flush=True)
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(folder / "per_complex_spectrum_scores.npz", **scores)
    record = {"status": "computed_pending_independent_audit", "scope": "saved_validation_only",
              "test_data_used": False, "held_domain_targets_used": False, "new_model_inference": False,
              "source_manifest_sha256": source_hash, "protocol_sha256": sha256_file(root / PROTOCOL),
              "ids_sha256": bp["ids_sha256"], "runs": protocol["runs"], "input_sha256": protocol["input_sha256"],
              "outputs_sha256": {f: sha256_file(folder / f) for f in ("metrics.json", "per_complex_spectrum_scores.npz")},
              "elapsed_seconds": time.perf_counter() - start, "runtime": runtime_manifest(C.REPO_ROOT)}
    (folder / "manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    main(parser.parse_args())
