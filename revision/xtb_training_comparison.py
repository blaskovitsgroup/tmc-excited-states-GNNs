"""Common-target validation comparison of original and xTB-trained PaiNN."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from revision.audit_neural_validation import check_arrays
from revision.audit_xtb_ensemble import close
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.freeze_xtb_ensemble import combine_members
from revision.model_baseline_comparison import (BASELINE, LEARNED, OUTPUT as PARENT_OUTPUT,
    PROTOCOL as PARENT_PROTOCOL, context as parent_context, ensemble, evaluate, load_run)
from revision.trivial_baselines import targets
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file

PROTOCOL = "revision/protocol_xtb_training_comparison.json"
OUTPUT = "revision/results/xtb_training_comparison_validation"


# Check the cohort, solvents, states and audit evidence specified for the comparison.
def context(root):
    protocol = json.loads((root / PROTOCOL).read_text())
    parent, bp, table, split, groups = parent_context(root)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if (sha256_file(root / PROTOCOL) != sha256_file(C.REPO_ROOT / PROTOCOL)
            or sha256_file(root / PARENT_PROTOCOL) != protocol["parent_protocol_sha256"]
            or protocol["test_inference_authorized"] or protocol["held_domain_inference_authorized"]
            or protocol["states"] != 30 or protocol["solvents"] != list(C.SOLVENTS)
            or protocol["conditions"] != ["original_dft", "original_xtb", "xtb_scratch", "xtb_fine_tune"]):
        raise ValueError("Changed comparison scope/protocol")
    # Verify that the inputs are the same files used to define this calculation.
    for name, digest in protocol["input_sha256"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("Changed input: " + name)
    parent_manifest = json.loads((root / PARENT_OUTPUT / "manifest.json").read_text())
    for name, digest in parent_manifest["outputs_sha256"].items():
        if sha256_file(root / PARENT_OUTPUT / name) != digest:
            raise ValueError("Changed audited parent output")
    for name in ("native_audit.json", "local_audit.json"):
        row = json.loads((root / PARENT_OUTPUT / name).read_text())
        if row["status"] != "passed" or row["manifest_sha256"] != sha256_file(root / PARENT_OUTPUT / "manifest.json"):
            raise ValueError("Missing audited parent comparison")
    return protocol, parent, bp, table, split, groups


# Map each condition to its ensemble and load the corresponding saved files.
def load_condition(root, name, parent, table, split):
    if name in ("original_dft", "original_xtb"):
        return load_run(root, "painn_3d_" + name.split("_")[1] + "_r0", parent, table, split["val"]), None
    condition = {"xtb_scratch": "scratch", "xtb_fine_tune": "fine_tune"}[name]
    path = root / f"revision/protocol_xtb_ensemble_{condition}.json"
    manifest = json.loads(path.read_text())
    if (manifest["status"] != "frozen_validation_ensemble" or manifest["condition"] != condition
            or manifest["fixed_seeds"] != parent["seeds"] or manifest["state_count"] != 30
            or manifest["test_data_used"] or manifest["test_inference_authorized"]
            or manifest["held_domain_inference_authorized"] or manifest["solvents"] != list(C.SOLVENTS)
            or manifest["train_ids_sha256"] != object_sha256(split["train"])
            or manifest["validation_ids_sha256"] != object_sha256(split["val"])):
        raise ValueError("Wrong retrained ensemble/split/scope")
    for relative, digest in manifest["verified_files_sha256"].items():
        # Verify the members and the validation row order before exposing their arrays to the scoring
        # code.
        if sha256_file(root / relative) != digest:
            raise ValueError("Changed frozen member evidence: " + relative)
    for suffix in ("pinned_local_audit", "native_audit"):
        row = json.loads((root / f"revision/results/xtb_ensemble_{condition}_{suffix}.json").read_text())
        if row["status"] != "passed" or row["condition"] != condition or row["manifest_sha256"] != sha256_file(path):
            raise ValueError("Missing audited retrained ensemble")
    members = []
    for member in manifest["members"]:
        with np.load(root / member["validation_prediction"], allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        check_arrays(arrays, table, split["val"])
        members.append({"seed": member["seed"], "arrays": arrays})
    return combine_members(members, parent["seeds"], split["val"]), manifest


# Compute absolute errors per molecule and property using the reference masks. An unavailable state
# contributes no error value.
def measurements(validation, prediction, scores, s):
    result = {}
    for family in ("energy", "logf", "raw_f", "peak_energy", "peak_logf", "peak_logwidth", "nto"):
        y, mask = validation[family]
        # Take absolute prediction error where the reference is present.
        error = np.where(mask[:, s], np.abs(prediction[family + "_prediction"][:, s] - y[:, s]), np.nan)
        if family == "energy" or family.startswith("peak_") or family == "nto":
            for i in range(error.shape[1]):
                result[f"{family}_{i+1:02d}_absolute_error"] = error[:, i]
        if family in ("energy", "logf", "raw_f", "nto"):
            counts = mask[:, s].sum(1)
            result[family + "_molecule_mean_absolute_error"] = np.divide(
                np.nansum(error, axis=1), counts, out=np.full(len(error), np.nan), where=counts > 0)
    # Collect classification and spectral measurements as well, keeping the definition of each target
    # intact.
    ct = prediction["ct_probability"][:, s].argmax(-1)
    truth = validation["ct"][0][:, s, 0]
    defined = validation["ct"][1][:, s, 0]
    visible = validation["band"][0][:, s, 1] == 1
    predvisible = prediction["band_probability"][:, s, 1] >= .5
    result["ct_conditional_error"] = np.where(defined, ct != truth, np.nan)
    result["ct_end_to_end_error"] = np.where(defined | ~visible,
        np.where(predvisible, ct, 4) != np.where(visible, truth, 4), np.nan)
    for i, region in enumerate(C.REGIONS):
        result["band_" + region + "_error"] = ((prediction["band_probability"][:, s, i] >= .5)
            != validation["band"][0][:, s, i]).astype(float)
    for metric in ("cosine", "iae"):
        result["spectrum_" + metric] = scores[f"{C.SOLVENTS[s]}__{LEARNED}__{metric}"]
    return result


# Organize each measurement by molecular identity group before estimating intervals. Related entries
# need to be resampled together.
def interval_columns(values, groups, bootstrap):
    """Share deterministic group draws among columns with identical label masks."""
    result, masks = {}, {}
    groups = np.asarray(groups)
    for name, vector in values.items():
        vector = np.asarray(vector)
        if vector.shape != groups.shape or np.isinf(vector).any():
            raise ValueError("Invalid paired vector; only missing labels may be NaN")
        masks.setdefault(np.isfinite(vector).tobytes(), []).append(name)
    for names in masks.values():
        eligible = np.isfinite(values[names[0]])
        matrix = np.column_stack([values[name][eligible] for name in names])
        # Assign each distinct value an integer index. Repeated values share an index and can be
        # accumulated together.
        unique, inverse = np.unique(groups[eligible], return_inverse=True)
        g = len(unique)
        point = matrix.mean(0) if len(matrix) else [None] * len(names)
        ci = [None] * len(names)
        # Draw groups repeatedly and recompute aggregate measurements to obtain uncertainty intervals
        # for the comparison.
        if g >= 2:
            counts = np.bincount(inverse).astype(float)
            totals = np.column_stack([np.bincount(inverse, weights=matrix[:, j], minlength=g)
                                      for j in range(matrix.shape[1])])
            # Start the random draws from the recorded seed so the same calculation can be repeated.
            rng = np.random.default_rng(bootstrap["seed"])
            draws = []
            remaining = bootstrap["resamples"]
            while remaining:
                batch = min(128, remaining)
                weights = np.stack([np.bincount(rng.integers(g, size=g), minlength=g) for _ in range(batch)])
                draws.append((weights @ totals) / (weights @ counts)[:, None])
                remaining -= batch
            # Join the pieces in their existing order. The resulting row or column positions follow
            # that order.
            ci = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0).T.tolist()
        for j, name in enumerate(names):
            result[name] = {"mean_difference": point[j], "ci95": ci[j], "n_molecules": len(matrix),
                            "n_identity_groups": g, "resamples": bootstrap["resamples"] if g >= 2 else 0}
    return finite_json(result)


# Form paired differences between conditions using the same molecules on both sides.
def contrasts(measured, groups, protocol):
    result = {}
    for first, second in protocol["contrasts"]:
        result[first + "_minus_" + second] = {}
        for solvent in C.SOLVENTS:
            a, b = measured[first][solvent], measured[second][solvent]
            if a.keys() != b.keys() or any(not np.array_equal(np.isfinite(a[k]), np.isfinite(b[k])) for k in a):
                raise ValueError("Contrasts must use identical masks")
            delta = {k: a[k] - b[k] for k in a}
            result[first + "_minus_" + second][solvent] = interval_columns(delta, groups, protocol["bootstrap"])
    return result


# Relate the individual member measurements back to the recorded seeds and checkpoints.
def member_records(arrays, validation, seeds, manifest):
    records = []
    for i, seed in enumerate(seeds):
        record = {"seed": seed, "energy": {}}
        for s, solvent in enumerate(C.SOLVENTS):
            mae = np.abs(arrays["energy_prediction"][i, :, s].astype(float) - validation["energy"][0][:, s]).mean(0)
            record["energy"][solvent] = {"mae_by_state_eV": mae.tolist(), "mean30_mae_eV": float(mae.mean())}
        if manifest:
            member = manifest["members"][i]
            record.update({k: member[k] for k in ("best_epoch", "epochs_completed", "training_epoch_seconds")})
        records.append(record)
    return records


# Verify the execution context and collect aligned data for each planned geometry/training condition.
def main(args):
    root = args.project_root.resolve()
    protocol, parent, bp, table, split, groups = context(root)
    source_hash = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source_hash)
    folder = root / OUTPUT
    if folder.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("Clean frozen source and new output required")
    fitted = json.loads((root / BASELINE / "fitted_constants.json").read_text())
    previous = json.loads((root / PARENT_OUTPUT / "metrics.json").read_text())
    validation = targets(table.loc[split["val"]], bp["families"])
    reports, scores, measured, members = {}, {"molecule_ids": np.asarray(split["val"])}, {}, {}
    start = time.perf_counter()
    for name in protocol["conditions"]:
        arrays, manifest = load_condition(root, name, parent, table, split)
        prediction = ensemble(arrays)
        reports[name], spectral = evaluate(validation, prediction, fitted, groups, protocol["bootstrap"])
        if name.startswith("original_"):
            close(reports[name], previous["painn_3d_" + name.split("_")[1] + "_r0"])
        # Save the comparison, its supporting files and the provenance record so reported values can
        # be traced back to the original validation outputs.
        scores.update({f"{name}__{k}": v for k, v in spectral.items()})
        measured[name] = {solvent: measurements(validation, prediction, spectral, s) for s, solvent in enumerate(C.SOLVENTS)}
        members[name] = member_records(arrays, validation, parent["seeds"], manifest)
        print("Compared " + name, flush=True)
    paired = contrasts(measured, groups, protocol)
    folder.mkdir(parents=True)
    for filename, data in (("metrics.json", reports), ("paired.json", paired), ("members.json", members)):
        (folder / filename).write_text(json.dumps(finite_json(data), indent=2, allow_nan=False) + "\n")
    np.savez_compressed(folder / "per_complex_spectrum_scores.npz", **scores)
    record = {"status": "computed_pending_independent_audit", "scope": "saved_validation_only",
              "test_data_used": False, "held_domain_targets_used": False, "new_model_inference": False,
              "source_manifest_sha256": source_hash, "protocol_sha256": sha256_file(root / PROTOCOL),
              "ids_sha256": bp["ids_sha256"], "input_sha256": protocol["input_sha256"],
              "outputs_sha256": {f: sha256_file(folder / f) for f in ("metrics.json", "paired.json", "members.json", "per_complex_spectrum_scores.npz")},
              "elapsed_seconds": time.perf_counter() - start, "runtime": runtime_manifest(C.REPO_ROOT)}
    (folder / "manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    main(parser.parse_args())
