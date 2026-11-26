"""Validation-only chemical strata, all photophysical heads and paired geometry effects."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from revision.audit_geometry import paired_group_interval
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.model_baseline_comparison import (BASELINE, OUTPUT as PARENT_OUTPUT, classify,
    context as parent_context, ensemble, load_run)
from revision.trivial_baselines import CONTINUOUS, regression, targets
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file

PROTOCOL = "revision/protocol_chemical_breakdown.json"
OUTPUT = "revision/results/chemical_breakdown_validation"


def assignments(table, labels, protocol, metals):
    metal = table["metal_center"].to_numpy()
    charge, size = table["charge"].to_numpy(), table["n_atoms"].to_numpy()
    if (not set(metal) <= set(metals) or not np.isfinite(charge).all()
            or not set(charge) <= {-1, 0, 1} or not np.isfinite(size).all()
            or np.any(size < 1) or np.any(size != size.astype(int))):
        raise ValueError("Invalid chemical metadata")
    bounds = np.asarray(protocol["size_upper_bounds"])
    if list(bounds) != [20, 40, 60] or len(protocol["size_labels"]) != 4:
        raise ValueError("Changed size bins")
    common = {"all": np.zeros(len(table), dtype=int),
        "metal": np.array([metals.index(m) for m in metal]), "charge": charge.astype(int) + 1,
        "size": np.searchsorted(bounds, size, side="left")}
    result = {}
    ct, defined = labels["ct"]
    for s, solvent in enumerate(C.SOLVENTS):
        visible = labels["band"][0][:, s, 1] == 1
        mask = defined[:, s, 0]
        if np.any(mask & ~visible) or not set(ct[:, s, 0][mask]) <= {0, 1, 2, 3}:
            raise ValueError("Invalid visible CT annotation")
        values = np.full(len(table), 4, dtype=int)
        values[visible & ~mask] = 5
        values[mask] = ct[:, s, 0][mask].astype(int)
        result[solvent] = dict(common, ct=values)
    names = {"all": ["all"], "metal": metals, "charge": ["-1", "0", "+1"],
             "size": protocol["size_labels"], "ct": protocol["ct_labels"]}
    return result, names


def interval(values, groups, bootstrap):
    if values.ndim != 1 or values.shape != groups.shape or not np.isfinite(values).all():
        raise ValueError("Finite matched molecule scores required")
    n_groups = len(np.unique(groups))
    if n_groups < 2:
        return {"mean": float(values.mean()) if len(values) else None,
                "ci95": None, "n_identity_groups": n_groups, "resamples": 0}
    result = paired_group_interval(values, groups, bootstrap["seed"], bootstrap["resamples"])
    result["mean"] = result.pop("delta_mae_eV")
    return result


def evaluate_subset(validation, prediction, spectra, ix, groups, solvent_index, protocol):
    sliced = {name: (y[ix], mask[ix]) for name, (y, mask) in validation.items()}
    pred = {name: value[ix] for name, value in prediction.items()}
    result = classify(sliced, pred, solvent_index)
    result["regression"] = {}
    for name in CONTINUOUS:
        y, mask = sliced[name]
        result["regression"][name] = regression(y[:, solvent_index], mask[:, solvent_index], pred[name + "_prediction"][:, solvent_index])
    errors = np.abs(pred["energy_prediction"][:, solvent_index] - sliced["energy"][0][:, solvent_index])
    if errors.shape != (len(ix), 30) or not sliced["energy"][1][:, solvent_index].all():
        raise ValueError("Thirty complete energy labels required")
    result["energy_intervals"] = {"mean30": interval(errors.mean(1), groups[ix], protocol["bootstrap"]),
                                  "s1": interval(errors[:, 0], groups[ix], protocol["bootstrap"])}
    result["spectrum"] = {"n": len(ix), "curves": {}}
    for key, value in spectra.items():
        name, metric = key.rsplit("__", 1)
        result["spectrum"]["curves"].setdefault(name, {})[metric] = float(value[ix].mean()) if len(ix) else None
    return finite_json(result)


def context(root):
    parent, baseline, table, split, groups = parent_context(root)
    protocol = json.loads((root / PROTOCOL).read_text())
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if (sha256_file(root / PROTOCOL) != sha256_file(C.REPO_ROOT / PROTOCOL)
            or protocol["parent_protocol_sha256"] != sha256_file(root / "revision/protocol_model_baseline_comparison.json")
            or protocol["test_inference_authorized"] or protocol["held_domain_inference_authorized"]
            or protocol["states"] != 30 or protocol["solvents"] != list(C.SOLVENTS)
            or protocol["ct_labels"] != ["ddT", "LLCT", "MLCT", "LMCT", "no_visible", "visible_unlabeled"]):
        raise ValueError("Changed chemical breakdown scope")
    # Verify that the inputs are the same files used to define this calculation.
    for name, h in protocol["input_sha256"].items():
        if sha256_file(root / name) != h:
            raise ValueError("Changed prerequisite")
    manifest = json.loads((root / PARENT_OUTPUT / "manifest.json").read_text())
    for name, h in manifest["outputs_sha256"].items():
        if sha256_file(root / PARENT_OUTPUT / name) != h:
            raise ValueError("Changed parent results")
    for name in ("native_audit.json", "local_audit.json"):
        receipt = json.loads((root / PARENT_OUTPUT / name).read_text())
        if receipt["status"] != "passed" or receipt["manifest_sha256"] != sha256_file(root / PARENT_OUTPUT / "manifest.json"):
            raise ValueError("Parent audit missing")
    return protocol, parent, baseline, table, split, groups


def main(args):
    root = args.project_root.resolve()
    protocol, parent, baseline, table, split, groups = context(root)
    source_hash = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source_hash)
    folder = root / OUTPUT
    if folder.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("No overwrite; clean execution required")
    start = time.perf_counter()
    labels = {p: targets(table.loc[split[p]], baseline["families"]) for p in ("train", "val")}
    metals = sorted(table["metal_center"].unique().tolist())
    assigned = {p: assignments(table.loc[split[p]], labels[p], protocol, metals)[0] for p in ("train", "val")}
    _, names = assignments(table.loc[split["val"]], labels["val"], protocol, metals)
    ids = np.array(split["val"])
    cohorts, errors, metrics = {}, {}, {}
    for solvent in C.SOLVENTS:
        cohorts[solvent] = {}
        for axis, values in names.items():
            cohorts[solvent][axis] = {}
            for j, name in enumerate(values):
                ix = np.flatnonzero(assigned["val"][solvent][axis] == j)
                cohorts[solvent][axis][name] = {"n_train": int((assigned["train"][solvent][axis] == j).sum()),
                    "n_val": len(ix), "n_identity_groups": len(np.unique(groups[ix])),
                    "small_group": len(ix) < protocol["small_group_threshold"],
                    "validation_ids_sha256": object_sha256(ids[ix].tolist())}
    with np.load(root / PARENT_OUTPUT / "per_complex_spectrum_scores.npz", allow_pickle=False) as spectra:
        if spectra["molecule_ids"].tolist() != split["val"]:
            raise ValueError("Parent spectral IDs changed")
        for name in parent["runs"]:
            prediction = ensemble(load_run(root, name, parent, table, split["val"]))
            errors[name] = np.abs(prediction["energy_prediction"] - labels["val"]["energy"][0])
            metrics[name] = {}
            for s, solvent in enumerate(C.SOLVENTS):
                metrics[name][solvent] = {}
                prefix = name + "__" + solvent + "__"
                curves = {k[len(prefix):]: spectra[k] for k in spectra.files if k.startswith(prefix)}
                if len(curves) != 8 or not all(v.shape == (len(ids),) and np.isfinite(v).all() for v in curves.values()):
                    raise ValueError("Four full finite spectral controls required")
                for axis, values in names.items():
                    metrics[name][solvent][axis] = {}
                    for j, label in enumerate(values):
                        ix = np.flatnonzero(assigned["val"][solvent][axis] == j)
                        metrics[name][solvent][axis][label] = evaluate_subset(labels["val"], prediction, curves, ix, groups, s, protocol)
            print("Stratified " + name, flush=True)
    paired = {}
    for model in ("painn_3d", "schnet_3d"):
        delta = errors[model + "_xtb_r0"] - errors[model + "_dft_r0"]
        paired[model] = {}
        for s, solvent in enumerate(C.SOLVENTS):
            paired[model][solvent] = {}
            for axis, values in names.items():
                paired[model][solvent][axis] = {}
                for j, label in enumerate(values):
                    ix = np.flatnonzero(assigned["val"][solvent][axis] == j)
                    paired[model][solvent][axis][label] = {
                        "mean30": interval(delta[ix, s].mean(1), groups[ix], protocol["bootstrap"]),
                        "s1": interval(delta[ix, s, 0], groups[ix], protocol["bootstrap"])}
    folder.mkdir(parents=True)
    for name, value in (("cohorts.json", cohorts), ("metrics.json", metrics), ("paired_geometry.json", paired)):
        (folder / name).write_text(json.dumps(finite_json(value), indent=2, allow_nan=False) + "\n")
    manifest = {"status": "computed_pending_independent_audit", "scope": "saved_validation_only",
        "test_data_used": False, "held_domain_targets_used": False, "new_model_inference": False,
        "protocol_sha256": sha256_file(root / PROTOCOL), "source_manifest_sha256": source_hash,
        "parent_protocol_sha256": protocol["parent_protocol_sha256"], "input_sha256": protocol["input_sha256"],
        "runs": parent["runs"], "ids_sha256": baseline["ids_sha256"], "groups": names,
        "outputs_sha256": {k: sha256_file(folder / k) for k in ("cohorts.json", "metrics.json", "paired_geometry.json")},
        "elapsed_seconds": time.perf_counter() - start, "runtime": runtime_manifest(C.REPO_ROOT)}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    main(parser.parse_args())
