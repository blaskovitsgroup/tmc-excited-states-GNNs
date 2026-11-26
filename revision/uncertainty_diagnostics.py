"""Coverage and error-triage diagnostics without refitting uncertainty scales."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.model_baseline_comparison import context as parent_context, load_run
from revision.trivial_baselines import targets
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, runtime_manifest, sha256_file

PROTOCOL = "revision/protocol_uncertainty_diagnostics.json"
OUTPUT = "revision/results/uncertainty_diagnostics_validation"


def rank_correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 1 or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Finite matched vectors required")
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def coverage(error, std):
    error, std = np.asarray(error), np.asarray(std)
    if error.size == 0 or error.shape != std.shape or not np.isfinite(error).all() or not np.isfinite(std).all() or np.any(std < 0) or np.any(error < 0):
        raise ValueError("Invalid errors or standard deviations")
    return {"n": error.size, "coverage_68": float((error <= std).mean()),
            "coverage_95": float((error <= 1.96 * std).mean()),
            "mean_95_full_width_eV": float((3.92 * std).mean()), "zero_std_count": int((std == 0).sum())}


def rank_diagnostics(error, std, ids, scale, protocol):
    error, std, ids = np.asarray(error), np.asarray(std), np.asarray(ids)
    if (error.ndim != 1 or error.shape != std.shape or error.shape != ids.shape
            or len(error) == 0 or len(set(ids)) != len(ids) or not np.isfinite(error).all()
            or not np.isfinite(std).all() or np.any(error < 0) or np.any(std < 0)
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError("Invalid molecule ranking arrays/scale")
    order = np.lexsort((ids, std))
    oracle = np.lexsort((ids, error))
    result = {"n": len(ids), "spearman_error_uncertainty": rank_correlation(std, error),
              "whole_cohort_mae_eV": float(error.mean()), "retention": [], "deciles": []}
    for fraction in protocol["retention_fractions"]:
        if not 0 < fraction <= 1:
            raise ValueError("Invalid retention fraction")
        k = int(np.ceil(fraction * len(ids)))
        ix = order[:k]
        result["retention"].append({"fraction_requested": fraction, "n": k, "fraction_actual": k / len(ids),
            "mae_eV": error[ix].mean(), "oracle_minimum_mae_eV": error[oracle[:k]].mean(),
            "random_expected_mae_eV": error.mean(), "mean_raw_std_eV": std[ix].mean(),
            "mean_scaled_std_eV": std[ix].mean() * np.sqrt(scale)})
    for i, ix in enumerate(np.array_split(order, 10)):
        result["deciles"].append({"decile": i + 1, "n": len(ix),
            "mae_eV": error[ix].mean() if len(ix) else None,
            "mean_raw_std_eV": std[ix].mean() if len(ix) else None})
    fraction = protocol["inspection_fraction"]
    if (not 0 < fraction <= 1 or not np.isfinite(protocol["high_error_threshold_eV"])
            or protocol["high_error_threshold_eV"] < 0):
        raise ValueError("Invalid triage threshold")
    k = int(np.ceil(fraction * len(ids)))
    high = error > protocol["high_error_threshold_eV"]
    inspected = np.lexsort((ids, -std))[:k]
    hits, total = int(high[inspected].sum()), int(high.sum())
    result["high_error_triage"] = {"threshold_eV": protocol["high_error_threshold_eV"],
        "n_inspected": k, "n_high_error": total, "n_high_error_captured": hits,
        "prevalence": total / len(ids), "precision": hits / k,
        "recall": hits / total if total else None,
        "enrichment": (hits / k) / (total / len(ids)) if total else None}
    return finite_json(result), order


def evaluate(member_energy, target, ids, scale, protocol):
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if (member_energy.shape != (5, len(ids), 2, 30) or target.shape != (len(ids), 2, 30)
            or not np.isfinite(member_energy).all() or not np.isfinite(target).all()
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError("Five finite members, two solvents, all30 states and positive scale required")
    member_energy = member_energy.astype(np.float64)
    mean, variance = member_energy.mean(0), member_energy.var(0, ddof=0)
    error = np.abs(mean - target)
    std = np.sqrt(variance)
    result = {"original_variance_scale": scale, "solvents": {}}
    arrays = {"molecule_ids": np.asarray(ids), "absolute_error_eV": error, "raw_std_eV": std}
    for s, solvent in enumerate(C.SOLVENTS):
        block = {"intervals": {}, "spearman_pooled": rank_correlation(std[:, s].ravel(), error[:, s].ravel()),
                 "spearman_by_state": [rank_correlation(std[:, s, i], error[:, s, i]) for i in range(30)]}
        for label, factor in (("raw", 1.), ("original_validation_scaled", np.sqrt(scale))):
            sigma = std[:, s] * factor
            block["intervals"][label] = {"pooled": coverage(error[:, s], sigma),
                "by_state": [dict(state=i+1, **coverage(error[:, s, i], sigma[:, i])) for i in range(30)]}
        for label, err, sig in (("molecule_mean30", error[:, s].mean(1), std[:, s].mean(1)),
                                ("s1", error[:, s, 0], std[:, s, 0])):
            block[label], order = rank_diagnostics(err, sig, ids, scale, protocol)
            arrays[f"{solvent}__{label}__ascending_uncertainty_order"] = order
        result["solvents"][solvent] = block
    return finite_json(result), arrays


def context(root):
    parent, baseline, table, split, groups = parent_context(root)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / PROTOCOL) != sha256_file(C.REPO_ROOT / PROTOCOL):
        raise ValueError("Uncertainty protocol differs from frozen execution")
    protocol = json.loads((root / PROTOCOL).read_text())
    if (protocol["test_inference_authorized"] or protocol["held_domain_inference_authorized"]
            or protocol["states"] != 30 or protocol["solvents"] != list(C.SOLVENTS)
            or protocol["parent_protocol_sha256"] != sha256_file(root / "revision/protocol_model_baseline_comparison.json")):
        raise ValueError("Wrong scope/parent protocol")
    # Verify that the inputs are the same files used to define this calculation.
    for name, digest in protocol["input_sha256"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("Changed uncertainty input: " + name)
    return protocol, parent, baseline, table, split


def main(args):
    root = args.project_root.resolve()
    protocol, parent, baseline, table, split = context(root)
    source_hash = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source_hash)
    folder = root / OUTPUT
    if folder.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("No result overwrite; clean execution required")
    original = json.loads((root / "manifests/final_ensemble_manifest.json").read_text())
    target = targets(table.loc[split["val"]], baseline["families"])["energy"][0]
    result, saved = {}, {}
    start = time.perf_counter()
    for name in parent["runs"]:
        arrays = load_run(root, name, parent, table, split["val"])
        model = name.split("_dft_")[0] if "_dft_" in name else name.split("_xtb_")[0]
        scale = original["models"][model]["validation_calibration"]["epistemic_variance_scale"]
        result[name], values = evaluate(arrays["energy_prediction"], target, split["val"], scale, protocol)
        saved.update({f"{name}__{k}": v for k, v in values.items()})
        print("Diagnosed " + name, flush=True)
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(folder / "per_complex_diagnostics.npz", **saved)
    manifest = {"status": "computed_pending_independent_audit", "scope": "saved_validation_only",
        "test_data_used": False, "held_domain_targets_used": False, "calibration_refitted": False,
        "new_model_inference": False, "protocol_sha256": sha256_file(root / PROTOCOL),
        "source_manifest_sha256": source_hash, "parent_protocol_sha256": protocol["parent_protocol_sha256"],
        "input_sha256": protocol["input_sha256"], "runs": parent["runs"], "ids_sha256": baseline["ids_sha256"],
        "outputs_sha256": {k: sha256_file(folder / k) for k in ("metrics.json", "per_complex_diagnostics.npz")},
        "elapsed_seconds": time.perf_counter() - start, "runtime": runtime_manifest(C.REPO_ROOT)}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    main(parser.parse_args())
