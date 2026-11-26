"""Five-source geometry comparison including the MLIP-relaxed condition.

Consumes only saved validation predictions and the original DFT-geometry
targets. Performs no inference, fitting, selection or calibration.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revision.audit_geometry import paired_group_interval
from revision.evaluation import end_to_end_ct, finite_json
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.locked_eval import _neural_secondary

PREDICTION_KEYS = ("energy_prediction", "logf_prediction", "band_probability",
                   "peak_energy_prediction", "peak_logf_prediction", "peak_logwidth_prediction",
                   "ct_probability", "nto_prediction")
TARGET_KEYS = ("energy_target", "logf_target", "band_target", "peak_energy_target",
               "peak_logf_target", "peak_mask", "ct_target", "ct_mask", "nto_target",
               "nto_mask", "peak_logwidth_target")
SOURCES = {
    "dft": "revision/results/geometry_validation/{model}_dft_r0/predictions.npz",
    "xtb": "revision/results/geometry_validation/{model}_xtb_r0/predictions.npz",
    "csd": "revision/results/csd_validation/{model}/predictions.npz",
    "uff": "revision/results/uff_validation/{model}/predictions.npz",
    "mlip": "revision/results/{mlip_results}/{model}_{cohort}/predictions.npz",
}


# Fingerprint a file, then load and reorder its saved arrays to match the requested list of
# molecules.
def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path, selected_ids):
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["molecule_ids"].tolist()
        if len(ids) != len(set(ids)) or not set(selected_ids).issubset(ids):
            raise ValueError(f"Missing or duplicate IDs: {path}")
        # Slice the molecule dimension consistently across predictions, targets and masks so the
        # following comparisons refer to the same complexes.
        index = {value: i for i, value in enumerate(ids)}
        order = [index[value] for value in selected_ids]
        arrays = {}
        for key in PREDICTION_KEYS:
            value = archive[key][:, order]
            if value.shape[0] != 5 or not np.isfinite(value).all():
                raise ValueError(f"Invalid five-member prediction: {path} {key}")
            arrays[key] = value
        for key in TARGET_KEYS:
            arrays[key] = archive[key][order]
        arrays["molecule_ids"] = np.asarray(selected_ids)
    return arrays


# Average the member predictions and summarize errors by solvent, including the first state, all
# states and additional properties.
def summarize(arrays):
    secondary = _neural_secondary(arrays)
    energy = arrays["energy_prediction"].mean(axis=0)
    logf = arrays["logf_prediction"].mean(axis=0)
    out = {}
    for s, solvent in enumerate(C.SOLVENTS):
        report = secondary["solvents"][solvent]
        out[solvent] = {
            "energy_mae_eV": float(np.abs(energy[:, s] - arrays["energy_target"][:, s]).mean()),
            "s1_mae_eV": float(np.abs(energy[:, s, 0] - arrays["energy_target"][:, s, 0]).mean()),
            "logf_mae": float(np.abs(logf[:, s] - arrays["logf_target"][:, s]).mean()),
            "oscillator": report["oscillator"], "spectrum": report["spectrum"],
            "bands": report["bands"], "peaks": report["peaks"],
            "ct_conditional": report["ct"], "ct_model_gated": end_to_end_ct(arrays, s),
            "nto": report["nto"],
        }
    return finite_json(out)


# Subtract the DFT-input error for each molecule and resample identity groups to estimate the
# uncertainty in that paired difference.
def paired_against_dft(arrays, dft, groups):
    """Molecule-level paired difference in 30-state energy MAE, source minus DFT."""
    prediction = arrays["energy_prediction"].astype(float).mean(0)
    reference = dft["energy_prediction"].astype(float).mean(0)
    target = arrays["energy_target"].astype(float)
    error = np.abs(prediction - target).mean(-1)
    baseline = np.abs(reference - target).mean(-1)
    out = {}
    for s, solvent in enumerate(C.SOLVENTS):
        out[solvent] = paired_group_interval(error[:, s] - baseline[:, s], groups)
    return out


# Check whether a prediction file covers the entire requested cohort before including that source.
def covers(path, ids):
    """True when a saved prediction archive contains every requested molecule."""
    with np.load(path, allow_pickle=False) as archive:
        return set(ids).issubset(archive["molecule_ids"].tolist())


# For one cohort, load each available geometry source, verify comparability and collect its metrics
# for each model.
def run_cohort(models, cohort, ids, identities, report_key, report, mlip_results="mlip_validation"):
    for model in models:
        paths = {name: C.REPO_ROOT / template.format(model=model, cohort=cohort, mlip_results=mlip_results)
                 for name, template in SOURCES.items()}
        # A source enters a cohort only if it covers every molecule in it. UFF,
        # for instance, exists only for its own 856-complex subset.
        available = {name: path for name, path in paths.items() if path.exists() and covers(path, ids)}
        if "dft" not in available:
            raise ValueError(f"DFT reference does not cover the {report_key} cohort for {model}")
        anchor = load(available["dft"], ids)
        groups = identities.loc[ids, "identity_group"].to_numpy()
        entry = {"n": len(ids), "ids_sha256": object_sha256(list(ids)),
                 "sources_present": sorted(available), "source_sha256": {}, "sources": {},
                 "paired_energy_difference_from_dft": {}}
        for name, path in available.items():
            arrays = load(path, ids)
            for key in TARGET_KEYS:
                if not np.array_equal(arrays[key], anchor[key], equal_nan=True):
                    raise ValueError(f"Reference target mismatch: {model} {name} {key}")
            entry["source_sha256"][name] = digest(path)
            entry["sources"][name] = summarize(arrays)
            if name != "dft":
                entry["paired_energy_difference_from_dft"][name] = paired_against_dft(arrays, anchor, groups)
        report[report_key][model] = entry
        print(f"{report_key}/{model}: {len(ids)} molecules, sources {sorted(available)}", flush=True)


# Load the predetermined geometry eligibility record and run the paired and extended cohorts
# separately before writing the report.
def main(args):
    out = C.REPO_ROOT / args.out
    if out.exists():
        raise RuntimeError("MLIP geometry analysis already exists")
    eligibility = json.loads((C.REPO_ROOT / args.eligibility).read_text())
    if eligibility["test_targets_read"] or eligibility["prediction_errors_used_for_selection"]:
        raise ValueError("Invalid MLIP eligibility scope")
    identities = pd.read_csv(C.REPO_ROOT / "outputs/phase1/splits/identity_groups.csv").set_index("id", verify_integrity=True)
    report = {
        "scope": "Saved validation predictions only; unchanged original DFT-geometry targets",
        "selection_or_calibration": "None",
        "interpretation": ("Recovery of the original DFT-geometry TD-DFT targets from alternative coordinate inputs. "
                           "No TD-DFT calculation was performed at any alternative geometry."),
        "mlip_eligibility_sha256": sha256_file(C.REPO_ROOT / args.eligibility),
        "paired_five_source": {}, "mlip_extended": {},
        "script_sha256": sha256_file(Path(__file__)),
    }
    models = ("painn_3d", "schnet_3d")
    report["mlip_results_directory"] = args.mlip_results
    run_cohort(models, "paired_856", eligibility["paired_uff_cohort_ids"], identities, "paired_five_source", report, args.mlip_results)
    run_cohort(models, "extended_csd_eligible", eligibility["eligible_validation_ids"], identities, "mlip_extended", report, args.mlip_results)
    out.write_text(json.dumps(finite_json(report), indent=2, allow_nan=False) + "\n")
    print(f"{out}: five-source paired and extended MLIP comparison written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eligibility", default="revision/protocol_mlip_eligibility.json")
    parser.add_argument("--mlip-results", default="mlip_validation")
    parser.add_argument("--out", default="revision/results/mlip_geometry_comparison_20261023.json")
    main(parser.parse_args())
