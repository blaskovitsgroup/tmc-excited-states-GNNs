"""Summarize saved validation heads on the fixed 856-case UFF-eligible cohort."""

import hashlib
import json
from pathlib import Path

import numpy as np

from revision.evaluation import end_to_end_ct, finite_json
from tmqmg_es.train.locked_eval import _neural_secondary


ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "revision/results/paired_geometry_heads_20261022.json"
PREDICTION_KEYS = (
    "energy_prediction", "logf_prediction", "band_probability",
    "peak_energy_prediction", "peak_logf_prediction", "peak_logwidth_prediction",
    "ct_probability", "nto_prediction",
)
TARGET_KEYS = (
    "energy_target", "logf_target", "band_target", "peak_energy_target",
    "peak_logf_target", "peak_mask", "ct_target", "ct_mask", "nto_target",
    "nto_mask", "peak_logwidth_target",
)
SOURCES = {
    "dft": "revision/results/geometry_validation/{model}_dft_r0/predictions.npz",
    "xtb": "revision/results/geometry_validation/{model}_xtb_r0/predictions.npz",
    "csd": "revision/results/csd_validation/{model}/predictions.npz",
    "uff": "revision/results/uff_validation/{model}/predictions.npz",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path, selected_ids):
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["molecule_ids"].tolist()
        # Check the requested molecule IDs against the recorded IDs before using positions to match
        # the rows.
        if len(ids) != len(set(ids)) or not set(selected_ids).issubset(ids):
            raise ValueError(f"Missing or duplicate IDs: {path}")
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
    if arrays["energy_target"].shape != (856, 2, 30):
        raise ValueError(f"Unexpected energy shape: {path}")
    for key in ("energy_target", "logf_target"):
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"Nonfinite reference state values: {path} {key}")
    for key in ("peak_energy_target", "peak_logf_target", "peak_logwidth_target"):
        if not np.isfinite(arrays[key][arrays["peak_mask"]]).all():
            raise ValueError(f"Nonfinite masked peak values: {path} {key}")
    if not np.isfinite(arrays["nto_target"][np.repeat(arrays["nto_mask"][..., None], 2, axis=-1)]).all():
        raise ValueError(f"Nonfinite masked NTO values: {path}")
    return arrays


def summarize(arrays):
    secondary = _neural_secondary(arrays)
    energy = arrays["energy_prediction"].mean(axis=0)
    logf = arrays["logf_prediction"].mean(axis=0)
    out = {}
    for s, solvent in enumerate(("gasphase", "acetone")):
        report = secondary["solvents"][solvent]
        out[solvent] = {
            "energy_mae_eV": float(np.abs(energy[:, s] - arrays["energy_target"][:, s]).mean()),
            "s1_mae_eV": float(np.abs(energy[:, s, 0] - arrays["energy_target"][:, s, 0]).mean()),
            "logf_mae": float(np.abs(logf[:, s] - arrays["logf_target"][:, s]).mean()),
            "raw_f_mae": float(np.abs(np.expm1(logf[:, s]) - np.expm1(arrays["logf_target"][:, s])).mean()),
            "oscillator": report["oscillator"],
            "spectrum": report["spectrum"],
            "bands": report["bands"],
            "peaks": report["peaks"],
            "ct_conditional": report["ct"],
            "ct_model_gated": end_to_end_ct(arrays, s),
            "nto": report["nto"],
        }
    return finite_json(out)


def main():
    report = {
        "scope": "Saved validation predictions only; original DFT targets; fixed common 856 UFF-eligible IDs",
        "selection_or_calibration": "None",
        "models": {},
    }
    for model in ("painn_3d", "schnet_3d"):
        paths = {source: ROOT / template.format(model=model) for source, template in SOURCES.items()}
        with np.load(paths["uff"], allow_pickle=False) as archive:
            selected_ids = archive["molecule_ids"].tolist()
        if len(selected_ids) != 856 or len(set(selected_ids)) != 856:
            raise ValueError(f"Unexpected UFF cohort: {model}")
        anchor = load(paths["uff"], selected_ids)
        model_report = {"n": 856, "source_sha256": {}, "sources": {}}
        for source, path in paths.items():
            arrays = load(path, selected_ids)
            for key in TARGET_KEYS:
                if not np.array_equal(arrays[key], anchor[key], equal_nan=True):
                    raise ValueError(f"Reference mismatch: {model} {source} {key}")
            model_report["source_sha256"][source] = digest(path)
            model_report["sources"][source] = summarize(arrays)
        report["models"][model] = model_report
    RESULT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{RESULT}: two models, four sources, 856 matched validation IDs")


if __name__ == "__main__":
    main()
