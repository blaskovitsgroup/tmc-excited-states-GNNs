"""Independent, bounded-memory reconstruction of all30-state spectral controls."""

import json
from pathlib import Path

import numpy as np

from revision.generalization_baseline_scoring import load_constants
from tmqmg_es.provenance import sha256_file


def broaden(energy, strength):
    assert energy.shape == strength.shape and energy.shape[1] == 30
    assert np.isfinite(energy).all() and np.isfinite(strength).all()
    assert ((strength >= 0) & (strength <= 1e6)).all()
    grid = np.linspace(.5, 8., 256)
    curve = np.zeros((len(energy), len(grid)))
    for state in range(30):
        distance = grid[None] - energy[:, state, None]
        curve += strength[:, state, None] * np.exp(-distance * distance / .08)
    return curve


def scores(curve, reference):
    assert curve.shape == reference.shape
    dot = np.einsum("ij,ij->i", curve, reference)
    norms = np.sqrt(np.einsum("ij,ij->i", curve, curve) *
                    np.einsum("ij,ij->i", reference, reference))
    return dot / (norms + 1e-12), np.abs(curve - reference).sum(1) / (reference.sum(1) + 1e-12)


def audit(root, directory):
    run = json.loads((directory / "run.json").read_text())
    previous = json.loads((directory / "local_target_regression_audit.json").read_text())
    assert previous["run_sha256"] == sha256_file(directory / "run.json")
    plan_path = root / "revision/protocol_generalization_evaluation.json"
    assert sha256_file(plan_path) == run["protocol_sha256"]
    plan = json.loads(plan_path.read_text())
    task = next(t for t in plan["tasks"] if t["task_id"] == run["task_id"])
    fitted = load_constants(root, task)
    # Verify the saved outputs against the run record before interpreting their values.
    for name, digest in run["output_sha256"].items():
        assert sha256_file(directory / name) == digest
    report = json.loads((directory / "metrics.json").read_text())["baselines"]["spectra"]
    assert report["grid_eV"] == [.5, 8.] and report["grid_points"] == 256 and report["sigma_eV"] == .2
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(directory / "predictions.npz", allow_pickle=False) as data:
        energy, logf = data["energy_target"], data["logf_target"]
        ep, lp = data["energy_prediction"].mean(0), data["logf_prediction"].mean(0)
        reference_mask = data["energy_mask"] & data["logf_mask"]
        supported = data["energy_support"] & data["logf_support"]
        for s, solvent in enumerate(("gasphase", "acetone")):
            reference = reference_mask[:, s].all(1)
            valid = reference & supported[s].all()
            block = report["solvents"][solvent]
            assert block["reference_complete_n"] == int(reference.sum())
            assert block["scored_n"] == int(valid.sum())
            assert block["unsupported_complete_n"] == int((reference & ~valid).sum())
            if not valid.any():
                assert not block["curves"]
                continue
            # Undo the log(1 + x) transform before working in the original units.
            e, f = energy[valid, s], np.expm1(logf[valid, s])
            predicted_e, predicted_f = ep[valid, s], np.expm1(lp[valid, s])
            constants = fitted["spectra"][solvent]
            uniform = np.full(e.shape, constants["uniform_f"])
            truth = broaden(e, f)
            assert block["reference_norm_le_1e_minus12"] == int((np.linalg.norm(truth, axis=1) <= 1e-12).sum())
            assert block["reference_area_sum_le_1e_minus12"] == int((truth.sum(1) <= 1e-12).sum())
            curves = {
                "model_energies_learned_f": broaden(predicted_e, predicted_f),
                "model_energies_uniform_training_f": broaden(predicted_e, uniform),
                "exact_TDDFT_energies_uniform_training_f_oracle": broaden(e, uniform),
                "single_training_average_spectrum": np.broadcast_to(constants["training_average"], truth.shape),
            }
            assert curves.keys() == block["curves"].keys()
            for name, curve in curves.items():
                cosine, iae = scores(curve, truth)
                # Compare the recomputed numbers with their reference values, allowing the stated
                # numerical tolerance.
                np.testing.assert_allclose(block["curves"][name]["cosine"], cosine.mean(), rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(block["curves"][name]["iae"], iae.mean(), rtol=1e-10, atol=1e-12)
    with (directory / "local_spectral_control_audit.json").open("x") as handle:
        json.dump(dict(status="passed_independent_all30_spectral_controls", task_id=run["task_id"],
                       run_sha256=sha256_file(directory / "run.json"), constants_refitted=False), handle, indent=2)
        handle.write("\n")
    print(run["task_id"], "passed spectral controls", flush=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "revision/results/generalization_evaluation").glob("task_*/local_target_regression_audit.json")):
        if not (path.parent / "local_spectral_control_audit.json").exists():
            audit(root, path.parent)
