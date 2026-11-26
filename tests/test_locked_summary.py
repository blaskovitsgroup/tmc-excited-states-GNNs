import json

import numpy as np

from tmqmg_es.provenance import sha256_file
from tmqmg_es.train.ensemble_manifest import MODEL_IDS
from tmqmg_es.train.locked_eval import summarize_locked_predictions
from tmqmg_es.train.trainer import FROZEN_SEEDS


def _synthetic_arrays(n_members: int, n_molecules: int, neural: bool) -> dict:
    energy_target = np.full((n_molecules, 2, 30), 2.0, dtype=np.float32)
    offsets = np.linspace(-0.1, 0.1, n_members, dtype=np.float32)
    energy_prediction = np.stack(
        [energy_target + offset for offset in offsets],
        axis=0,
    )
    arrays = {
        "energy_prediction": energy_prediction,
        "energy_target": energy_target,
    }
    if not neural:
        return arrays

    peak_energy = np.empty((n_members, n_molecules, 2, 3), dtype=np.float32)
    peak_energy[..., 0] = 4.0
    peak_energy[..., 1] = 2.0
    peak_energy[..., 2] = 1.0
    arrays.update(
        {
            "logf_prediction": np.zeros(
                (n_members, n_molecules, 2, 30), dtype=np.float32
            ),
            "band_probability": np.full(
                (n_members, n_molecules, 2, 3), 0.5, dtype=np.float32
            ),
            "peak_energy_prediction": peak_energy,
            "peak_logf_prediction": np.zeros(
                (n_members, n_molecules, 2, 3), dtype=np.float32
            ),
            "peak_logwidth_prediction": np.zeros(
                (n_members, n_molecules, 2, 3), dtype=np.float32
            ),
            "ct_probability": np.full(
                (n_members, n_molecules, 2, 4), 0.25, dtype=np.float32
            ),
            "nto_prediction": np.full(
                (n_members, n_molecules, 2, 2), 0.5, dtype=np.float32
            ),
            "logf_target": np.zeros((n_molecules, 2, 30), dtype=np.float32),
            "band_target": np.zeros((n_molecules, 2, 3), dtype=np.float32),
            "peak_energy_target": np.full(
                (n_molecules, 2, 3), np.nan, dtype=np.float32
            ),
            "peak_logf_target": np.full((n_molecules, 2, 3), np.nan, dtype=np.float32),
            "peak_logwidth_target": np.full(
                (n_molecules, 2, 3), np.nan, dtype=np.float32
            ),
            "peak_mask": np.zeros((n_molecules, 2, 3), dtype=bool),
            # Production CT targets share a floating-point target tensor even
            # though the masked values encode integer class indices.
            "ct_target": np.full((n_molecules, 2), -1, dtype=np.float32),
            "ct_mask": np.zeros((n_molecules, 2), dtype=bool),
            "nto_target": np.full((n_molecules, 2, 2), np.nan, dtype=np.float32),
            "nto_mask": np.zeros((n_molecules, 2), dtype=bool),
        }
    )
    arrays["ct_target"][0, :] = 1.0
    arrays["ct_mask"][0, :] = True
    return arrays


def test_locked_summary_end_to_end_with_descriptive_only_model(tmp_path):
    prediction_dir = tmp_path / "predictions"
    output_dir = tmp_path / "results"
    prediction_dir.mkdir()
    molecule_ids = np.asarray(["A", "B", "C", "D"])
    models = {}

    for model_id in MODEL_IDS:
        valid_seeds = list(FROZEN_SEEDS)
        eligible = True
        if model_id == "mace_mp_exact_pretrained":
            valid_seeds = valid_seeds[:3]
            eligible = False
        members = [{"seed": seed, "status": "valid"} for seed in valid_seeds]
        members.extend(
            {"seed": seed, "status": "failed"}
            for seed in FROZEN_SEEDS[len(valid_seeds) :]
        )
        models[model_id] = {
            "members": members,
            "confirmatory_eligible": eligible,
            "validation_calibration": {"epistemic_variance_scale": 1.5},
        }
        arrays = _synthetic_arrays(
            len(valid_seeds),
            len(molecule_ids),
            neural=model_id != "xgboost_descriptors",
        )
        prediction_path = prediction_dir / f"{model_id}.npz"
        np.savez_compressed(
            prediction_path,
            molecule_ids=molecule_ids,
            member_seeds=np.asarray(valid_seeds),
            **arrays,
        )
        metadata = {
            "model_id": model_id,
            "ensemble_manifest_sha256": "",
            "unlock_record_sha256": "",
            "prediction_sha256": sha256_file(prediction_path),
            "n_members": len(valid_seeds),
            "member_seeds": valid_seeds,
            "confirmatory_eligible": eligible,
            "metrics_computed": False,
        }
        (prediction_dir / f"{model_id}.metadata.json").write_text(
            json.dumps(metadata) + "\n"
        )

    ensemble_path = tmp_path / "ensemble.json"
    ensemble = {"models": models, "content_sha256": "synthetic"}
    ensemble_path.write_text(json.dumps(ensemble) + "\n")
    ensemble_hash = sha256_file(ensemble_path)
    unlock_path = tmp_path / "unlock.json"
    unlock_path.write_text(
        json.dumps({"ensemble_manifest_sha256": ensemble_hash}) + "\n"
    )
    unlock_hash = sha256_file(unlock_path)
    for model_id in MODEL_IDS:
        metadata_path = prediction_dir / f"{model_id}.metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["ensemble_manifest_sha256"] = ensemble_hash
        metadata["unlock_record_sha256"] = unlock_hash
        metadata_path.write_text(json.dumps(metadata) + "\n")

    results = summarize_locked_predictions(
        prediction_dir,
        ensemble_path,
        unlock_path,
        output_dir,
    )
    assert (
        results["models"]["painn_3d"]["uncertainty"]["validation_fitted_variance_scale"]
        == 1.5
    )
    mace_comparison = results["confirmatory_comparisons"][1]
    assert mace_comparison["decision"] == "not_tested_ineligible_ensemble"
    serialized = (output_dir / "locked_test_results.json").read_text()
    assert "NaN" not in serialized
    assert "Infinity" not in serialized
    assert (
        json.loads(serialized)["models"]["painn_3d"]["secondary"]["solvents"][
            "gasphase"
        ]["nto"]["metal_fraction_mae"]
        is None
    )
    assert (
        np.asarray(
            json.loads(serialized)["models"]["painn_3d"]["secondary"]["solvents"][
                "gasphase"
            ]["ct"]["confusion_matrix"]
        ).sum()
        == 1
    )
