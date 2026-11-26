from dataclasses import replace

import pytest
import numpy as np

from tmqmg_es.train.oscillator_followup import _numeric_delta, _raw_f_metrics
from tmqmg_es.train.trainer import (
    TrainConfig,
    _validate_config,
    checkpoint_score,
)


def oscillator_followup_config() -> TrainConfig:
    return TrainConfig(
        model_id="painn_3d",
        backbone="painn",
        regime="A",
        confirmatory=False,
        study_status="post_confirmatory_oscillator_followup",
        require_valid_checkpoint=True,
        loss_weights={"f": 1.0},
        checkpoint_selection="joint_energy_logf",
        checkpoint_energy_scale_eV=0.15,
        checkpoint_logf_scale=0.05,
        checkpoint_energy_fraction=0.5,
        out_dir=(
            "/scratch/ismael/tmqmg_es_data/v2_followup/"
            "oscillator_strength_v1/runs/painn_3d_seed2737188456"
        ),
    )


def test_joint_checkpoint_score_is_dimensionless_equal_weighted_sum():
    cfg = oscillator_followup_config()
    validation = {
        "joint_molecule_mae_eV": 0.15,
        "joint_logf_mae": 0.05,
    }
    assert checkpoint_score(validation, cfg) == pytest.approx(1.0)


def test_original_checkpoint_rule_remains_energy_only():
    cfg = TrainConfig()
    validation = {
        "joint_molecule_mae_eV": 0.123,
        "joint_logf_mae": 999.0,
    }
    assert checkpoint_score(validation, cfg) == pytest.approx(0.123)


def test_oscillator_followup_protocol_is_accepted_exactly():
    _validate_config(oscillator_followup_config())


@pytest.mark.parametrize(
    "changed",
    [
        {"loss_weights": {"f": 0.9}},
        {"checkpoint_logf_scale": 0.06},
        {"checkpoint_energy_fraction": 0.6},
        {"model_id": "schnet_3d", "backbone": "schnet"},
        {"require_valid_checkpoint": False},
        {"out_dir": "/scratch/not-isolated"},
    ],
)
def test_oscillator_followup_rejects_protocol_drift(changed):
    with pytest.raises(ValueError):
        _validate_config(replace(oscillator_followup_config(), **changed))


def test_oscillator_followup_protocol_declares_validation_only_scope():
    from tmqmg_es import config as C

    protocol = (
        C.REPO_ROOT
        / "protocol/followups/OSCILLATOR_STRENGTH_V1_PROTOCOL.md"
    ).read_text()
    assert "validation-only follow-up" in protocol
    assert "No locked-test molecule" in protocol
    assert "No manuscript result will be replaced automatically" in protocol


def test_cache_amendment_preserves_scientific_protocol():
    from tmqmg_es import config as C

    amendment = (
        C.REPO_ROOT
        / "protocol/followups/amendments/OSCILLATOR_0001_CACHE_ISOLATION.md"
    ).read_text()
    assert "before any training epoch" in amendment
    assert "No target value, validation metric, test information" in amendment
    assert "remain unchanged" in amendment

    submit = (
        C.REPO_ROOT
        / "scripts/vulcan/submit_painn_oscillator_strength_followup.sh"
    ).read_text()
    assert "prepare_painn_oscillator_strength_followup.sbatch" in submit
    assert 'dependency="afterok:${PREP_JOB}"' in submit


def test_raw_f_metrics_apply_inverse_log1p_transform():
    target_f = np.array([0.0, 0.005, 0.05, 0.20])
    prediction_f = np.array([0.01, 0.005, 0.10, 0.10])
    result = _raw_f_metrics(np.log1p(prediction_f), np.log1p(target_f))
    assert result["all"]["mae"] == pytest.approx(0.04)
    assert result["f_lt_0.01"]["n"] == 2
    assert result["f_ge_0.05"]["n"] == 2
    assert result["f_ge_0.10"]["n"] == 1


def test_numeric_delta_preserves_nested_metric_structure():
    delta = _numeric_delta(
        {"metric": {"mae": 0.04}, "label": "candidate"},
        {"metric": {"mae": 0.05}, "label": "baseline"},
    )
    assert delta["metric"]["mae"] == pytest.approx(-0.01)
    assert delta["label"] is None
