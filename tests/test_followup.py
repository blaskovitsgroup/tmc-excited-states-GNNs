import json

import pytest

from tmqmg_es import config as C
from tmqmg_es.train import followup
from tmqmg_es.train.trainer import FROZEN_SEEDS


def test_followup_identity_and_protocol_are_explicitly_postconfirmatory():
    assert followup.MODEL_ID == "mace_mp0_stable_finetune"
    protocol = followup.PROTOCOL_PATH.read_text()
    assert "post-confirmatory exploratory stability analysis" in protocol
    assert "cannot change the V2 confirmatory result" in protocol
    assert "No seed may be dropped or replaced" in protocol


def test_followup_members_require_every_frozen_seed(monkeypatch, tmp_path):
    def fake_member(_run_dir, _model_id, seed):
        return {
            "seed": seed,
            "status": "failed" if seed == FROZEN_SEEDS[-1] else "valid",
        }

    monkeypatch.setattr(followup, "_load_valid_member", fake_member)
    with pytest.raises(RuntimeError, match="all five fixed seeds"):
        followup._members(tmp_path)


def test_followup_json_writer_refuses_overwrite(tmp_path):
    path = tmp_path / "artifact.json"
    followup._write_new_json(path, {"status": "first"})
    assert json.loads(path.read_text()) == {"status": "first"}
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        followup._write_new_json(path, {"status": "second"})


def test_followup_scheduler_scripts_use_separate_followup_paths():
    scripts = C.REPO_ROOT / "scripts/vulcan"
    audit = (
        scripts / "audit_and_freeze_mace_mp0_stability_followup.sbatch"
    ).read_text()
    predict = (scripts / "predict_mace_mp0_stability_followup.sbatch").read_text()
    summary = (scripts / "summarize_mace_mp0_stability_followup.sbatch").read_text()
    assert "audit-followup-runs" in audit
    assert "audit-followup-outputs" in audit
    assert "freeze-followup" in audit
    assert "predict-followup-test" in predict
    assert "summarize-followup-test" in summary
    assert "audit-followup-release" in summary
    for text in (audit, predict, summary):
        assert "v2_followup/mace_mp0_stability_v1" in text
