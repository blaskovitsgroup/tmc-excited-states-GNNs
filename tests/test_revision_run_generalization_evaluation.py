import numpy as np
import pytest

from revision import run_generalization_evaluation as module


def test_support_uses_frozen_training_counts_only():
    fitted={"continuous":{name:{"counts":[[2]*width,[0]*width]} for name,width in
             (("energy",30),("logf",30),("peak_energy",3),("peak_logf",3),("peak_logwidth",3),("nto",2),("raw_f",30))},
            "classification":{"gasphase":{"ct_counts":[1,0,0,0],"band_counts":[[1,1]]*3},
                              "acetone":{"ct_counts":[0,0,0,0],"band_counts":[[0,0]]*3}}}
    separate=module.training_support(fitted,False)
    shared=module.training_support(fitted,True)
    assert set(separate)=={"energy","logf","band","peak_energy","peak_logf","peak_logwidth","ct","nto"}
    for name in separate:
        assert separate[name][0].all() and not separate[name][1].any()
        assert shared[name].all()


def test_denied_gate_creates_no_output_and_reads_no_target(tmp_path,monkeypatch):
    monkeypatch.setattr(module,"sha256_file",lambda *args:"hash")
    monkeypatch.setattr(module,"git_is_dirty",lambda *args:False)
    monkeypatch.setattr(module,"verify_snapshot",lambda *args:None)
    def deny(*args):raise ValueError("not authorized")
    def forbidden(*args):pytest.fail("Target input accessed after denial")
    monkeypatch.setattr(module,"require_authorization",deny)
    monkeypatch.setattr(module,"load_outer_graphs",forbidden)
    monkeypatch.setattr(module,"load_outer_descriptors",forbidden)
    with pytest.raises(ValueError,match="not authorized"):
        module.evaluate(tmp_path,0,None,"cpu")
    assert list(tmp_path.iterdir())==[]


def test_dirty_execution_rejected_before_gate(tmp_path,monkeypatch):
    monkeypatch.setattr(module,"sha256_file",lambda *args:"hash")
    monkeypatch.setattr(module,"git_is_dirty",lambda *args:True)
    def forbidden(*args):pytest.fail("Authorization checked after dirty-source rejection")
    monkeypatch.setattr(module,"require_authorization",forbidden)
    with pytest.raises(ValueError,match="clean frozen"):
        module.evaluate(tmp_path,0,"authorization","cpu")
