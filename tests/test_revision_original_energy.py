import numpy as np
import pandas as pd
import pytest

from revision.audit_original_energy import check_saved
from tmqmg_es import config as C


def fixture():
    ids = ["A", "B"]
    table = pd.DataFrame({f"E_{i}_{s}_eV": [1., 2.] for s in C.SOLVENTS
                          for i in range(1, 31)}, index=ids)
    saved = {"molecule_ids": np.array(ids)}
    final = {"joint_molecule_mae_eV": .25}
    for s in C.SOLVENTS:
        target = np.repeat(np.array([[1.], [2.]], dtype=np.float32), 30, axis=1)
        saved[f"{s}_target"] = target
        saved[f"{s}_prediction"] = target + .25
        final[f"{s}_mae_eV"] = .25
    return saved, table, ids, {"final_validation": final, "best_val_joint_molecule_mae_eV": .25}


def test_all_states_and_solvents():
    result = check_saved(*fixture())
    assert set(result) == set(C.SOLVENTS)
    assert all(v["per_state_mae_eV"] == [.25] * 30 for v in result.values())


@pytest.mark.parametrize("fault", ["order", "state_count", "nonfinite", "target", "metric"])
def test_invalid_saved_data_rejected(fault):
    saved, table, ids, report = fixture()
    s = C.SOLVENTS[0]
    if fault == "order":
        saved["molecule_ids"] = saved["molecule_ids"][::-1]
    elif fault == "state_count":
        saved[f"{s}_prediction"] = saved[f"{s}_prediction"][:, :29]
    elif fault == "nonfinite":
        saved[f"{s}_prediction"][0, 0] = np.nan
    elif fault == "target":
        saved[f"{s}_target"][0, 0] = 3.
    else:
        report["final_validation"][f"{s}_mae_eV"] = .5
    with pytest.raises((ValueError, AssertionError)):
        check_saved(saved, table, ids, report)
