import json

import numpy as np
import pandas as pd
import pytest
from revision.resolve_mlip import strict_force_exclusions

from revision.audit_mlip import collect, maximum_force_norm
from revision.optimize_mlip import CLASH_ANGSTROM, cohort_ids, minimum_distance
from tmqmg_es import config as C


def test_strict_force_resolution_excludes_without_relaxing():
    audit = {"status": "requires_force_review", "force_tolerance_factor": 1.0,
             "force_threshold_eV_per_angstrom": 0.05,
             "force_definition": "maximum per-atom Euclidean force norm (ASE convergence criterion)",
             "force_review_ids": ["B"],
             "rows": [{"id": "A", "recomputed_max_force_eV_per_angstrom": 0.049, "force_within_threshold": True},
                      {"id": "B", "recomputed_max_force_eV_per_angstrom": 0.050015, "force_within_threshold": False}]}
    assert strict_force_exclusions(audit, 0.05) == {"B"}
    audit["rows"][1]["force_within_threshold"] = True
    with pytest.raises(ValueError, match="Inconsistent force flag"):
        strict_force_exclusions(audit, 0.05)
    audit["force_tolerance_factor"] = 1.5
    with pytest.raises(ValueError, match="Unsupported force-review"):
        strict_force_exclusions(audit, 0.05)


def test_force_convergence_uses_vector_norm_and_rejects_nonfinite():
    assert maximum_force_norm([[0.04, 0.04, 0.0]]) == pytest.approx(np.sqrt(0.0032))
    assert maximum_force_norm([[0.04, 0.04, 0.0]]) > 0.05
    with pytest.raises(ValueError, match="Invalid recomputed forces"):
        maximum_force_norm([[np.nan, 0.0, 0.0]])


def test_minimum_distance_detects_overlap():
    separated = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.0, 1.5, 0.0]])
    assert minimum_distance(separated) == pytest.approx(1.5)
    clashing = np.array([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]])
    assert minimum_distance(clashing) < CLASH_ANGSTROM
    assert np.isinf(minimum_distance(np.zeros((1, 3))))


def test_frozen_protocol_is_validation_only_and_pins_the_checkpoint():
    protocol = json.loads((C.REPO_ROOT / "revision/protocol_mlip.json").read_text())
    assert protocol["test_inference_authorized"] is False
    assert protocol["excited_state_targets_read"] is False
    assert protocol["prediction_errors_used_for_selection"] is False
    assert protocol["spin_multiplicity"] == 1
    assert len(protocol["model_selection"]["selected_asset_sha256"]) == 64
    # The rejected alternatives must stay documented rather than disappear.
    assert "graph_longrange" in protocol["model_selection"]["rejected_mace_polar"]
    assert "Hugging Face" in protocol["model_selection"]["rejected_uma"]


def test_paired_cohort_must_be_a_subset_of_csd_eligible():
    protocol = {}
    extraction = pd.DataFrame({"status": ["extracted"]}, index=pd.Index(["A"], name="id"))
    split = {"val": ["A"]}
    assert cohort_ids(protocol, extraction, split, "extended_csd_eligible") == ["A"]


def test_collect_refuses_duplicate_molecules_across_shards(tmp_path):
    frame = pd.DataFrame([{"id": "A", "status": "converged"}])
    frame.to_csv(tmp_path / "relaxation_shard000.csv", index=False)
    frame.to_csv(tmp_path / "relaxation_shard001.csv", index=False)
    (tmp_path / "summary_shard000.json").write_text("{}")
    with pytest.raises(ValueError, match="Duplicate molecule"):
        collect(tmp_path)


def test_collect_merges_disjoint_shards(tmp_path):
    pd.DataFrame([{"id": "A", "status": "converged"}]).to_csv(tmp_path / "relaxation_shard000.csv", index=False)
    pd.DataFrame([{"id": "B", "status": "failed"}]).to_csv(tmp_path / "relaxation_shard001.csv", index=False)
    records, tables, _ = collect(tmp_path)
    assert sorted(records.index) == ["A", "B"]
    assert len(tables) == 2


def test_collect_requires_a_relaxation_table(tmp_path):
    with pytest.raises(ValueError, match="No relaxation table"):
        collect(tmp_path)


def test_state_energy_mae_reduces_over_states_only():
    from revision.analyze_mlip_contrasts_20261023 import state_energy_mae

    # Two ensemble members, three molecules, two solvents, four states.
    target = np.zeros((3, 2, 4))
    member = np.stack([np.full((3, 2, 4), 0.2), np.full((3, 2, 4), 0.4)])
    error = state_energy_mae({"energy_prediction": member, "energy_target": target})
    assert error.shape == (3, 2)
    # The ensemble is averaged before the error is taken, not after.
    assert error == pytest.approx(np.full((3, 2), 0.3))


def test_mlip_contrast_report_is_signed_towards_the_mlip():
    path = C.REPO_ROOT / "revision/results/mlip_contrasts_20261023.json"
    if not path.exists():
        pytest.skip("contrast analysis has not been run in this checkout")
    report = json.loads(path.read_text())
    assert report["bootstrap"] == {"seed": 20261013, "resamples": 2000, "unit": "identity group"}
    assert "Negative favours the MLIP input" in report["sign_convention"]
    paired = report["contrasts"]["paired_five_source"]
    assert paired["n"] == 856
    # The force field must remain the worst comparison, and DFT the best.
    for model in paired["models"].values():
        assert model["uff"]["acetone"]["ci95"][1] < 0
        assert model["dft"]["acetone"]["ci95"][0] > 0


def test_assign_state_sets_charge_spin_and_optional_field():
    from types import SimpleNamespace

    from revision.optimize_mlip import assign_state

    # A stand-in with the two attributes the calculator reads, so the frozen
    # study environment can test this without the MLIP stack.
    atoms = assign_state(SimpleNamespace(info={}, pbc=True), -1, {"spin_multiplicity": 1})
    assert atoms.info["charge"] == -1 and atoms.info["spin"] == 1
    assert "external_field" not in atoms.info and atoms.pbc is False
    atoms = assign_state(SimpleNamespace(info={}, pbc=True), 0,
                         {"spin_multiplicity": 2, "external_field_V_per_angstrom": [0.0, 0.0, 0.0]})
    assert atoms.info["external_field"] == [0.0, 0.0, 0.0]


def test_build_calculator_rejects_unknown_calculator_before_loading():
    from revision.optimize_mlip import build_calculator

    protocol = {"model_selection": {"calculator": "mace_mp", "selected_asset": "x", "selected_asset_sha256": "0"},
                "dtype": "float64"}
    with pytest.raises(ValueError, match="Unsupported MLIP calculator"):
        build_calculator(protocol, "cpu")


def test_fidelity_rmsd_is_invariant_to_permutation_and_rotation():
    from revision.audit_geometry_fidelity_20261023 import assignment_rmsd, coordination_shell

    rng = np.random.default_rng(0)
    z = np.array([26, 7, 7, 6, 6, 8, 1, 1])
    pos = rng.normal(size=(8, 3)) * 1.5
    # Rotate, translate and permute heavy atoms of the same element.
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    perm = np.array([0, 2, 1, 4, 3, 5, 7, 6])
    moved = (pos @ rot.T + 3.0)[perm]
    assert assignment_rmsd(z, pos, z[perm], moved) == pytest.approx(0.0, abs=1e-8)
    stretched = pos.copy(); stretched[5] += 0.3
    assert assignment_rmsd(z, pos, z, stretched) > 0.05
    metal, shell, dist = coordination_shell([26, 7, 1, 6], [[0, 0, 0], [2.0, 0, 0], [0, 1.0, 0], [0, 0, 6.0]])
    assert metal == 26 and dict(shell) == {7: 1} and dist.tolist() == [2.0]
