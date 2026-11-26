import copy
import json

import pytest

from revision.generalization_evaluation_gate import require_authorization
from revision.generalization_evaluation_plan import (
    ELIGIBILITY, NEURAL, PLAN, TIERS, Evidence, check_eligibility, cohort_records,
    declared_contrasts, validate_members,
)
from tmqmg_es.provenance import object_sha256, sha256_file


def eligible():
    ids = [f"M{i:05d}" for i in range(7424)]
    guard = {"status": "frozen", "original_test_count": 7425,
             "eligible_test_count": 7424, "excluded_test_ids": ["KADCOI"],
             "eligible_test_ids": ids, "training_and_validation_ids_changed": False,
             "test_targets_read": False, "test_predictions_used": False}
    return guard, {"test": ["KADCOI", *ids], "train": ["A", "B"], "val": ["C"]}


def test_eligibility_exact_cohort():
    guard, split = eligible()
    assert len(check_eligibility(guard, split)) == 7424
    for field, value in (("eligible_test_ids", guard["eligible_test_ids"][::-1]),
                         ("excluded_test_ids", []), ("test_targets_read", True)):
        changed = {**guard, field: value}
        with pytest.raises(ValueError):
            check_eligibility(changed, split)


def test_no_held_domain_inner_overlap():
    guard, split = eligible()
    record = {"kind": "held_domain", "design": "covariate", "design_key": "x",
              "counts": {"held_out_domain": 1}, "ids_sha256": {"held_out_domain": object_sha256(["B"])}}
    parts = {"train": ["A"], "val": ["C"], "held_out_domain": ["B"], "group_companions_excluded": []}
    designs = {"covariate": {"domains": {"x": {"partitions": parts}}}}
    cohorts, assignments = cohort_records({"studies": {"x": record}}, designs, split, guard)
    assert cohorts["x"]["ids"] == ["B"] and assignments["x"] == "x"
    parts["train"].append("B")
    with pytest.raises(ValueError):
        cohort_records({"studies": {"x": record}}, designs, split, guard)


def test_no_seed_replacement_or_three_member_fallback():
    seeds = [1, 2, 3, 4, 5]
    members = [{"seed": s} for s in seeds]
    validate_members(members, seeds)
    for changed in (members[:3], members[::-1], members[:-1] + [{"seed": 6}]):
        with pytest.raises(ValueError):
            validate_members(changed, seeds)


def test_paired_contrasts_preserve_missing_condition():
    tasks = []
    for study in [*(f"domain_{i}" for i in range(8)), "learning_0.01", "learning_0.1", "learning_0.5", "learning_1.0"]:
        for condition in [*NEURAL, *("descriptor_" + t for t in TIERS)]:
            if (study, condition) != ("learning_0.1", "painn_3d"):
                tasks.append({"task_id": len(tasks), "study": study, "condition": condition})
    contrasts, missing = declared_contrasts(tasks)
    assert len(tasks) == 71 and len(contrasts) == 107 and len(missing) == 7
    assert all("learning_0.1/painn_3d" in (r["left"], r["right"]) for r in missing)
    assert not any("learning_0.1/painn_3d" in (r["left"], r["right"]) for r in contrasts)


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return sha256_file(path)


@pytest.fixture
def approval(tmp_path):
    root = tmp_path / "V3_After_Rev"
    guard, _ = eligible()
    guard_sha = write(root / ELIGIBILITY, guard)
    ids = guard["eligible_test_ids"]
    plan = {"status": "frozen_evaluation_design_not_execution_authorization",
            "test_inference_authorized": False, "held_domain_inference_authorized": False,
            "input_sha256": {ELIGIBILITY: guard_sha},
            "tasks": [{"task_id": 0, "cohort": "test"}],
            "cohorts": {"test": {"kind": "original_test", "ids": ids, "n": len(ids), "ids_sha256": object_sha256(ids)}}}
    plan["content_sha256"] = object_sha256(plan)
    plan_sha = write(root / PLAN, plan)
    message_sha = write(root / "revision/approval_message.json", {
        "role": "user", "text": "Synthetic test fixture only", "message_reference": "test-fixture"})
    smoke_sha = write(root / "revision/smoke.json", {"synthetic_fixture": True})
    ready = {"status": "passed_pre_evaluation_readiness", "protocol_sha256": plan_sha,
             "eligibility_sha256": guard_sha, "execution_source_sha256": "source",
             "native_inner_validation_smoke_passed": True, "independent_local_smoke_passed": True,
             "all_selected_artifact_hashes_verified": True, "all_input_hashes_verified": True,
             "all_cohort_ids_and_support_masks_verified": True, "outer_targets_read": False,
             "test_or_held_domain_inference_performed": False,
             "evidence_sha256": {"revision/smoke.json": smoke_sha}}
    ready_sha = write(root / "revision/readiness.json", ready)
    auth = {"status": "explicit_human_evaluation_authorization", "protocol_sha256": plan_sha,
            "eligibility_sha256": guard_sha, "execution_source_sha256": "source",
            "historical_exposure_acknowledged": True, "no_outer_result_tuning": True,
            "approved_by": "test fixture", "approved_utc": "2026-10-19T15:00:00+00:00", "task_ids": [0],
            "human_message_file": "revision/approval_message.json", "human_message_sha256": message_sha,
            "readiness_file": "revision/readiness.json", "readiness_sha256": ready_sha}
    write(root / "revision/approval.json", auth)
    return root, auth


def test_explicit_approval_required_even_with_eligibility(approval):
    root, _ = approval
    with pytest.raises(ValueError, match="saved human"):
        require_authorization(root, 0, None, "source")
    assert require_authorization(root, 0, "revision/approval.json", "source")[1]["n"] == 7424


@pytest.mark.parametrize("field,value", [("protocol_sha256", "changed"), ("task_ids", []),
    ("execution_source_sha256", "other"), ("human_message_file", "../outside.json"),
    ("readiness_sha256", "changed"), ("no_outer_result_tuning", False),
    ("no_outer_result_tuning", "false"), ("no_outer_result_tuning", 1),
    ("historical_exposure_acknowledged", "true"), ("historical_exposure_acknowledged", 1)])
def test_stale_or_broadened_approval_rejected(approval, field, value):
    root, auth = approval
    changed = copy.deepcopy(auth)
    changed[field] = value
    write(root / "revision/approval.json", changed)
    with pytest.raises(ValueError):
        require_authorization(root, 0, "revision/approval.json", "source")


@pytest.mark.parametrize("field,value", [("native_inner_validation_smoke_passed", 1),
    ("outer_targets_read", 0), ("all_input_hashes_verified", "true")])
def test_readiness_requires_literal_boolean_values(approval, field, value):
    root, auth = approval
    path = root / "revision/readiness.json"
    ready = json.loads(path.read_text())
    ready[field] = value
    auth["readiness_sha256"] = write(path, ready)
    write(root / "revision/approval.json", auth)
    with pytest.raises(ValueError, match="readiness"):
        require_authorization(root, 0, "revision/approval.json", "source")


def test_readiness_cannot_claim_outer_smoke(approval):
    root, auth = approval
    path = root / "revision/readiness.json"
    ready = json.loads(path.read_text())
    ready["outer_targets_read"] = True
    auth["readiness_sha256"] = write(path, ready)
    write(root / "revision/approval.json", auth)
    with pytest.raises(ValueError, match="readiness"):
        require_authorization(root, 0, "revision/approval.json", "source")


def test_bound_evidence_tampering_rejected(approval):
    root, _ = approval
    write(root / "revision/smoke.json", {"changed": True})
    with pytest.raises(ValueError, match="evidence changed"):
        require_authorization(root, 0, "revision/approval.json", "source")


def test_audit_precision_diagnostics_are_not_metric_bounds(tmp_path):
    record = {"test_data_used": False, "held_domain_targets_used": False}
    record["content_sha256"] = object_sha256(record)
    digest = write(tmp_path / "manifest.json", record)
    for suffix, diagnostic in (("native", 1.77), ("local", 0.58)):
        write(tmp_path / f"audit_{suffix}_audit.json", {
            "status": "passed", "manifest_sha256": digest,
            "transformed_target_roundoff_check": {
                "max_float32_ulp_error_against_scalar_float64_expm1": 0.5,
                "native_max_float32_ulp_error_against_scalar_float64_expm1": diagnostic}})
    assert Evidence(tmp_path).ensemble("manifest.json", "audit") == record
    path = tmp_path / "audit_local_audit.json"
    receipt = json.loads(path.read_text())
    receipt["transformed_target_roundoff_check"]["max_float32_ulp_error_against_scalar_float64_expm1"] = 1.01
    write(path, receipt)
    with pytest.raises(ValueError, match="one-ULP"):
        Evidence(tmp_path).ensemble("manifest.json", "audit")
