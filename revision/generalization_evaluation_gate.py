"""Fail closed before outer target loading or inference, including smoke calls."""

import json
from datetime import datetime
from pathlib import Path

from revision.generalization_evaluation_plan import ELIGIBILITY, PLAN
from tmqmg_es.provenance import object_sha256, sha256_file


def scoped_file(root, relative):
    path = (root / relative).resolve()
    # Check where the resolved path points before using it. A relative path can still lead outside
    # the expected directory.
    if Path(relative).is_absolute() or not path.is_relative_to(root / "revision") or not path.is_file():
        raise ValueError("Evaluation control file must exist inside this revision")
    return path


def require_authorization(root, task_id, authorization_file, execution_source_sha256):
    """Only consume human approval; never create, infer, or broaden approval."""
    root = root.resolve()
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev":
        raise ValueError("Wrong project root")
    plan_path, eligibility_path = root / PLAN, root / ELIGIBILITY
    plan = json.loads(plan_path.read_text())
    if (object_sha256({k: v for k, v in plan.items() if k != "content_sha256"}) != plan["content_sha256"]
            or plan["status"] != "frozen_evaluation_design_not_execution_authorization"
            or plan["test_inference_authorized"] is not False or plan["held_domain_inference_authorized"] is not False
            or sha256_file(eligibility_path) != plan["input_sha256"][ELIGIBILITY]):
        raise ValueError("Changed frozen evaluation design/eligibility")
    tasks = {t["task_id"]: t for t in plan["tasks"]}
    if type(task_id) is not int or task_id not in tasks:
        raise ValueError("Unknown evaluation task")
    if not authorization_file:
        raise ValueError("Separate explicit saved human evaluation authorization required")
    auth = json.loads(scoped_file(root, authorization_file).read_text())
    plan_sha, eligibility_sha = sha256_file(plan_path), sha256_file(eligibility_path)
    if (auth.get("status") != "explicit_human_evaluation_authorization"
            or auth.get("protocol_sha256") != plan_sha or auth.get("eligibility_sha256") != eligibility_sha
            or auth.get("execution_source_sha256") != execution_source_sha256
            or auth.get("historical_exposure_acknowledged") is not True
            or auth.get("no_outer_result_tuning") is not True or not auth.get("approved_by")):
        raise ValueError("Approval absent, wrong scope or stale")
    approved_at = datetime.fromisoformat(auth["approved_utc"])
    if approved_at.tzinfo is None:
        raise ValueError("Approval timestamp must have a timezone")
    allowed = auth.get("task_ids", [])
    if (any(type(i) is not int or i not in tasks for i in allowed)
            or len(allowed) != len(set(allowed)) or task_id not in allowed):
        raise ValueError("Task not explicitly authorized")
    proof_path = scoped_file(root, auth["human_message_file"])
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(proof_path) != auth["human_message_sha256"]:
        raise ValueError("Approval evidence changed")
    proof = json.loads(proof_path.read_text())
    if proof.get("role") != "user" or not proof.get("text") or not proof.get("message_reference"):
        raise ValueError("Human message provenance missing")
    readiness_path = scoped_file(root, auth["readiness_file"])
    if sha256_file(readiness_path) != auth["readiness_sha256"]:
        raise ValueError("Approved readiness receipt changed")
    ready = json.loads(readiness_path.read_text())
    required = {"status": "passed_pre_evaluation_readiness", "protocol_sha256": plan_sha,
                "eligibility_sha256": eligibility_sha, "execution_source_sha256": execution_source_sha256,
                "native_inner_validation_smoke_passed": True, "independent_local_smoke_passed": True,
                "all_selected_artifact_hashes_verified": True, "all_input_hashes_verified": True,
                "all_cohort_ids_and_support_masks_verified": True, "outer_targets_read": False,
                "test_or_held_domain_inference_performed": False}
    if any((ready.get(k) is not v) if type(v) is bool else (ready.get(k) != v) for k, v in required.items()):
        raise ValueError("Implementation readiness is incomplete or does not match approval")
    for relative, digest in ready.get("evidence_sha256", {}).items():
        if sha256_file(scoped_file(root, relative)) != digest:
            raise ValueError("Readiness evidence changed")
    if not ready.get("evidence_sha256"):
        raise ValueError("Readiness has no bound evidence")
    # Verify the plan's metadata bindings again before permitting any target access.
    for relative, digest in plan["input_sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or sha256_file(path) != digest:
            raise ValueError("Frozen plan input changed")
    task = tasks[task_id]
    cohort = plan["cohorts"][task["cohort"]]
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if len(cohort["ids"]) != cohort["n"] or object_sha256(cohort["ids"]) != cohort["ids_sha256"]:
        raise ValueError("Cohort IDs changed")
    if cohort["kind"] == "original_test":
        guard = json.loads(eligibility_path.read_text())
        if cohort["ids"] != guard["eligible_test_ids"] or cohort["n"] != 7424 or "KADCOI" in cohort["ids"]:
            raise ValueError("Original-test eligibility violated")
    return task, cohort
