"""Authorized, cohort-filtered target loading; never a readiness smoke shortcut."""

import json

import pandas as pd

from revision.generalization_evaluation_gate import require_authorization
from revision.generalization_evaluation_plan import PLAN
from tmqmg_es.provenance import object_sha256, sha256_file


def load_outer_table(root, task_id, authorization_file, execution_source_sha256):
    # This gate must precede every table read, including development-held domains.
    task, cohort = require_authorization(root, task_id, authorization_file, execution_source_sha256)
    root = root.resolve()
    plan = json.loads((root/PLAN).read_text())
    protocol_path = "revision/protocol_generalization.json"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root/protocol_path) != plan["input_sha256"][protocol_path]:
        raise ValueError("Changed parent input protocol")
    protocol = json.loads((root/protocol_path).read_text())
    fingerprint_path = "outputs/phase1/data_fingerprint.json"
    if sha256_file(root/fingerprint_path) != protocol["input_sha256"][fingerprint_path]:
        raise ValueError("Changed inherited data fingerprint")
    fingerprint = json.loads((root/fingerprint_path).read_text())
    if cohort["kind"] == "original_test":
        relative, key = "outputs/phase1/cleaned_tmQMg_star.parquet", "cleaned_table_sha256"
    elif cohort["kind"] == "held_domain":
        relative, key = "outputs/phase1/development_cleaned.parquet", "development_table_sha256"
    else:
        raise ValueError("Unknown outer cohort kind")
    source = root/relative
    before = sha256_file(source)
    if before != fingerprint[key]:
        raise ValueError("Outer table source differs from inherited hash")
    ids = cohort["ids"]
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if len(ids) != cohort["n"] or len(set(ids)) != len(ids) or object_sha256(ids) != cohort["ids_sha256"]:
        raise ValueError("Invalid cohort IDs")
    table = pd.read_parquet(source, filters=[("id", "in", ids)])
    if sha256_file(source) != before:
        raise ValueError("Outer source changed during read")
    table = table.set_index("id", verify_integrity=True, drop=False)
    if set(table.index) != set(ids):
        raise ValueError("Filtered table contains missing or extra cohort IDs")
    table = table.loc[ids].copy()
    if table.index.tolist() != ids:
        raise ValueError("Cohort order changed")
    receipt = dict(task_id=task_id, cohort=task["cohort"], n=len(ids), ids_sha256=cohort["ids_sha256"],
                   source=relative, source_sha256=before, protocol_sha256=sha256_file(root/PLAN),
                   authorization_file=authorization_file,
                   authorization_sha256=sha256_file(root/authorization_file),
                   execution_source_sha256=execution_source_sha256,
                   outer_targets_read=True, model_inference_performed=False)
    return table, task, cohort, receipt
