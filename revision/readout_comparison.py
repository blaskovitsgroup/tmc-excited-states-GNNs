"""Canonical-target comparisons of completed intensive graph readouts."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from revision.architecture_ensembles import PROTOCOL_SHA as ARCHITECTURE_SHA
from revision.audit_neural_validation import check_arrays
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.freeze_xtb_ensemble import combine_members
from revision.model_baseline_comparison import (BASELINE, PROTOCOL as PARENT_PROTOCOL,
    context as parent_context, ensemble, evaluate)
from revision.trivial_baselines import targets
from revision.xtb_training_comparison import contrasts, measurements, member_records
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, object_sha256, runtime_manifest, sha256_file

PROTOCOL = "revision/protocol_readout_comparison.json"
OUTPUT = "revision/results/readout_comparison_validation"
CONDITIONS = ["graph_baseline_mean", "graph_baseline_metal_attention",
              "graph_unatq_mean", "graph_unatq_metal_attention"]
CONTRASTS = [[CONDITIONS[1], CONDITIONS[0]], [CONDITIONS[3], CONDITIONS[2]],
             [CONDITIONS[2], CONDITIONS[0]], [CONDITIONS[3], CONDITIONS[1]]]
FILES = {"metrics.json", "paired.json", "members.json", "per_complex_spectrum_scores.npz"}


def check_ensemble(record, condition, seeds, split, architecture):
    expected = {"status": "frozen_validation_ensemble", "condition": condition,
                "fixed_seeds": seeds, "state_count": 30, "solvents": list(C.SOLVENTS),
                "test_data_used": False, "test_inference_authorized": False,
                "held_domain_inference_authorized": False,
                "train_ids_sha256": object_sha256(split["train"]),
                "validation_ids_sha256": object_sha256(split["val"]),
                "architecture": architecture}
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("Changed ensemble scope, architecture, split or seeds")
    if [row["seed"] for row in record["members"]] != seeds or len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("All five fixed members required in protocol order")
    body = {k: v for k, v in record.items() if k != "content_sha256"}
    if object_sha256(body) != record.get("content_sha256"):
        raise ValueError("Changed ensemble content")


def context(root, *, protocol_path=PROTOCOL, conditions=CONDITIONS, contrast_pairs=CONTRASTS):
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev":
        raise ValueError("Isolated V3 project required")
    protocol = json.loads((root / protocol_path).read_text())
    parent, bp, table, split, groups = parent_context(root)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if (sha256_file(root / protocol_path) != sha256_file(C.REPO_ROOT / protocol_path)
            or sha256_file(root / PARENT_PROTOCOL) != protocol["parent_protocol_sha256"]
            or protocol["conditions"] != conditions or protocol["contrasts"] != contrast_pairs
            or protocol["states"] != 30 or protocol["solvents"] != list(C.SOLVENTS)
            or protocol["test_inference_authorized"] or protocol["held_domain_inference_authorized"]
            or sha256_file(root / "revision/protocol_architecture.json") != ARCHITECTURE_SHA):
        raise ValueError("Changed comparison protocol/scope")
    # Verify that the inputs are the same files used to define this calculation.
    for relative, digest in protocol["input_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Changed bound input: " + relative)
    return protocol, parent, bp, table, split, groups


def load_condition(root, name, parent, table, split):
    path = root / f"revision/protocol_architecture_ensemble_{name}.json"
    record = json.loads(path.read_text())
    ap = json.loads((root / "revision/protocol_architecture.json").read_text())
    architecture = next(x for x in ap["conditions"] if x["condition"]["name"] == name)
    check_ensemble(record, name, parent["seeds"], split, architecture)
    verify_snapshot(root, record["execution"], record["source_manifest_sha256"])
    execution = root / "revision/executions" / record["execution"]
    for relative, digest in record["verified_files_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Changed frozen evidence: " + relative)
    for suffix in ("local_audit", "native_audit"):
        audit = json.loads((root / f"revision/results/architecture_ensemble_{name}_{suffix}.json").read_text())
        if (audit["status"] != "passed" or audit["condition"] != name
                or audit["manifest_sha256"] != sha256_file(path)
                or audit["test_inference_authorized"] or audit["test_inference_performed"]
                or audit["runtime"]["git_dirty"] or audit["runtime"]["git_commit"] != git_commit(execution)
                or audit["script_sha256"] != sha256_file(execution / "revision/audit_architecture_ensemble.py")):
            raise ValueError("Invalid independent ensemble audit")
    members = []
    for row in record["members"]:
        with np.load(root / row["validation_prediction"], allow_pickle=False) as saved:
            arrays = {key: saved[key] for key in saved.files}
        check_arrays(arrays, table, split["val"])
        members.append({"seed": row["seed"], "arrays": arrays})
    return combine_members(members, parent["seeds"], split["val"]), record


def main(args, *, protocol_path=PROTOCOL, output=OUTPUT, conditions=CONDITIONS, contrast_pairs=CONTRASTS, condition_loader=load_condition, member_summary=member_records):
    root = args.project_root.resolve()
    protocol, parent, bp, table, split, groups = context(root, protocol_path=protocol_path, conditions=conditions, contrast_pairs=contrast_pairs)
    source = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source)
    folder = root / output
    if folder.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("New output and clean frozen source required")
    validation = targets(table.loc[split["val"]], bp["families"])
    fitted = json.loads((root / BASELINE / "fitted_constants.json").read_text())
    reports, measured, members = {}, {}, {}
    scores = {"molecule_ids": np.asarray(split["val"])}
    start = time.perf_counter()
    for name in conditions:
        arrays, manifest = condition_loader(root, name, parent, table, split)
        prediction = ensemble(arrays)
        reports[name], spectral = evaluate(validation, prediction, fitted, groups, protocol["bootstrap"])
        scores.update({f"{name}__{k}": v for k, v in spectral.items()})
        measured[name] = {s: measurements(validation, prediction, spectral, i) for i, s in enumerate(C.SOLVENTS)}
        members[name] = {"architecture": manifest["architecture"],
                         "members": member_summary(arrays, validation, parent["seeds"], manifest)}
        print("Compared " + name, flush=True)
    paired = contrasts(measured, groups, protocol)
    folder.mkdir(parents=True)
    for filename, data in (("metrics.json", reports), ("paired.json", paired), ("members.json", members)):
        (folder / filename).write_text(json.dumps(finite_json(data), indent=2, allow_nan=False) + "\n")
    np.savez_compressed(folder / "per_complex_spectrum_scores.npz", **scores)
    record = {"status": "computed_pending_independent_audit", "scope": "saved_validation_only",
              "test_data_used": False, "held_domain_targets_used": False, "new_model_inference": False,
              "source_manifest_sha256": source, "protocol_sha256": sha256_file(root / protocol_path),
              "ids_sha256": bp["ids_sha256"], "input_sha256": protocol["input_sha256"],
              "outputs_sha256": {f: sha256_file(folder / f) for f in sorted(FILES)},
              "elapsed_seconds": time.perf_counter() - start, "runtime": runtime_manifest(C.REPO_ROOT)}
    (folder / "manifest.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    main(parser.parse_args())
