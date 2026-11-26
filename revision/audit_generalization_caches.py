"""Verify retrieved inner-cache receipts and, when requested, every tensor row."""

import argparse
import json
from pathlib import Path

from torch_geometric.data import InMemoryDataset

from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_inputs import INPUT_TYPES, PROTOCOL_HASH, READINESS_HASH, load_inner, write_json
from revision.prepare_architecture import FAMILIES, audit_targets
from revision.descriptor_baselines import target_arrays
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file

EXECUTION = "generalization_inputs_20261014"
SOURCE = "b9b6e547165a72c8c1590417e1a4c9812d22e86fb48dbd1af2dd97b92e30a796"


def audit(root, study, tensors):
    folder = root / "revision/results/generalization_cache_audit" / study
    out = folder / ("local_tensor_audit.json" if tensors else "local_receipt_audit.json")
    if out.exists():
        raise RuntimeError("Refusing to replace inner cache evidence")
    verify_snapshot(root, EXECUTION, SOURCE)
    table, split, fingerprint, _ = load_inner(root, study)
    ids = split["train"] + split["val"]
    inputs = root / "revision/data/generalization" / study
    readiness = root / "revision/results/architecture_training_readiness.json"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(readiness) != READINESS_HASH:
        raise ValueError("Parent architecture readiness changed")
    ready = json.loads(readiness.read_text())
    files = {}
    targets = {f: target_arrays(table, f) for f in FAMILIES} if tensors else None
    for kind in INPUT_TYPES:
        path = folder / f"{kind}.json"
        r = json.loads(path.read_text())
        parent_path = root / "revision/results/architecture_cache_audit" / f"{kind}.json"
        parent = json.loads(parent_path.read_text())
        if sha256_file(parent_path) != ready["verified_receipt_and_source_records_sha256"][str(parent_path.relative_to(root))]:
            raise ValueError("Parent audit changed after readiness acceptance")
        expected = {"status": "passed", "study": study, "kind": kind, "scope": "inner_only",
                    "test_data_used": False, "held_domain_targets_used": False,
                    "counts": {p: len(v) for p, v in split.items()},
                    "ids_sha256": {p: object_sha256(v) for p, v in split.items()},
                    "protocol_sha256": PROTOCOL_HASH, "readiness_sha256": READINESS_HASH,
                    "parent_cache_receipt_sha256": sha256_file(parent_path),
                    "parent_cache_files_sha256": parent["cache_files_sha256"],
                    "inner_input_audit_sha256": sha256_file(inputs / "audit.json"),
                    "inner_fingerprint_sha256": sha256_file(inputs / "data_fingerprint.json"),
                    "cache_source_fingerprint": object_sha256(fingerprint),
                    "all_graph_tensors_equal_parent": True, "all_targets_and_masks_audited": True,
                    "physically_contains_only_inner_ids": True, "physical_atoms": int(table.n_atoms.sum()),
                    "source_manifest_sha256": SOURCE,
                    "script_sha256": sha256_file(root / "revision/executions" / EXECUTION / "revision/generalization_inputs.py")}
        if any(r.get(k) != v for k, v in expected.items()) or not r.get("slurm_job_id"):
            raise ValueError("Native inner-cache receipt does not match the frozen study")
        cache_files = {root / relative: digest for relative, digest in r["cache_files_sha256"].items()}
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if len(cache_files) != 3 or any(not p.resolve().is_relative_to((root / "revision/cache/generalization" / study / "processed").resolve()) for p in cache_files):
            raise ValueError("Inner cache points outside its own physical storage")
        if tensors:
            for p, digest in cache_files.items():
                if sha256_file(p) != digest:
                    raise ValueError("Retrieved inner cache changed")
            cache_path = next(p for p in cache_files if p.suffix == ".pt")
            order = json.loads(cache_path.with_suffix(".ids.json").read_text())
            meta = json.loads(cache_path.with_suffix(".metadata.json").read_text())
            if order != ids or meta["source_fingerprint"] != object_sha256(fingerprint):
                raise ValueError("Physical cache IDs/fingerprint differ")
            data = InMemoryDataset()
            data.load(cache_path)
            # Check the requested molecule IDs against the recorded IDs before using positions to
            # match the rows.
            if len(data) != len(ids) or data._data.mol_id != ids or data._data.z.numel() != int(table.n_atoms.sum()):
                raise ValueError("Retrieved storage retains excluded molecules/atoms")
            for i, mid in enumerate(ids):
                graph = data.get(i)
                if graph.mol_id != mid or graph.num_nodes != table.loc[mid, "n_atoms"] or graph.charge.item() != table.loc[mid, "charge"]:
                    raise ValueError("Retrieved molecule identity differs")
                audit_targets(graph, targets, i)
        files[str(path.relative_to(root))] = sha256_file(path)
    result = {"status": "passed", "study": study, "test_data_used": False,
              "held_domain_targets_used": False, "protocol_sha256": PROTOCOL_HASH,
              "n_input_types": 4, "counts": {p: len(v) for p, v in split.items()},
              "all_physical_tensor_rows_checked_locally": tensors,
              "scope": "Independent receipt/ID/input/source-hash verification; native audit compared every child tensor with its fully audited parent. Local tensor audit additionally rechecks every retrieved inner target/mask and physical storage when requested.",
              "receipt_sha256": files, "source_manifest_sha256": SOURCE,
              "script_sha256": sha256_file(Path(__file__))}
    write_json(out, result)
    print(json.dumps({"status": "passed", "study": study, "local_tensor_rows": len(ids)*4 if tensors else 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--tensors", action="store_true")
    args = parser.parse_args()
    audit(args.project_root.resolve(), args.study, args.tensors)
