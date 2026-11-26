"""Physically isolate audited inner partitions before any transfer-study fit."""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from revision.descriptor_baselines import GROUND_SCALARS, target_arrays
from revision.generalization_protocol import DESIGNS, study_records
from revision.geometry_inputs import revision_output
from revision.prepare_architecture import FAMILIES, INPUT_TYPES, audit_targets
from revision.richer_descriptors import assemble_features, availability
from tmqmg_es import config as C
from tmqmg_es.data.dataset import PREPROCESSING_VERSION, TMQMGDataset
from tmqmg_es.provenance import object_sha256, sha256_file

PROTOCOL = "revision/protocol_generalization.json"
PROTOCOL_HASH = "0b670fb1e12e5932ffb430dc0fa9d416ba14c9d874baba3168a6d746a99e3dfd"
READINESS_HASH = "1455b617926bc64087603d6aa58cd4fd2cc935e25476002290f0637a82495efb"


def load_protocol(root):
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or sha256_file(root / PROTOCOL) != PROTOCOL_HASH:
        raise ValueError("Wrong project or changed generalization protocol")
    protocol = json.loads((root / PROTOCOL).read_text())
    if protocol["test_inference_authorized"] or protocol["held_domain_inference_authorized"]:
        raise ValueError("Preparation requires the original training-only protocol")
    # Verify that the inputs are the same files used to define this calculation.
    for name, digest in protocol["input_sha256"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("Frozen generalization source changed: " + name)
    split = json.loads((root / "outputs/phase1/splits/development.json").read_text())
    designs = {key: json.loads((root / pair[0]).read_text()) for key, pair in DESIGNS.items()}
    if study_records(designs["covariate"], designs["ligand"], split) != protocol["studies"]:
        raise ValueError("Generalization design differs from frozen study records")
    snapshot = C.REPO_ROOT / "source_manifest.json"
    if snapshot.exists():
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(C.REPO_ROOT / PROTOCOL) != PROTOCOL_HASH:
            raise ValueError("Execution and project protocol differ")
        for row in json.loads(snapshot.read_text())["files"]:
            if sha256_file(C.REPO_ROOT / row["path"]) != row["sha256"]:
                raise ValueError("Immutable generalization execution changed")
    return protocol, designs, split


def inner_split(protocol, designs, original, name):
    record = protocol["studies"][name]
    if not record["new_training_required"]:
        raise ValueError("Full-data anchor must be reused, not prepared/refitted")
    design = designs[record["design"]]
    # For a holdout, use the preassigned training and validation IDs. Related molecules excluded with
    # the held-out group must stay out of both.
    if record["kind"] == "held_domain":
        parts = design["domains"][record["design_key"]]["partitions"]
        result = {p: list(parts[p]) for p in ("train", "val")}
        forbidden = set(parts["held_out_domain"]) | set(parts["group_companions_excluded"])
    else:
        result = {"train": list(design["learning_subsets"][record["design_key"]]["train"]),
                  "val": list(original["val"])}
        forbidden = set(original["train"]) - set(result["train"])
    # Check each inner partition against its original IDs, exclusions and recorded order before
    # exposing it to the trainer.
    for part, ids in result.items():
        if (not ids or len(ids) != len(set(ids)) or not set(ids) <= set(original[part])
                or set(ids) & forbidden or len(ids) != record["counts"][part]
                or object_sha256(ids) != record["ids_sha256"][part]):
            raise ValueError("Invalid inner partition: " + part)
    if set(result["train"]) & set(result["val"]):
        raise ValueError("Inner partitions overlap")
    return result


def selected_frame(frame, ids):
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if not frame.index.is_unique or not set(ids) <= set(frame.index) or len(ids) != len(set(ids)):
        raise ValueError("Missing/duplicate requested source row")
    result = frame.loc[ids].copy()
    if result.index.tolist() != ids:
        raise ValueError("Selected row order changed")
    return result


def label_support(table, split):
    result = {}
    for part in ("train", "val"):
        result[part] = {}
        for family in FAMILIES:
            y, mask = target_arrays(table.loc[split[part]], family)
            row = {"valid_counts": mask.sum(0).tolist(),
                   "shared_valid_counts": mask.sum((0, 1)).tolist()}
            if family in ("ct", "band"):
                classes = 4 if family == "ct" else 2
                counts = np.stack([((y == k) & mask).sum(0) for k in range(classes)], axis=-1)
                row["class_counts"] = counts.tolist()
                row["shared_class_counts"] = counts.sum(0).tolist()
            result[part][family] = row
    result["unsupported_neural_outputs"] = {
        f: (np.asarray(result["train"][f]["valid_counts"]) == 0).tolist() for f in FAMILIES}
    result["unsupported_shared_tree_outputs"] = {
        f: (np.asarray(result["train"][f]["shared_valid_counts"]) == 0).tolist() for f in FAMILIES}
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare_tables(root, name, parent_path):
    protocol, designs, original = load_protocol(root)
    split = inner_split(protocol, designs, original, name)
    ids = split["train"] + split["val"]
    folder = revision_output(root / "revision/data/generalization" / name, root=root)
    if folder.exists():
        raise RuntimeError("Refusing to replace inner input evidence")
    rich = json.loads((root / "revision/protocol_richer_descriptors.json").read_text())
    if sha256_file(parent_path) != rich["source_parent_sha256"]:
        raise ValueError("Ground-state source changed")
    for relative, digest in rich["input_files"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Audited richer feature source changed")
    for location in ("native", "local"):
        receipt = json.loads((root / f"revision/results/structural_features_{location}_audit.json").read_text())
        if receipt["status"] != "passed" or receipt["test_data_used"] or receipt["n_rows_checked"] != 66848:
            raise ValueError("Complete richer input audits required")
    source = root / "outputs/phase1/development_cleaned.parquet"
    # Filter before returning any target columns to the preparation process.
    table = pd.read_parquet(source, filters=[("id", "in", ids)]).set_index("id", verify_integrity=True, drop=False)
    if set(table.index) != set(ids):
        raise ValueError("Filtered inner table contains missing/outer IDs")
    table = selected_frame(table, ids)
    base = root / "revision/data/structural_features"
    structural = pd.read_parquet(base / "features.parquet", filters=[("id", "in", ids)])
    structural = selected_frame(structural, ids)
    blocks = json.loads((base / "summary.json").read_text())["blocks"]
    parent = pd.read_csv(parent_path, usecols=["id", "metal_center", *GROUND_SCALARS]).set_index("id", verify_integrity=True)
    parent = selected_frame(parent, ids)
    if not np.array_equal(parent.charge.to_numpy(), table.charge.to_numpy()):
        raise ValueError("Inner source charges differ")
    preparation = pd.read_csv(base / "preparation.csv").set_index("id", verify_integrity=True)
    preparation = selected_frame(preparation, ids)
    support = label_support(table, split)
    folder.mkdir(parents=True)
    table.reset_index(drop=True).to_parquet(folder / "development.parquet", index=False)
    write_json(folder / "split.json", split)
    write_json(folder / "label_support.json", support)
    feature_records = {}
    for tier in protocol["descriptor_training"]["tiers"]:
        features = assemble_features(structural, blocks, parent, tier)
        features.to_parquet(folder / f"{tier['name']}.parquet")
        groups = availability(preparation, parent, tier, blocks)
        groups.to_parquet(folder / f"{tier['name']}_availability.parquet")
        feature_records[tier["name"]] = {"columns": features.columns.tolist(),
                                       "missing_counts": features.isna().sum().astype(int).to_dict(),
                                       "availability_counts": {p: groups.loc[split[p]].sum().astype(int).to_dict()
                                                               for p in split}}
    files = {str(p.relative_to(root)): sha256_file(p) for p in sorted(folder.iterdir())}
    record = {"status": "prepared_pending_independent_audit", "study": name, "scope": "inner_only",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "test_data_used": False, "held_domain_targets_used": False,
              "protocol_sha256": PROTOCOL_HASH, "counts": {p: len(v) for p, v in split.items()},
              "ids_sha256": {p: object_sha256(v) for p, v in split.items()},
              "parent_development_sha256": sha256_file(source),
              "parent_feature_files_sha256": rich["input_files"],
              "parent_ground_scalars_sha256": sha256_file(parent_path),
              "files_sha256": files, "features": feature_records, "script_sha256": sha256_file(Path(__file__))}
    write_json(folder / "preparation.json", record)
    fingerprint = {"source_manifest_sha256": sha256_file(folder / "preparation.json"),
                   "cleaned_table_sha256": sha256_file(folder / "development.parquet"),
                   "development_table_sha256": sha256_file(folder / "development.parquet"),
                   "development_split_sha256": sha256_file(folder / "split.json"),
                   "preprocessing_version": PREPROCESSING_VERSION,
                   "protocol_sha256": PROTOCOL_HASH, "study": name, "scope": "inner_only",
                   "parent_data_fingerprint_sha256": sha256_file(root / "outputs/phase1/data_fingerprint.json")}
    write_json(folder / "data_fingerprint.json", fingerprint)
    print(json.dumps({"study": name, "counts": record["counts"], "status": record["status"]}), flush=True)


def load_inner(root, name, require_audit=True):
    protocol, designs, original = load_protocol(root)
    expected = inner_split(protocol, designs, original, name)
    folder = root / "revision/data/generalization" / name
    record = json.loads((folder / "preparation.json").read_text())
    if (record["study"] != name or record["protocol_sha256"] != PROTOCOL_HASH
            or record["test_data_used"] or record["held_domain_targets_used"]):
        raise ValueError("Wrong inner table provenance")
    for relative, digest in record["files_sha256"].items():
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if not (root / relative).resolve().is_relative_to(folder.resolve()) or sha256_file(root / relative) != digest:
            raise ValueError("Changed or foreign inner input file")
    split = json.loads((folder / "split.json").read_text())
    if split != expected:
        raise ValueError("Saved inner partition differs from frozen design")
    fingerprint = json.loads((folder / "data_fingerprint.json").read_text())
    if (fingerprint["source_manifest_sha256"] != sha256_file(folder / "preparation.json")
            or fingerprint["development_table_sha256"] != sha256_file(folder / "development.parquet")
            or fingerprint["cleaned_table_sha256"] != fingerprint["development_table_sha256"]
            or fingerprint["development_split_sha256"] != sha256_file(folder / "split.json")
            or fingerprint["study"] != name or fingerprint["scope"] != "inner_only"
            or fingerprint["protocol_sha256"] != PROTOCOL_HASH
            or fingerprint["preprocessing_version"] != PREPROCESSING_VERSION):
        raise ValueError("Invalid inner fingerprint")
    if require_audit:
        audit = json.loads((folder / "audit.json").read_text())
        if (audit["status"] != "passed" or audit["study"] != name
                or audit["preparation_sha256"] != sha256_file(folder / "preparation.json")
                or audit["fingerprint_sha256"] != sha256_file(folder / "data_fingerprint.json")
                or audit["test_data_used"] or audit["held_domain_targets_used"]):
            raise ValueError("Independent inner input audit required")
    table = pd.read_parquet(folder / "development.parquet").set_index("id", verify_integrity=True, drop=False)
    if table.index.tolist() != split["train"] + split["val"]:
        raise ValueError("Inner cache/table may not contain outer or reordered rows")
    return table, split, fingerprint, record


def equal_graphs(first, second):
    if set(first.keys()) != set(second.keys()):
        raise ValueError("Child graph attributes changed")
    for key in first.keys():
        a, b = first[key], second[key]
        if torch.is_tensor(a):
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
        elif a != b:
            raise ValueError("Child graph value differs: " + key)


class InnerGraphCache(TMQMGDataset):
    def __init__(self, *args, parent_dataset=None, **kwargs):
        self.parent_dataset = parent_dataset
        super().__init__(*args, **kwargs)
        self.parent_dataset = None

    def process(self):
        if self.parent_dataset is None or self._cleaned is None or self._ids is None:
            raise ValueError("An audited parent and explicit inner rows are required")
        order = self._cleaned["id"].tolist()
        if len(order) != len(set(order)) or set(order) != set(self._ids):
            raise ValueError("Child cache cannot contain extra/missing IDs")
        positions = self.parent_dataset.id_to_index()
        if not set(order) <= set(positions):
            raise ValueError("Audited parent lacks an inner molecule")
        # PyG index subsets still retain the entire parent storage. Re-collate
        # cloned graphs so excluded molecules are physically absent on disk.
        graphs = [self.parent_dataset.get(positions[mid]).clone() for mid in order]
        if [g.mol_id for g in graphs] != order:
            raise ValueError("Parent sidecar and tensor IDs disagree")
        self.save(graphs, self.processed_paths[0])
        write_json(Path(self.processed_paths[0]).with_suffix(".ids.json"), order)
        write_json(self.metadata_path, self._expected_metadata())


def prepare_cache(root, name, kind):
    started = time.monotonic()
    table, split, fingerprint, _ = load_inner(root, name)
    destination = root / "revision/results/generalization_cache_audit" / name / f"{kind}.json"
    if destination.exists():
        raise RuntimeError("Refusing to replace an inner cache audit")
    readiness_path = root / "revision/results/architecture_training_readiness.json"
    if sha256_file(readiness_path) != READINESS_HASH:
        raise ValueError("Original full source/cache audits are not the accepted ones")
    ready = json.loads(readiness_path.read_text())
    path = root / "revision/results/architecture_cache_audit" / f"{kind}.json"
    if sha256_file(path) != ready["verified_receipt_and_source_records_sha256"][str(path.relative_to(root))]:
        raise ValueError("Parent cache receipt changed")
    receipt = json.loads(path.read_text())
    if receipt["status"] != "passed" or receipt["kind"] != kind or receipt["smoke"] or receipt["test_data_used"]:
        raise ValueError("Parent cache audit is not a complete development-only audit")
    for relative, digest in receipt["cache_files_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Parent tensor cache changed after its independent audit")
    parent_path = root / next(p for p in receipt["cache_files_sha256"] if p.endswith(".pt"))
    meta = json.loads(parent_path.with_suffix(".metadata.json").read_text())
    natqg_dir = Path(meta["natqg_dir"]) if meta["natqg_dir"] is not None else None
    parent = TMQMGDataset(parent_path.parent.parent, cutoff=meta["cutoff_angstrom"], tag=meta["tag"],
                          natqg_dir=natqg_dir, source_fingerprint=meta["source_fingerprint"])
    if Path(parent.processed_paths[0]) != parent_path:
        raise ValueError("Unexpected parent cache filename")
    child = InnerGraphCache(root / "revision/cache/generalization" / name,
                           cleaned=table.reset_index(drop=True), ids=split["train"] + split["val"],
                           cutoff=5.0, tag=meta["tag"], natqg_dir=natqg_dir,
                           source_fingerprint=object_sha256(fingerprint), parent_dataset=parent)
    ids = split["train"] + split["val"]
    positions = parent.id_to_index()
    if list(child.id_to_index()) != ids or len(child) != len(ids):
        raise ValueError("Child cache physical molecule count/order differs")
    if child._data.z.numel() != int(table.n_atoms.sum()) or len(child._data.mol_id) != len(ids):
        raise ValueError("Excluded atoms or molecules remain in collated child storage")
    targets = {f: target_arrays(table, f) for f in FAMILIES}
    for i, mid in enumerate(ids):
        graph = child.get(i)
        if graph.mol_id != mid:
            raise ValueError("Inner tensor/sidecar IDs disagree")
        equal_graphs(graph, parent.get(positions[mid]))
        audit_targets(graph, targets, i)
    cache = Path(child.processed_paths[0])
    files = [cache, cache.with_suffix(".metadata.json"), cache.with_suffix(".ids.json")]
    input_dir = root / "revision/data/generalization" / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    record = {"status": "passed", "study": name, "kind": kind, "scope": "inner_only",
              "test_data_used": False, "held_domain_targets_used": False,
              "counts": {p: len(v) for p, v in split.items()},
              "ids_sha256": {p: object_sha256(v) for p, v in split.items()},
              "protocol_sha256": PROTOCOL_HASH, "readiness_sha256": READINESS_HASH,
              "parent_cache_receipt_sha256": sha256_file(path),
              "parent_cache_files_sha256": receipt["cache_files_sha256"],
              "inner_input_audit_sha256": sha256_file(input_dir / "audit.json"),
              "inner_fingerprint_sha256": sha256_file(input_dir / "data_fingerprint.json"),
              "cache_source_fingerprint": object_sha256(fingerprint),
              "all_graph_tensors_equal_parent": True, "all_targets_and_masks_audited": True,
              "physically_contains_only_inner_ids": True, "physical_atoms": int(child._data.z.numel()),
              "cache_files_sha256": {str(p.relative_to(root)): sha256_file(p) for p in files},
              "source_manifest_sha256": sha256_file(C.REPO_ROOT / "source_manifest.json"),
              "elapsed_seconds": time.monotonic() - started,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "script_sha256": sha256_file(Path(__file__))}
    write_json(destination, record)
    print(json.dumps({k: record[k] for k in ("status", "study", "kind", "counts", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--study", required=True)
    parser.add_argument("--cache-kind", choices=INPUT_TYPES)
    parser.add_argument("--parent", type=Path)
    args = parser.parse_args()
    root = args.project_root.resolve()
    if args.cache_kind:
        prepare_cache(root, args.study, args.cache_kind)
    elif args.parent:
        prepare_tables(root, args.study, args.parent)
    else:
        parser.error("Table preparation needs --parent; cache preparation needs --cache-kind")
