"""Prepare isolated matched training inputs; never fit or submit models."""

import argparse
import json
from pathlib import Path

import torch

from revision.cheap_topology_dataset import build_smiles_datasets
from revision.cheap_topology_nbo_dataset import build_nbo_datasets
from revision.descriptor_baselines import target_arrays
from revision.prepare_architecture import FAMILIES, audit_targets
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def validate_dataset(datasets, table, partitions):
    for partition in ("train", "val"):
        graphs = datasets[partition]
        ids = [g.mol_id for g in graphs]
        if ids != partitions[partition]:
            raise ValueError("Dataset order differs from frozen matched subset")
        targets = {family: target_arrays(table.loc[ids], family) for family in FAMILIES}
        for index, graph in enumerate(graphs):
            audit_targets(graph, targets, index)
            if (graph.nq_x.shape != (graph.num_nodes, 4)
                    or graph.nq_edge_index.ndim != 2
                    or graph.nq_edge_index.shape[0] != 2
                    or graph.nq_edge_attr.shape != (graph.nq_edge_index.shape[1], 1)
                    or not torch.isfinite(graph.nq_x).all()
                    or not torch.isfinite(graph.nq_edge_attr).all()
                    or graph.nq_edge_index.numel() == 0
                    or graph.nq_edge_index.min() < 0
                    or graph.nq_edge_index.max() >= graph.num_nodes):
                raise ValueError(f"Invalid graph tensors: {graph.mol_id}")
            if any(k in graph for k in ("pos", "z", "edge_index")):
                raise ValueError("Unexpected coordinate attributes")


def main(args):
    root = args.project_root.resolve()
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev":
        raise ValueError("Wrong project root")
    snapshot = C.REPO_ROOT / "source_manifest.json"
    if not snapshot.exists():
        raise ValueError("Preparation requires an immutable execution snapshot")
    for item in json.loads(snapshot.read_text())["files"]:
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(C.REPO_ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Execution snapshot changed")
    protocol_path = root / "revision/protocol_cheap_topology_design.json"
    if sha256_file(protocol_path) != sha256_file(C.REPO_ROOT / "revision/protocol_cheap_topology_design.json"):
        raise ValueError("Execution design mismatch")
    protocol = json.loads(protocol_path.read_text())
    table, _ = load_development(root)
    parts = protocol["partition_ids"]
    out = root / "revision/data/cheap_topology_training"
    if out.exists():
        raise RuntimeError("Preparation output exists; preserve it and reconcile before retry")
    out.mkdir()
    try:
        ids = parts["train"] + parts["val"]
        table.loc[ids].reset_index(drop=True).to_parquet(out / "development.parquet", index=False)
        (out / "split.json").write_text(json.dumps(parts, indent=2) + "\n")
        fingerprint = json.loads((root / "outputs/phase1/data_fingerprint.json").read_text())
        fingerprint.update(
            development_table_sha256=sha256_file(out / "development.parquet"),
            development_split_sha256=sha256_file(out / "split.json"),
            topology_design_sha256=sha256_file(protocol_path),
            original_development_fingerprint_sha256=sha256_file(root / "outputs/phase1/data_fingerprint.json"),
        )
        (out / "fingerprint.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
        caches = {}
        for condition in protocol["conditions"]:
            if condition == "supplied_smiles_binary_mean":
                datasets = build_smiles_datasets(root)
            elif condition == "nbo_connectivity_matched_subset_mean":
                datasets = build_nbo_datasets(root, args.graph_dir)
            else:
                raise ValueError("Unknown condition")
            validate_dataset(datasets, table, parts)
            path = out / f"{condition}.pt"
            torch.save(datasets, path)
            caches[condition] = sha256_file(path)
            del datasets
        receipt = {
            "status": "passed_full_matched_dataset_preparation",
            "protocol_sha256": sha256_file(protocol_path),
            "execution_source_manifest_sha256": sha256_file(snapshot),
            "ids_sha256": {p: object_sha256(v) for p, v in parts.items()},
            "counts": {p: len(v) for p, v in parts.items()},
            "cache_sha256": caches,
            "metadata_sha256": {p: sha256_file(out / p) for p in (
                "development.parquet", "split.json", "fingerprint.json")},
            "test_data_used": False, "training_performed": False,
            "limitation": "In-memory tensors audited before serialization; independent reload audit and native optimizer smoke still required.",
        }
        (out / "preparation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    except BaseException as exc:
        (out / "failure.json").write_text(json.dumps({
            "status": "failed", "error_type": type(exc).__name__, "error": str(exc),
            "partial_outputs_preserved": True,
        }, indent=2) + "\n")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--graph-dir", type=Path, required=True)
    main(parser.parse_args())
