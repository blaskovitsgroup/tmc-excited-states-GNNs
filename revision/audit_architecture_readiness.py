"""Independently verify retrieved cache and optimizer receipts before training."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from revision.architecture_controls import load_protocol, make_config
from revision.descriptor_baselines import target_arrays
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file

CACHE_EXECUTION = "architecture_prepare_smoke_fix_20261014"
TRAIN_EXECUTION = "architecture_training_20261014"
CACHE_SOURCE = "16da93fe2f635fc7d6dadc15bb5ac6cccc78b0147468ab62e11b61e03251c132"
TRAIN_SOURCE = "9d68c2f5eb84161c0dab6fa8066acb343e8bdb6d395d11871708d1bc06024412"
KINDS = ("xyz", "baseline", "u-NatQ", "d-NatQ")
FAMILIES = ("energy", "logf", "band", "peak_energy", "peak_logf", "peak_logwidth", "ct", "nto")


def check_source_records(records, kind, split, matching):
    expected_ids = split["train"] + split["val"]
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if [r["id"] for r in records] != expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Source record molecule IDs/order differ from development split")
    for i, record in enumerate(records):
        part = "train" if i < len(split["train"]) else "val"
        if (record["partition"] != part
                or record["xyz_sha256"] != matching.loc[record["id"], "dft_sha256"]):
            raise ValueError("Source record partition or DFT geometry hash differs")
        if kind != "xyz":
            digest = record["gml_sha256"]
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid GML source hash")
            n, m = record["source_edges"], record["message_edges"]
            # Undirected self-loops, if present, are not duplicated.
            if not 0 <= n <= m <= 2*n or (kind == "d-NatQ" and n != m):
                raise ValueError("Source/message edge multiplicity is inconsistent")
            if not isinstance(record["xyz_and_graph_atomic_order_equal"], bool):
                raise ValueError("Missing atom-order comparison")


def check_smoke(receipt, candidate, protocol, protocol_hash, cache_receipt, cache_hash):
    kind = "xyz" if candidate["condition"]["model"] in ("schnet_3d", "painn_3d") else {
        "graph_baseline": "baseline", "graph_unatq": "u-NatQ", "graph_dnatq": "d-NatQ",
        "painn_baseline_fusion": "baseline", "painn_unatq_fusion": "u-NatQ", "painn_dnatq_fusion": "d-NatQ",
    }[candidate["condition"]["model"]]
    expected = {"status": "passed", "protocol_sha256": protocol_hash, "condition": candidate["condition"],
                "seed": protocol["seeds"][0], "n_steps": 2, "all_heads_finite": True, "n_states": 30,
                "trained_weights_discarded": True, "test_data_used": False,
                "capacity": candidate["capacity"], "source_manifest_sha256": TRAIN_SOURCE,
                "cache_audit": {"kind": kind, "receipt_sha256": cache_hash,
                                "cache_files_sha256": cache_receipt["cache_files_sha256"]}}
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("Optimizer receipt differs from the frozen condition or audited inputs")
    if len(receipt["losses"]) != 2 or not np.isfinite(receipt["losses"]).all():
        raise ValueError("Optimizer losses are missing or nonfinite")
    if not receipt["device"].startswith("cuda") or not receipt.get("slurm_job_id"):
        raise ValueError("Missing native GPU/SLURM smoke provenance")
    cfg = make_config(Path("/scratch/ismael/V3_After_Rev"), candidate["condition"], protocol["seeds"][0])
    if receipt["config_sha256"] != object_sha256(asdict(cfg)):
        raise ValueError("Native optimizer configuration changed")


def main(args):
    root = C.REPO_ROOT
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Refusing to replace architecture readiness audit")
    protocol = load_protocol(root)
    protocol_hash = sha256_file(root / "revision/protocol_architecture.json")
    verify_snapshot(root, CACHE_EXECUTION, CACHE_SOURCE)
    verify_snapshot(root, TRAIN_EXECUTION, TRAIN_SOURCE)
    table, split = load_development(root)
    matching = pd.read_csv(root / "revision/data/tmQM_2024/matched_geometries.csv").set_index("id", verify_integrity=True)
    counts = {p: {f: target_arrays(table.loc[split[p]], f)[1].sum(0).tolist() for f in FAMILIES}
              for p in ("train", "val")}
    files, caches, source_summary = {}, {}, {}
    for kind in KINDS:
        path = root / "revision/results/architecture_cache_audit" / f"{kind}.json"
        receipt = json.loads(path.read_text())
        expected = {"status": "passed", "scope": "development_only", "test_data_used": False,
                    "kind": kind, "smoke": False, "counts": protocol["counts"],
                    "ids_sha256": protocol["ids_sha256"], "all_target_family_valid_counts": counts,
                    "all_geometry_sources_verified": True, "all_cache_targets_and_masks_checked": True,
                    "independent_networkx_replay": kind != "xyz", "protocol_sha256": protocol_hash,
                    "source_manifest_sha256": CACHE_SOURCE}
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Incomplete/mismatched full input receipt: {kind}")
        sources = path.with_suffix(".sources.json")
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(sources) != receipt["source_records_sha256"]:
            raise ValueError("Source record changed after native audit")
        if receipt["script_sha256"] != sha256_file(root / "revision/executions" / CACHE_EXECUTION / "revision/prepare_architecture.py"):
            raise ValueError("Unexpected native input-audit code")
        records = json.loads(sources.read_text())
        check_source_records(records, kind, split, matching)
        if (len(receipt["cache_files_sha256"]) != 3
                or any(not p.startswith("revision/cache/architecture/processed/") for p in receipt["cache_files_sha256"])):
            raise ValueError("Wrong cache location or incomplete cache artifact map")
        for artifact in (path, sources):
            files[str(artifact.relative_to(root))] = sha256_file(artifact)
        caches[kind] = receipt
        source_summary[kind] = {"rows": len(records), "graph_xyz_element_order_mismatch_count":
                                sum(not r["xyz_and_graph_atomic_order_equal"] for r in records) if kind != "xyz" else 0}
    for candidate in protocol["conditions"]:
        name = candidate["condition"]["name"]
        path = root / "revision/results/architecture_optimizer_smoke" / f"{name}.json"
        receipt = json.loads(path.read_text())
        kind = receipt["cache_audit"]["kind"]
        if kind not in KINDS:
            raise ValueError("Unexpected optimizer cache kind")
        cache_path = root / "revision/results/architecture_cache_audit" / f"{kind}.json"
        check_smoke(receipt, candidate, protocol, protocol_hash, caches[kind], sha256_file(cache_path))
        files[str(path.relative_to(root))] = sha256_file(path)
    result = {"status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "architecture_training_readiness_only", "test_inference_authorized": False,
              "test_data_used": False, "protocol_sha256": protocol_hash, "conditions": len(protocol["conditions"]),
              "planned_training_runs": protocol["new_fits"], "counts": protocol["counts"],
              "cache_source_manifest_sha256": CACHE_SOURCE, "training_source_manifest_sha256": TRAIN_SOURCE,
              "all_target_family_valid_counts": counts, "source_summary": source_summary,
              "verified_receipt_and_source_records_sha256": files,
              "verification_scope": "Local verification of all source-row geometry hashes, IDs, masks/counts, immutable sources and all 15 native optimizer receipts. Full source-GML/feature/edge replay and cache tensors were audited natively; each training launch must verify those cache hashes again. No model-selection or test result used.",
              "script_sha256": sha256_file(Path(__file__))}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "passed", "conditions": result["conditions"], "sources": source_summary}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
