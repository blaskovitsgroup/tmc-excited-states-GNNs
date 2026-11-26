"""Build isolated development caches and audit source graphs independently."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import torch

from revision.architecture_controls import conditions, load_protocol, make_config
from revision.descriptor_baselines import target_arrays
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.data.natqg import SCHEMAS
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.trainer import FROZEN_SEEDS, make_datasets

INPUT_TYPES = ("xyz", "baseline", "u-NatQ", "d-NatQ")
FAMILIES = ("energy", "logf", "band", "peak_energy", "peak_logf", "peak_logwidth", "ct", "nto")


def partition_ids(split, smoke):
    return {p: split[p][:32] if smoke else split[p] for p in ("train", "val")}


def edge_records(index, attributes):
    return Counter((int(s), int(t), np.asarray(a, dtype=np.float32).tobytes())
                   for (s, t), a in zip(np.asarray(index).T, attributes, strict=True))


def audit_gml(path, kind, graph, molecule_id, charge):
    source = nx.read_gml(path, label=None)
    n = len(graph.z)
    if (source.graph["meta_data"]["id"] != molecule_id or source.graph["feature_charge"] != charge
            or list(source.nodes) != list(range(n)) or source.is_directed() != (kind == "d-NatQ")):
        raise ValueError(f"GML identity/order/direction mismatch: {molecule_id}/{kind}")
    schema = SCHEMAS[kind]
    nodes = np.asarray([[source.nodes[i][key] for key in schema["node"]] for i in source.nodes], np.float32)
    if not np.isfinite(nodes).all():
        raise ValueError("Nonfinite source node attributes")
    np.testing.assert_array_equal(nodes, graph.nq_x.numpy())
    np.testing.assert_array_equal(np.sort(nodes[:, 0]), np.sort(graph.z.numpy()))
    if np.isin(nodes[:, 0], [C.SYMBOL_TO_Z[m] for m in C.TRANSITION_METALS]).sum() != 1:
        raise ValueError("Attributed graph does not contain exactly one transition metal")
    edges, attrs = [], []
    for s, t, data in source.edges(data=True):
        a = np.asarray([data[key] for key in schema["edge"]], np.float32)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite source edge attributes")
        edges.append((s, t))
        attrs.append(a)
        if not source.is_directed() and s != t:
            edges.append((t, s))
            attrs.append(a)
    index = np.asarray(edges, dtype=np.int64).reshape(-1, 2).T
    if edge_records(index, attrs) != edge_records(graph.nq_edge_index.numpy(), graph.nq_edge_attr.numpy()):
        raise ValueError("Cached message edges/attributes differ from independent GML parser")
    return {"id": molecule_id, "gml_sha256": sha256_file(path), "source_edges": source.number_of_edges(),
            "message_edges": int(graph.nq_edge_index.shape[1]),
            "xyz_and_graph_atomic_order_equal": bool(np.array_equal(nodes[:, 0], graph.z.numpy()))}


def audit_geometry(graph, path, expected_hash, row):
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(path) != expected_hash:
        raise ValueError("DFT XYZ differs from frozen geometry match")
    lines = path.read_text().strip().splitlines()
    n = int(lines[0])
    atoms = [line.split() for line in lines[2:]]
    if len(atoms) != n or n != int(row["n_atoms"]) or n != graph.num_nodes:
        raise ValueError("XYZ/target/cache atom count mismatch")
    z = np.asarray([C.SYMBOL_TO_Z[a[0]] for a in atoms], dtype=np.int64)
    pos = np.asarray([[float(x) for x in a[1:4]] for a in atoms], dtype=np.float32)
    if not np.isfinite(pos).all():
        raise ValueError("Nonfinite geometry")
    np.testing.assert_array_equal(z, graph.z.numpy())
    np.testing.assert_array_equal(pos, graph.pos.numpy())
    # Explicit distances in the original float32 input convention, no neighbor cap.
    distances = np.sqrt(np.sum((pos[:, None, :] - pos[None, :, :])**2, axis=-1))
    expected = np.argwhere((distances <= 5.0) & ~np.eye(n, dtype=bool)).T
    if not expected.shape[1]:
        raise ValueError("Empty radius graph would invoke the original nearest-neighbor fallback")
    np.testing.assert_array_equal(expected, graph.edge_index.numpy())
    metal = np.flatnonzero(np.isin(z, [C.SYMBOL_TO_Z[m] for m in C.TRANSITION_METALS]))
    if len(metal) != 1 or graph.metal_idx.item() != metal[0] or graph.metal_z.item() != z[metal[0]]:
        raise ValueError("XYZ metal-index mismatch")
    if graph.charge.item() != row["charge"] or graph.mol_id != row["id"]:
        raise ValueError("Cached molecule ID/charge mismatch")


def audit_targets(graph, targets, index):
    names = {"energy": "E", "logf": "logf", "band": "band", "peak_energy": "peak_E",
             "peak_logf": "peak_f", "peak_logwidth": "sigma", "ct": "ct", "nto": "mfrac"}
    for family, name in names.items():
        y, mask = targets[family]
        expected = y[index].astype(np.float32)
        observed = getattr(graph, name).numpy()[0]
        if family == "ct":
            observed = observed[:, None]
            expected = np.where(np.isfinite(expected), expected, -1)
            np.testing.assert_array_equal(graph.ct_mask.numpy()[0, :, None], mask[index])
        elif family == "nto":
            np.testing.assert_array_equal(np.repeat(graph.nto_mask.numpy()[0, :, None], 2, axis=-1), mask[index])
        elif family.startswith("peak_"):
            np.testing.assert_array_equal(graph.peak_mask.numpy()[0] & np.isfinite(observed), mask[index])
        if family == "peak_logwidth":
            # Work with log(1 + x), which maps a zero to zero and compresses large values.
            observed = np.log1p(np.maximum(observed, 0))
            np.testing.assert_allclose(observed, expected, atol=8*np.finfo(np.float32).eps,
                                       rtol=8*np.finfo(np.float32).eps, equal_nan=True)
        else:
            np.testing.assert_array_equal(observed, expected)
        if not np.isfinite(observed[mask[index]]).all():
            raise ValueError("Nonfinite supervised target")


def main(args):
    root = args.project_root.resolve()
    protocol = load_protocol(root)
    out = revision_output(root / "revision/results/architecture_cache_audit" /
                          f"{args.kind}{'_smoke' if args.smoke else ''}.json", root=root)
    if out.exists():
        raise RuntimeError("Architecture cache audit already exists")
    table, split = load_development(root)
    split = partition_ids(split, args.smoke)
    model = {"xyz": "painn_3d", "baseline": "graph_baseline", "u-NatQ": "graph_unatq", "d-NatQ": "graph_dnatq"}[args.kind]
    condition = next(c for c in conditions() if c["model"] == model and c["readout"] == "mean")
    cfg = make_config(root, condition, FROZEN_SEEDS[0])
    if args.smoke:
        cfg.cache_dir = str(root / "revision/cache/architecture_smoke")
    fingerprint = json.loads(Path(cfg.data_fingerprint_file).read_text())
    started = time.monotonic()
    datasets = make_datasets(table.reset_index(drop=True), split, cfg, Path(cfg.cache_dir), object_sha256(fingerprint))
    matched = pd.read_csv(root / "revision/data/tmQM_2024/matched_geometries.csv").set_index("id", verify_integrity=True)
    records, counts, labels = [], {}, {}
    for part in ("train", "val"):
        ids = split[part]
        dataset = datasets[part]
        if len(dataset) != len(ids):
            raise ValueError("Architecture cache lost development molecules")
        targets = {family: target_arrays(table.loc[ids], family) for family in FAMILIES}
        labels[part] = {family: mask.sum(0).tolist() for family, (_, mask) in targets.items()}
        for i, molecule_id in enumerate(ids):
            graph = dataset[i]
            audit_geometry(graph, C.XYZ_DIR / f"{molecule_id}.xyz", matched.loc[molecule_id, "dft_sha256"], table.loc[molecule_id])
            audit_targets(graph, targets, i)
            record = {"id": molecule_id, "partition": part, "xyz_sha256": matched.loc[molecule_id, "dft_sha256"]}
            if args.kind != "xyz":
                gml = Path(cfg.natqg_root) / f"{args.kind}_graphs" / f"{molecule_id}.gml"
                record.update(audit_gml(gml, args.kind, graph, molecule_id, table.loc[molecule_id, "charge"]))
            records.append(record)
        counts[part] = len(ids)
    cache = Path(datasets["train"].processed_paths[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    source_rows = out.with_suffix(".sources.json")
    source_rows.write_text(json.dumps(records, separators=(",", ":")) + "\n")
    report = {"status": "passed", "scope": "development_only", "test_data_used": False, "kind": args.kind,
              "smoke": args.smoke, "counts": counts, "ids_sha256": {p: object_sha256(split[p]) for p in split},
              "all_target_family_valid_counts": labels, "all_geometry_sources_verified": True,
              "independent_networkx_replay": args.kind != "xyz", "source_records_sha256": sha256_file(source_rows),
              "all_cache_targets_and_masks_checked": True, "elapsed_seconds": time.monotonic() - started,
              "protocol_sha256": sha256_file(root / "revision/protocol_architecture.json"),
              "cache_files_sha256": {str(p.relative_to(root)): sha256_file(p) for p in
                                     (cache, cache.with_suffix(".metadata.json"), cache.with_suffix(".ids.json"))},
              "source_manifest_sha256": sha256_file(C.REPO_ROOT / "source_manifest.json"),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "script_sha256": sha256_file(Path(__file__))}
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if not args.smoke and (counts != protocol["counts"] or report["ids_sha256"] != protocol["ids_sha256"]):
        raise ValueError("Complete architecture cache differs from frozen partitions")
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("status", "kind", "counts", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--kind", choices=INPUT_TYPES, required=True)
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args())
