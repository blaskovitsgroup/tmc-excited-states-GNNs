"""Hash-bound graph preparation without reading or altering training caches."""

import json
from pathlib import Path

import numpy as np

from revision.generalization_evaluation_gate import scoped_file
from revision.generalization_neural_predict import member_records, prediction_graph, scoped_path
from revision.generalization_outer_inputs import load_outer_table
from tmqmg_es import config as C
from tmqmg_es.data.dataset import build_data
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.trainer import TrainConfig


def verified_graphs(root, table, ids, cfg, manifest):
    """Low-level builder for supplied rows, also usable on inner readiness fixtures."""
    if cfg.regime not in ("A", "G"):
        raise ValueError("Unsupported evaluation input regime")
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if table.index.tolist() != ids or len(set(ids)) != len(ids):
        raise ValueError("Graph rows must follow exact unique cohort order")
    graph_type = cfg.natqg_type if cfg.regime in ("C", "G") else None
    if (manifest["ids_sha256"] != object_sha256(ids) or manifest["cutoff"] != cfg.cutoff
            or manifest["regime"] != cfg.regime or manifest["natqg_type"] != graph_type
            or set(manifest["molecules"]) != set(ids)):
        raise ValueError("Graph manifest differs from selected input configuration")
    xyz = scoped_path(root, manifest["xyz_directory"])
    gml = scoped_path(root, manifest["gml_directory"]) if graph_type else None
    if gml is not None and gml.name != graph_type + "_graphs":
        raise ValueError("GML directory does not identify the selected graph type")
    output, checked = [], {}
    for name in ids:
        if not isinstance(name, str) or Path(name).name != name or name in (".", ".."):
            raise ValueError("Invalid molecule identifier")
        row = manifest["molecules"][name]
        required = {"xyz_sha256", "gml_sha256"} if gml else {"xyz_sha256"}
        if set(row) != required:
            raise ValueError("Incomplete or unexpected graph evidence")
        paths = [(xyz/(name+".xyz"), row["xyz_sha256"])]
        if gml:
            paths.append((gml/(name+".gml"), row["gml_sha256"]))
        for path, digest in paths:
            # Check where the resolved path points before using it. A relative path can still lead
            # outside the expected directory.
            if not path.resolve().is_relative_to(root.resolve()) or sha256_file(path) != digest:
                raise ValueError("Graph source changed or escaped project")
        graph = build_data(table.loc[name], xyz, cfg.cutoff, gml)
        if graph is None or graph.mol_id != name:
            raise ValueError("Missing or mismatched graph; no molecule exclusion allowed")
        z, pos = graph.z.numpy(), graph.pos.numpy()
        metals = np.isin(z, [C.SYMBOL_TO_Z[m] for m in C.TRANSITION_METALS])
        if metals.sum() != 1 or not np.isfinite(pos).all():
            raise ValueError("Graph requires one transition metal and finite coordinates")
        for path, digest in paths:
            # Compare the file contents with the recorded fingerprint before relying on this input.
            if sha256_file(path) != digest:
                raise ValueError("Graph source changed during parsing")
            checked[str(path.relative_to(root))] = digest
        output.append(prediction_graph(graph, cfg.regime))
    return output, checked


def load_outer_graphs(root, task_id, authorization_file, execution_source_sha256, cfg, manifest_file):
    table, task, cohort, receipt = load_outer_table(root, task_id, authorization_file, execution_source_sha256)
    _, report, _, _ = member_records(root, task, 0)
    if cfg != TrainConfig(**report["config"]):
        raise ValueError("Graph configuration differs from frozen first member")
    authorization = json.loads(scoped_file(root, authorization_file).read_text())
    readiness = json.loads(scoped_file(root, authorization["readiness_file"]).read_text())
    path = scoped_file(root, manifest_file)
    if readiness["evidence_sha256"].get(manifest_file) != sha256_file(path):
        raise ValueError("Graph manifest is not bound by approved readiness")
    manifest = json.loads(path.read_text())
    if manifest["task_id"] != task_id or manifest["cohort"] != task["cohort"]:
        raise ValueError("Graph manifest belongs to another task")
    graphs, hashes = verified_graphs(root, table, cohort["ids"], cfg, manifest)
    receipt.update(graph_manifest_sha256=sha256_file(path), graph_sources_sha256=hashes,
                   training_cache_used=False, training_cache_modified=False, model_inputs_target_free=True)
    return graphs, table, task, cohort, receipt
