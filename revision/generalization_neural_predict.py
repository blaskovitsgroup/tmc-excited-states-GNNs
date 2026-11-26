"""Selected neural inference on caller-supplied inputs; no cohort/target loader."""

import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from revision.generalization_neural import check_outputs
from revision.generalization_prediction_arrays import bundle, neural_families, validate_family
from revision.predict_geometry import PREDICTION_HEADS
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.trainer import TrainConfig, build_model

PLAN = "revision/protocol_generalization_evaluation.json"
PLAN_SHA = "dedf2afdcaf38b76444fb0ae970de2740cd20e4329118682513c1c32e1795193"
KINDS = {"generalization_neural", "architecture_neural", "original_neural"}


def scoped_path(root, relative):
    path = (root / relative).resolve()
    # Check where the resolved path points before using it. A relative path can still lead outside
    # the expected directory.
    if Path(relative).is_absolute() or not path.is_relative_to(root.resolve()):
        raise ValueError("Neural artifact is outside the isolated revision")
    return path


def frozen_task(root, task):
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or sha256_file(root / PLAN) != PLAN_SHA:
        raise ValueError("Wrong root or changed evaluation design")
    plan = json.loads((root / PLAN).read_text())
    if task not in plan["tasks"] or task["kind"] not in KINDS:
        raise ValueError("Neural task differs from the frozen selection")
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(scoped_path(root, task["manifest"])) != task["manifest_sha256"]:
        raise ValueError("Ensemble manifest changed")
    members = task["selection"]["members"]
    if len(members) != 5 or [m["seed"] for m in members] != plan["seeds"]:
        raise ValueError("All five fixed, ordered members are required")
    if task["kind"] != "generalization_neural" and task["study"] != "learning_1.0":
        raise ValueError("Full-data anchors cannot be used for held domains")
    return plan


def member_records(root, task, index):
    """Hash-check frozen artifacts before parsing or deserializing a checkpoint."""
    frozen_task(root, task)
    if type(index) is not int or not 0 <= index < 5:
        raise ValueError("Unknown neural member")
    member = task["selection"]["members"][index]
    if task["kind"] == "original_neural":
        if member["status"] != "valid":
            raise ValueError("Invalid original member")
        report_relative = member["run_dir"] + "/report.json"
        checkpoint_relative = member["artifact"]
        hashes = {checkpoint_relative: member["artifact_sha256"],
                  report_relative: member["report_sha256"],
                  member["validation_predictions"]: member["validation_predictions_sha256"]}
    else:
        report_relative = member["run_directory"] + "/report.json"
        checkpoint_relative = member["run_directory"] + "/best.pt"
        hashes = {member["run_directory"] + "/" + name: digest
                  for name, digest in member["artifact_sha256"].items()}
    for relative, digest in hashes.items():
        if sha256_file(scoped_path(root, relative)) != digest:
            raise ValueError("Selected neural artifact changed: " + relative)
    report = json.loads(scoped_path(root, report_relative).read_text())
    config = report["config"]
    if (report["status"] != "valid" or config["seed"] != member["seed"]
            or object_sha256(config) != report["config_sha256"]
            or report["checkpoint_sha256"] != hashes[checkpoint_relative]):
        raise ValueError("Selected report/config/checkpoint binding changed")
    if task["kind"] == "original_neural":
        for key in ("config_sha256", "data_fingerprint_sha256"):
            if member[key] != report[key]:
                raise ValueError("Original member provenance changed")
    elif report["best_epoch"] != member["best_epoch"]:
        raise ValueError("Selected epoch changed")
    expected_model = task["condition"].removesuffix("_matched_capacity")
    if config["model_id"] != expected_model or not all(config[k] for k in ("use_ct", "use_nto", "use_peak", "use_band")):
        raise ValueError("Selected model or available heads changed")
    return member, report, scoped_path(root, checkpoint_relative), hashes


def load_member(root, task, index, device):
    member, report, path, hashes = member_records(root, task, index)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["cfg"] != report["config"] or checkpoint["best_epoch"] != report["best_epoch"]:
        raise ValueError("Checkpoint configuration/selected epoch differs from report")
    for key in ("config_sha256", "data_fingerprint_sha256"):
        if checkpoint[key] != report[key]:
            raise ValueError("Checkpoint provenance differs from selected report")
    if any(torch.is_floating_point(v) and not torch.isfinite(v).all() for v in checkpoint["model"].values()):
        raise ValueError("Nonfinite checkpoint weights/buffers")
    # Build only: stored training/cache paths are never opened or rewritten here.
    cfg = TrainConfig(**checkpoint["cfg"])
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.requires_grad_(False).to(device).eval()
    return model, cfg, {"seed": member["seed"], "best_epoch": report["best_epoch"],
                        "config_sha256": report["config_sha256"], "artifact_sha256": hashes}


def prediction_graph(graph, regime):
    """Copy a positive input allowlist, excluding all labels, masks and extras."""
    if regime not in ("A", "G"):
        raise ValueError("Only frozen coordinate and matched-graph conditions are supported")
    keys = ["charge", "mol_id"]
    keys += ["z", "pos", "edge_index", "metal_idx"] if regime == "A" else ["nq_x", "nq_edge_index", "nq_edge_attr"]
    if any(key not in graph for key in keys) or graph.num_nodes is None or graph.num_nodes < 1:
        raise ValueError("Missing molecular input or node count")
    fields = {key: graph[key].clone() if torch.is_tensor(graph[key]) else graph[key] for key in keys}
    if not isinstance(fields["mol_id"], str) or not fields["mol_id"]:
        raise ValueError("Invalid molecule identity")
    if any(torch.is_tensor(v) and torch.is_floating_point(v) and not torch.isfinite(v).all() for v in fields.values()):
        raise ValueError("Nonfinite molecular input")
    return Data(**fields, num_nodes=graph.num_nodes)


@torch.inference_mode()
def predict_member(model, cfg, data, ids, support, device, batch_size=None):
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if not ids or len(set(ids)) != len(ids) or len(data) != len(ids):
        raise ValueError("Nonempty unique ordered input IDs are required")
    if any(module.training for module in model.modules()):
        raise ValueError("Inference requires every module in evaluation mode")
    size = cfg.batch_size if batch_size is None else batch_size
    if type(size) is not int or size < 1:
        raise ValueError("Invalid inference batch size")
    inputs = [prediction_graph(graph, cfg.regime) for graph in data]
    if [graph.mol_id for graph in inputs] != list(ids):
        raise ValueError("Molecular input IDs/order differ from requested IDs")
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    chunks = {key: [] for key in PREDICTION_HEADS}
    observed = []
    for batch in DataLoader(inputs, batch_size=size, shuffle=False):
        observed.extend(batch.mol_id)
        output = model(batch.to(device))
        check_outputs(output, batch.num_graphs)
        for key, head in PREDICTION_HEADS.items():
            values = torch.stack([output[solvent][head] for solvent in C.SOLVENTS], dim=1)
            if key == "band_probability":
                values = values.sigmoid()
            elif key == "ct_probability":
                values = values.softmax(-1)
            chunks[key].append(values.cpu().numpy())
    if observed != list(ids):
        raise ValueError("Prediction loader changed molecule order")
    if any(not torch.equal(before[k], value) for k, value in model.state_dict().items()):
        raise ValueError("Inference mutated model parameters or buffers")
    # Join the pieces in their existing order. The resulting row or column positions follow that
    # order.
    arrays = {key: np.concatenate(values, axis=0)[None] for key, values in chunks.items()}
    families = neural_families(arrays)
    if set(support) != set(families):
        raise ValueError("Incomplete training-support families")
    for family, values in families.items():
        validate_family(values, family, support[family], len(ids), members=1)
    return {family: values[0] for family, values in families.items()}


def predict_ensemble(root, task, data, ids, support, device, batch_size=None):
    plan = frozen_task(root, task)
    predictions = {family: [] for family in plan["families"]}
    records = []
    for index in range(5):
        model, cfg, record = load_member(root, task, index, device)
        values = predict_member(model, cfg, data, ids, support, device, batch_size)
        for family in predictions:
            predictions[family].append(values[family])
        records.append(record)
        del model
    families = {key: {"ids": list(ids), "seeds": plan["seeds"], "prediction": np.stack(values)}
                for key, values in predictions.items()}
    return bundle(families, list(ids), plan["seeds"], support, "neural"), records
