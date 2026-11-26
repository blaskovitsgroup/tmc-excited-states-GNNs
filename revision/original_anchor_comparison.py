"""Descriptive original-versus-revision architecture comparisons on validation."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision.architecture_comparison import CONDITIONS as CONTROLS
from revision.audit_neural_validation import check_arrays
from revision.audit_original_selection import MODELS
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.freeze_xtb_ensemble import combine_members
from revision.model_baseline_comparison import load_run
from revision.original_anchor_ensembles import check_receipts
from revision.readout_comparison import load_condition as load_control, main as compare
from tmqmg_es.provenance import object_sha256, sha256_file

PROTOCOL = "revision/protocol_original_anchor_comparison.json"
OUTPUT = "revision/results/original_anchor_comparison_validation"
ORIGINALS = [*MODELS, "schnet_3d", "painn_3d"]
CONDITIONS = [*("original_" + m for m in ORIGINALS), *CONTROLS]
# List the pairs of conditions to compare. Each pair fixes the order of the two models when the
# difference is reported.
CONTRAST_GROUPS = {
    "graph_readout_and_capacity_vs_original": [
        [f"graph_{g}_{mode}", f"original_graph_{g}"]
        for g in ("baseline", "unatq", "dnatq")
        for mode in ("mean", "metal_attention", "matched_capacity")],
    "hybrid_attention_vs_original": [
        [f"painn_{g}_fusion_metal_attention", f"original_painn_{g}_fusion"]
        for g in ("baseline", "unatq", "dnatq")],
    "coordinate_mean_vs_original": [[f"{m}_3d_mean", f"original_{m}_3d"] for m in ("schnet", "painn")],
    "schnet_capacity_vs_original": [["schnet_3d_matched_capacity", "original_schnet_3d"]],
    "matched_graph_vs_original_painn": [[f"graph_{g}_matched_capacity", "original_painn_3d"]
                                         for g in ("baseline", "unatq", "dnatq")],
}
# Pass the pairs to the comparison routine in the order defined above.
CONTRASTS = [pair for group in CONTRAST_GROUPS.values() for pair in group]


def load_condition(root, name, parent, table, split):
    if name in CONTROLS:
        return load_control(root, name, parent, table, split)
    if name not in CONDITIONS:
        raise ValueError("Unspecified comparison condition")
    model = name.removeprefix("original_")
    manifest = json.loads((root / "manifests/final_ensemble_manifest.json").read_text())
    members = manifest["models"][model]["members"]
    if [m["seed"] for m in members] != parent["seeds"]:
        raise ValueError("Original seeds differ")
    if model in ("schnet_3d", "painn_3d"):
        arrays = load_run(root, f"{model}_dft_r0", parent, table, split["val"])
    else:
        path = root / f"revision/protocol_original_ensemble_{model}.json"
        record = json.loads(path.read_text())
        body = {k: v for k, v in record.items() if k != "content_sha256"}
        if (record["status"] != "frozen_original_validation_ensemble" or record["model"] != model
                or record["fixed_seeds"] != parent["seeds"] or object_sha256(body) != record["content_sha256"]
                or record["test_data_used"] or record["test_inference_authorized"]
                or record["held_domain_inference_authorized"]
                or record["ids_sha256"] != {k: object_sha256(split[k]) for k in ("train", "val")}):
            raise ValueError("Original ensemble scope/content changed")
        verify_snapshot(root, record["execution"], record["source_manifest_sha256"])
        # Verify that the inputs are the same files used to define this calculation.
        for relative, digest in record["input_sha256"].items():
            if sha256_file(root / relative) != digest:
                raise ValueError("Original ensemble evidence changed")
        rows = []
        if [r["seed"] for r in record["members"]] != parent["seeds"]:
            raise ValueError("Original ensemble member order changed")
        for row in record["members"]:
            seed = row["seed"]
            folder = root / "revision/results/original_anchor_validation" / f"{model}_seed{seed}"
            native_path = folder / "audit.json"
            local_path = root / "revision/results/original_anchor_local_audit" / f"{model}_seed{seed}.json"
            native, local = (json.loads(p.read_text()) for p in (native_path, local_path))
            check_receipts(native, local, model, seed, record["ids_sha256"],
                           sha256_file(native_path), sha256_file(root / row["prediction_path"]), row["checkpoint_sha256"])
            with np.load(root / row["prediction_path"], allow_pickle=False) as saved:
                single = {k: saved[k].copy() for k in saved.files}
            check_arrays(single, table, split["val"])
            rows.append({"seed": seed, "arrays": single})
        arrays = combine_members(rows, parent["seeds"], split["val"])
    histories = []
    for member in members:
        path = root / member["run_dir"] / "report.json"
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(path) != member["report_sha256"]:
            raise ValueError("Original history report changed")
        report = json.loads(path.read_text())
        histories.append({"best_epoch": report["best_epoch"], "epochs_completed": len(report["history"]),
                          "training_epoch_seconds": sum(r["seconds"] for r in report["history"])})
    return arrays, {"architecture": {"original_model": model, "historical_training": True}, "members": histories}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    compare(parser.parse_args(), protocol_path=PROTOCOL, output=OUTPUT,
            conditions=CONDITIONS, contrast_pairs=CONTRASTS, condition_loader=load_condition)
