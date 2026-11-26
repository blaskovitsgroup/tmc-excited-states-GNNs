"""Frozen SchNet/PaiNN validation inference on MLIP-relaxed coordinates.

Runs in the unchanged frozen study environment with the original five
fixed-seed checkpoints. The MLIP relaxation itself runs elsewhere; this script
only consumes its audited, frozen coordinates.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from revision.evaluation import evaluate_arrays
from revision.geometry_inputs import revision_output
from revision.predict_geometry import PREDICTION_HEADS, condition_data, load_development, predict
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.locked_eval import _validate_prediction_arrays
from tmqmg_es.train.trainer import TrainConfig, build_model


def main(args):
    root = C.REPO_ROOT
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Refusing to overwrite an MLIP prediction run")
    protocol_path = root / args.protocol
    protocol = json.loads(protocol_path.read_text())
    eligibility_path = root / args.eligibility
    eligibility = json.loads(eligibility_path.read_text())
    if eligibility["status"] != "frozen_validation_geometry_eligibility":
        raise ValueError("MLIP eligibility is not frozen")
    if eligibility["test_inference_authorized"] or eligibility["prediction_errors_used_for_selection"]:
        raise ValueError("Invalid MLIP eligibility scope")
    for relative, digest in eligibility["evidence_sha256"].items():
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(root / relative) != digest:
            raise ValueError(f"MLIP eligibility evidence changed: {relative}")

    table, splits = load_development(root)
    key = "paired_uff_cohort_ids" if args.cohort == "paired_856" else "eligible_validation_ids"
    ids = eligibility[key]
    digest_key = "paired_uff_cohort_sha256" if args.cohort == "paired_856" else "ids_sha256"
    if object_sha256(ids) != eligibility[digest_key]:
        raise ValueError("MLIP cohort hash mismatch")
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if ids != [m for m in splits["val"] if m in set(ids)]:
        raise ValueError("MLIP cohort is not the ordered validation subset")
    if args.limit:
        ids = ids[: args.limit]
    if not ids:
        raise ValueError("No MLIP validation inputs")

    geometry_root = root / eligibility["relaxation_directory"]
    for molecule_id in ids:
        path = geometry_root / "xyz" / f"{molecule_id}.xyz"
        if sha256_file(path) != eligibility["geometry_sha256"][molecule_id]:
            raise ValueError(f"MLIP coordinate hash mismatch: {molecule_id}")

    ensemble_path = root / "manifests/final_ensemble_manifest.json"
    entry = json.loads(ensemble_path.read_text())["models"][args.model]
    members = entry["members"]
    if len(members) != 5 or any(m["status"] != "valid" for m in members):
        raise ValueError("Expected all five original fixed-seed members")
    device = torch.device(args.device)
    torch.set_num_threads(max(1, min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))))
    models = []
    for member in members:
        path = root / member["artifact"]
        if sha256_file(path) != member["artifact_sha256"]:
            raise ValueError(f"Original checkpoint changed: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if object_sha256(checkpoint["cfg"]) != member["config_sha256"]:
            raise ValueError("Original model configuration changed")
        cfg = TrainConfig(**checkpoint["cfg"])
        if cfg.regime != "A" or cfg.cutoff != 5.0:
            raise ValueError("Expected the coordinate-only 5-Angstrom model")
        model = build_model(cfg)
        model.load_state_dict(checkpoint["model"], strict=True)
        models.append(model.to(device).eval())

    out.mkdir(parents=True)
    started = time.monotonic()
    # The 'xtb' branch is the shared loader for a supplied XYZ directory; the
    # source here is the audited MLIP folder, never the xTB folder.
    data, geometry_sha = condition_data(table, ids, args.dft_dir, geometry_root / "xyz", "xtb", 0)
    preparation = time.monotonic() - started
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.monotonic()
    arrays = predict(models, data, protocol["batch_size"], device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    _validate_prediction_arrays(arrays, args.model, 5, len(ids))
    if arrays["molecule_ids"].tolist() != ids or not all(np.isfinite(arrays[k]).all() for k in PREDICTION_HEADS):
        raise ValueError("Prediction identities/numerics failed")
    if not np.allclose(arrays["ct_probability"].sum(-1), 1, atol=1e-6):
        raise ValueError("Invalid CT probabilities")
    np.savez_compressed(out / "predictions.npz", **arrays)
    metrics = evaluate_arrays(arrays, entry["validation_calibration"]["epistemic_variance_scale"])
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    record = {
        "status": "complete", "scope": "validation_only", "test_information_used": False,
        "model": args.model, "condition": protocol.get("condition_name", "mlip_from_csd"), "cohort": args.cohort,
        "smoke_limit": args.limit, "n": len(ids),
        "mlip_model_sha256": protocol["model_selection"]["selected_asset_sha256"],
        "mlip_eligibility_sha256": sha256_file(eligibility_path),
        "n_eligible": eligibility["n_eligible"], "n_attempted": eligibility["n_attempted"],
        "not_accepted_ids": eligibility["not_accepted_ids"],
        "geometry_sha256": geometry_sha, "protocol_sha256": sha256_file(protocol_path),
        "ensemble_sha256": sha256_file(ensemble_path),
        "predictions_sha256": sha256_file(out / "predictions.npz"),
        "validation_ids_sha256": object_sha256(ids),
        "preprocessing_seconds": preparation, "ensemble_inference_seconds": elapsed,
        "timing_scope": "Excludes CSD extraction, MLIP relaxation, checkpoint loading and geometry optimisation",
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "code_hashes": {str(p.relative_to(root)): sha256_file(p)
                        for folder in ("revision", "tmqmg_es") for p in (root / folder).rglob("*.py")
                        if "baseline" not in p.parts},
    }
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"model": args.model, "n": len(ids), "cohort": args.cohort, "seconds": elapsed}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eligibility", default="revision/protocol_mlip_eligibility.json")
    parser.add_argument("--protocol", default="revision/protocol_mlip.json")
    parser.add_argument("--cohort", choices=["paired_856", "extended_csd_eligible"], required=True)
    parser.add_argument("--dft-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["schnet_3d", "painn_3d"], required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
