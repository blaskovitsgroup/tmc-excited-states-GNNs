"""Frozen SchNet/PaiNN predictions on the prospectively selected CIF subset."""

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
        raise RuntimeError("Refusing to overwrite a CSD prediction run")
    protocol_path = root / "revision/protocol_csd.json"
    protocol = json.loads(protocol_path.read_text())
    uff_path = getattr(args, "uff_eligibility", None)
    condition = "uff_from_csd" if uff_path else "csd_unrelaxed"
    extraction_path = (root / "revision/data/csd_geometries" if uff_path else args.geometry_root) / "extraction.csv"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(extraction_path) != protocol["extraction_sha256"]:
        raise ValueError("CSD extraction manifest differs from protocol")
    extraction = pd.read_csv(extraction_path).set_index("id", verify_integrity=True)
    eligible = extraction.loc[extraction.status == "extracted"]
    table, splits = load_development(root)
    ids = [m for m in splits["val"] if m in eligible.index]
    uff = None
    if uff_path:
        uff = json.loads(uff_path.read_text())
        if uff["status"] != "frozen_validation_geometry_eligibility" or uff["test_inference_authorized"] or uff["prediction_errors_used_for_selection"]:
            raise ValueError("Invalid UFF validation eligibility")
        if args.geometry_root.resolve() != (root / "revision/data/uff_optimized_validation").resolve():
            raise ValueError("UFF coordinates must come from the audited optimization folder")
        for relative, digest in uff["evidence_sha256"].items():
            if sha256_file(root / relative) != digest:
                raise ValueError("UFF eligibility evidence changed")
        selected = uff["eligible_validation_ids"]
        # Check the requested molecule IDs against the recorded IDs before using positions to match
        # the rows.
        if selected != [m for m in ids if m in set(selected)] or object_sha256(selected) != uff["ids_sha256"] or len(selected) != uff["n_eligible"]:
            raise ValueError("UFF subset is not the frozen ordered validation subset")
        ids = selected
        eligible = eligible.copy()
        eligible.loc[ids, "xyz_sha256"] = [uff["geometry_sha256"][m] for m in ids]
    if args.limit:
        ids = ids[:args.limit]
    if not ids:
        raise ValueError("No CSD validation inputs")
    for mol in ids:
        row = eligible.loc[mol]
        if int(row.charge) != int(table.loc[mol, "charge"]):
            raise ValueError(f"Charge mismatch: {mol}")
        if sha256_file(args.geometry_root / "xyz" / f"{mol}.xyz") != row.xyz_sha256:
            raise ValueError(f"CSD coordinate hash mismatch: {mol}")
        if sha256_file(args.dft_dir / f"{mol}.xyz") != row.dft_sha256:
            raise ValueError(f"DFT coordinate hash mismatch: {mol}")
    ensemble_path = root / "manifests/final_ensemble_manifest.json"
    entry = json.loads(ensemble_path.read_text())["models"][args.model]
    if sorted(m["seed"] for m in entry["members"]) != sorted(protocol["seeds"]):
        raise ValueError("Unexpected ensemble membership")
    device = torch.device(args.device)
    torch.set_num_threads(max(1, min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))))
    models = []
    for member in entry["members"]:
        path = root / member["artifact"]
        if member["status"] != "valid" or sha256_file(path) != member["artifact_sha256"]:
            raise ValueError("Original checkpoint failed provenance check")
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
    # 'xtb' is the shared geometry-loader branch for substituting a supplied XYZ.
    # Its source here is the verified CSD folder, never the xTB folder.
    data, geometry_sha = condition_data(table, ids, args.dft_dir, args.geometry_root / "xyz", "xtb", 0)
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
    record = {"status": "complete", "scope": "validation_only", "test_information_used": False,
              "model": args.model, "condition": condition, "smoke_limit": args.limit,
              "n": len(ids), "n_available_validation": uff["n_eligible"] if uff else len(set(splits["val"]) & set(eligible.index)),
              "uff_eligibility_sha256": sha256_file(uff_path) if uff_path else None,
              "uff_attempts": uff["n_attempted"] if uff else None,
              "uff_excluded_clash_ids": uff["excluded_clash_ids"] if uff else [],
              "exclusion_counts_validation": extraction.loc[splits["val"]].loc[lambda f: f.status != "extracted", "reason"].value_counts().to_dict(),
              "geometry_sha256": geometry_sha, "extraction_sha256": sha256_file(extraction_path),
              "protocol_sha256": sha256_file(protocol_path), "ensemble_sha256": sha256_file(ensemble_path),
              "predictions_sha256": sha256_file(out / "predictions.npz"), "validation_ids_sha256": object_sha256(ids),
              "preprocessing_seconds": preparation, "ensemble_inference_seconds": elapsed,
              "timing_scope": "Excludes structure determination, checkpoint loading, and geometry optimization",
              "torch": torch.__version__, "cuda": torch.version.cuda, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "code_hashes": {str(p.relative_to(root)): sha256_file(p) for folder in ("revision", "tmqmg_es") for p in (root / folder).rglob("*.py") if "baseline" not in p.parts}}
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"model": args.model, "n": len(ids), "condition": condition, "seconds": elapsed}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--geometry-root", type=Path, required=True)
    parser.add_argument("--uff-eligibility", type=Path)
    parser.add_argument("--dft-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["schnet_3d", "painn_3d"], required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
