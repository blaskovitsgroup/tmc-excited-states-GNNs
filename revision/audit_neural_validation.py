"""Independent, all-family target/mask checks for xTB-trained validation exports."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision.audit_descriptors import independent_score
from revision.audit_xtb_training import audit_run
from revision.descriptor_baselines import target_arrays
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file
from tmqmg_es.train.locked_eval import _validate_prediction_arrays

FAMILIES = ("energy", "logf", "band", "peak_energy", "peak_logf", "peak_logwidth", "ct", "nto")


def check_arrays(arrays, table, ids):
    _validate_prediction_arrays(arrays, "painn_3d", 1, len(ids))
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if arrays["molecule_ids"].tolist() != ids:
        raise ValueError("Validation IDs/order differ")
    rows = {}
    for family in FAMILIES:
        y, mask = target_arrays(table.loc[ids], family)
        observed = arrays[f"{family}_target"]
        if family == "ct":
            observed = observed[..., None]
            expected = np.nan_to_num(y, nan=-1).astype(int)
        else:
            expected = y.astype(np.float32)
        if family == "peak_logwidth":
            # Cache stores float32 widths, then native Torch applies log1p.
            tolerance = 8 * np.finfo(np.float32).eps
            # Compare the recomputed numbers with their reference values, allowing the stated
            # numerical tolerance.
            np.testing.assert_allclose(observed, expected, rtol=tolerance, atol=tolerance, equal_nan=True)
        else:
            np.testing.assert_equal(observed, expected)
        if family.startswith("peak_"):
            observed_mask = arrays["peak_mask"].astype(bool) & np.isfinite(observed)
        elif family == "ct":
            observed_mask = arrays["ct_mask"][..., None].astype(bool)
        elif family == "nto":
            # Reuse the same values across the requested dimensions so they line up with the entries
            # being compared.
            observed_mask = np.broadcast_to(arrays["nto_mask"][..., None], y.shape).astype(bool) & np.isfinite(observed)
        elif family == "band":
            observed_mask = np.ones_like(mask)
        else:
            observed_mask = np.isfinite(observed)
        np.testing.assert_equal(observed_mask, mask)
        key = f"{family}_probability" if family in ("ct", "band") else f"{family}_prediction"
        p = arrays[key][0]
        if not np.isfinite(p).all():
            raise ValueError(f"Nonfinite {family} output")
        if family in ("ct", "band", "nto") and np.any((p < 0) | (p > 1)):
            raise ValueError(f"Invalid probability/fraction: {family}")
        if family == "ct":
            np.testing.assert_allclose(p.sum(-1), 1., atol=1e-6, rtol=1e-6)
            p = p[..., None, :]
        elif family == "band":
            p = np.stack([1-p, p], axis=-1)
        elif family in ("logf", "peak_logf", "peak_logwidth") and np.any(p < 0):
            raise ValueError(f"Negative {family} prediction")
        if family == "energy" and np.any((p <= 0) | (p > 15)):
            raise ValueError("Energy range validity failure")
        rows[family] = {"valid_labels_by_solvent_output": mask.sum(0).tolist(),
                        "score_against_unrounded_master_targets": independent_score(y, mask, p, family),
                        "score_by_solvent": {s: independent_score(y[:, i:i+1], mask[:, i:i+1], p[:, i:i+1], family)
                                             for i, s in enumerate(C.SOLVENTS)},
                        "max_valid_target_roundoff": float(np.max(np.abs(observed[mask] - y[mask])))}
    return rows


def main(args):
    root = C.REPO_ROOT
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Refusing to replace an independent neural audit")
    local, _, _, table, split, _, _ = audit_run(root, args.condition, args.seed)
    folder = root / "revision/results/xtb_training_validation" / f"{args.condition}_seed{args.seed}"
    receipt_path = folder / "audit.json"
    receipt = json.loads(receipt_path.read_text())
    expected = {"status": "passed_native_all_head_export", "all_head_inference_complete": True,
                "validation_cache_rebuilt_and_verified": True, "condition": args.condition, "seed": args.seed,
                "test_data_used": False, "test_inference_authorized": False, "scope": "validation_only"}
    if any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("Invalid native validation receipt")
    if receipt["artifact_sha256"] != local["artifact_sha256"] or receipt["protocol_sha256"] != local["protocol_sha256"]:
        raise ValueError("Native receipt uses another trained checkpoint/protocol")
    verify_snapshot(root, "xtb_validation_20261014", receipt["audit_execution_sha256"])
    prediction_path = folder / "predictions.npz"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(prediction_path) != receipt["prediction_sha256"]:
        raise ValueError("Retrieved neural predictions changed")
    with np.load(prediction_path, allow_pickle=False) as saved:
        rows = check_arrays(saved, table, split["val"])
    result = {"status": "passed", "scope": "selected_checkpoint_validation_all_families",
              "condition": args.condition, "seed": args.seed, "validation_molecules": len(split["val"]),
              "test_data_used": False, "test_inference_authorized": False, "ensemble_membership_frozen": False,
              "native_receipt_sha256": sha256_file(receipt_path), "prediction_sha256": receipt["prediction_sha256"],
              "native_replay_max_difference": receipt["energy_logf_native_replay_max_difference"],
              "families": rows, "state_count": 30,
              "label_scope": "All 30 state energies and f in both solvents; CT/NTO labels only for the qualifying most intense visible transition. Missing regional/CT/NTO labels remain masked.",
              "precision_note": "Targets are checked against float32 master-table values; width log1p permits 8 float32 eps absolute/relative rounding only. Scores here use original float64 master targets and can differ minutely from trainer scores on float32 targets.",
              "script_sha256": sha256_file(Path(__file__))}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "passed", "seed": args.seed, "families": list(rows)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=["scratch", "fine_tune"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
