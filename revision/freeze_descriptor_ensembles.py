"""Independently verify native receipts and freeze scalar descriptor ensembles."""

import argparse
import json
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import numpy as np

from revision.audit_descriptor_final import verify_prediction
from revision.audit_descriptors import independent_score
from revision.descriptor_baselines import target_arrays
from revision.evaluation import finite_json, state_metrics
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def energy_calibration(predictions, target, mask):
    predictions = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if predictions.shape != (5, *target.shape) or target.shape[1:] != (2, 30):
        raise ValueError("Expected five aligned members, two environments and thirty states")
    if not np.isfinite(predictions).all() or not np.isfinite(target[mask]).all() or not mask.any():
        raise ValueError("Calibration requires finite valid energies")
    mean, variance = predictions.mean(0), predictions.var(0, ddof=0)
    scale = float(np.mean((mean[mask] - target[mask])**2 / np.maximum(variance[mask], 1e-8)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid energy uncertainty scale")
    return {"epistemic_variance_scale": scale, "member_variance_ddof": 0,
            "variance_denominator_floor_eV2": 1e-8, "labels": int(mask.sum()),
            "n_validation_molecules": len(target), "variance_below_floor_count": int((variance[mask] < 1e-8).sum()),
            "definition": "mean over valid validation labels of squared ensemble-mean residual divided by max(member population variance, 1e-8)",
            "application": "Multiply ensemble energy variance by this single factor; leave mean predictions and all nonenergy outputs unchanged.",
            "coverage_limit": "A fitted variance scale does not guarantee nominal coverage, useful error ranking, or transfer to shifted geometries/OOD data."}


def check_receipt(audit, tier, mode, protocol, protocol_hash, selection_hash):
    expected = {"status": "passed", "scope": "training_validation_only", "test_data_used": False,
                "tier": tier, "solvent_mode": mode, "seeds": protocol["final_seeds"],
                "model_hashes_verified": True, "native_validation_replay": "exact_array_equality",
                "n_task_families": 40, "protocol_sha256": protocol_hash, "selection_sha256": selection_hash}
    if any(audit.get(k) != v for k, v in expected.items()):
        raise ValueError("Invalid or incomplete native descriptor receipt")
    keys = [(r["seed"], r["family"]) for r in audit["rows"]]
    if len(keys) != 40 or set(keys) != set(product(protocol["final_seeds"], protocol["families"])):
        raise ValueError("Duplicate or missing fixed-seed/family receipt")


def verify_snapshot(root, name, expected_manifest_hash):
    execution = root / "revision/executions" / name
    manifest = execution / "source_manifest.json"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(manifest) != expected_manifest_hash:
        raise ValueError("Unexpected execution source manifest")
    for item in json.loads(manifest.read_text())["files"]:
        if sha256_file(execution / item["path"]) != item["sha256"]:
            raise ValueError("Archived execution source was modified")


def main(args):
    root = C.REPO_ROOT
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Refusing to overwrite frozen descriptor ensembles")
    protocol_path = root / "revision/protocol_descriptors.json"
    selection_path = root / "revision/protocol_descriptor_selection.json"
    protocol, selection = (json.loads(p.read_text()) for p in (protocol_path, selection_path))
    if (selection["test_data_used"] or selection["test_inference_authorized"]
            or selection["status"] != "frozen_validation_selection"
            or selection["protocol_sha256"] != sha256_file(protocol_path)
            or selection["final_seeds"] != protocol["final_seeds"]):
        raise ValueError("Invalid descriptor selection")
    data, split = load_development(root)
    if (object_sha256(split["train"]) != selection["train_ids_sha256"]
            or object_sha256(split["val"]) != selection["validation_ids_sha256"]):
        raise ValueError("Development split changed after selection")
    models, receipts = {}, {}
    for tier, mode in product(protocol["initial_tiers"], protocol["solvent_modes"]):
        receipt_path = root / "revision/results/descriptor_final_audit" / f"{tier}_{mode}.json"
        audit = json.loads(receipt_path.read_text())
        check_receipt(audit, tier, mode, protocol, sha256_file(protocol_path), sha256_file(selection_path))
        verify_snapshot(root, "descriptor_final_20261014", audit["execution_source_manifest_sha256"])
        verify_snapshot(root, "descriptor_audit_20261014", audit["audit_source_manifest_sha256"])
        receipts[str(receipt_path.relative_to(root))] = sha256_file(receipt_path)
        for relative, expected_hash in audit["task_sha256"].items():
            if sha256_file(revision_output(root / relative)) != expected_hash:
                raise ValueError("Retrieved final task record changed after native audit")
        families = {}
        calibration = None
        for family in protocol["families"]:
            y, mask = target_arrays(data.loc[split["val"]], family)
            choices = [r for r in selection["selected"] if (r["tier"], r["solvent_mode"], r["family"]) == (tier, mode, family)]
            if len(choices) != 1:
                raise ValueError("Ambiguous frozen family setting")
            choice = choices[0]
            predictions, members = [], []
            for seed in protocol["final_seeds"]:
                row = next(r for r in audit["rows"] if r["seed"] == seed and r["family"] == family)
                folder = revision_output(root / row["folder"])
                report_path, prediction_path = folder / "report.json", folder / "validation_predictions.npz"
                if sha256_file(report_path) != row["report_sha256"] or sha256_file(prediction_path) != row["prediction_sha256"]:
                    raise ValueError("Retrieved predictions/report changed after native audit")
                report = json.loads(report_path.read_text())
                expected = {"status": "complete", "scope": "development_only", "test_data_used": False, "smoke": False,
                            "tier": tier, "solvent_mode": mode, "family": family, "seed": seed,
                            "setting": choice["setting"], "parameters": choice["parameters"],
                            "protocol_sha256": sha256_file(protocol_path), "source_parent_sha256": selection["source_parent_sha256"],
                            "train_ids_sha256": selection["train_ids_sha256"], "validation_ids_sha256": selection["validation_ids_sha256"],
                            "development_fingerprint_sha256": sha256_file(root / "outputs/phase1/data_fingerprint.json")}
                if any(report.get(k) != v for k, v in expected.items()) or row["setting"] != choice["setting"]:
                    raise ValueError("Final member differs from selected protocol")
                if {f"{f['output']}.ubj": f["model_sha256"] for f in report["fits"]} != row["model_sha256"]:
                    raise ValueError("Fitted model hash map differs from native receipt")
                if seed == protocol["tuning_seed"]:
                    for key in ("folder", "report_sha256", "prediction_sha256", "model_sha256"):
                        if row[key] != choice[key]:
                            raise ValueError("Tuning-seed artifact changed after setting selection")
                with np.load(prediction_path, allow_pickle=False) as saved:
                    score = verify_prediction(saved, split["val"], y, mask, family)
                    # Compare the recomputed numbers with their reference values, allowing the stated
                    # numerical tolerance.
                    np.testing.assert_allclose(score, row["score"], atol=1e-12, rtol=1e-12)
                    np.testing.assert_allclose(score, report["selection_score"], atol=1e-12, rtol=1e-12)
                    predictions.append(saved["prediction"].astype(np.float64))
                members.append({k: row[k] for k in ("seed", "folder", "report_sha256", "prediction_sha256", "model_sha256")})
            stack = np.stack(predictions)
            mean = stack.mean(0)
            entry = {"setting": choice["setting"], "parameters": choice["parameters"], "members": members,
                     "ensemble_validation_selection_score": independent_score(y, mask, mean, family),
                     "selection_metric": choice["metric"], "valid_labels_by_solvent_output": mask.sum(0).tolist(),
                     "score_by_solvent": {s: independent_score(y[:, i:i+1], mask[:, i:i+1], mean[:, i:i+1], family) for i, s in enumerate(C.SOLVENTS)}}
            if family == "energy":
                calibration = energy_calibration(stack, y, mask)
                entry["state_metrics_by_solvent"] = {s: state_metrics(y[:, i], mean[:, i]) for i, s in enumerate(C.SOLVENTS)}
                entry["outside_0_to_15_count"] = {str(seed): int(np.sum((p <= 0) | (p > 15))) for seed, p in zip(protocol["final_seeds"], stack)}
            families[family] = entry
        models[f"{tier}_{mode}"] = {"tier": tier, "solvent_mode": mode, "families": families,
                                      "energy_uncertainty_calibration": calibration}
        print(f"Independently audited and frozen {tier}/{mode}, all five seeds/eight families", flush=True)
    result = {"status": "frozen_validation_ensembles", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "six_initial_scalar_tier_and_solvent_configurations", "test_data_used": False,
              "test_inference_authorized": False, "historical_test_exposure": True,
              "aggregation": "Arithmetic mean of all five fixed-seed regression predictions or class probabilities; CT argmax and band threshold 0.5 after probability averaging. logf means are transformed with expm1 only for raw-f analyses.",
              "exclusions": "None; retain every audited fixed seed. Energy-range counts are disclosed, not a favorable-seed selection criterion for these descriptor controls.",
              "validation_bias_note": "Validation selected settings and early stopping; resulting validation scores/calibration are not unbiased held-out performance or a fresh confirmatory result.",
              "verification_scope": "All retrieved member predictions, labels, masks, IDs and scores independently verified locally. Model-file hashes and exact Booster replay verified by native-runtime receipts; large booster files need not be duplicated locally for this check.",
              "protocol_sha256": sha256_file(protocol_path), "selection_sha256": sha256_file(selection_path),
              "train_ids_sha256": selection["train_ids_sha256"], "validation_ids_sha256": selection["validation_ids_sha256"],
              "fixed_seeds": protocol["final_seeds"], "native_receipts_sha256": receipts,
              "models": models, "script_sha256": sha256_file(Path(__file__))}
    result = finite_json(result)
    result["content_sha256"] = object_sha256(result)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
