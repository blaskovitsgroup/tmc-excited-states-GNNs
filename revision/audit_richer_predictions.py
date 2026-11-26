"""Independently check retrieved richer-descriptor predictions and native receipts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revision.audit_descriptor_final import verify_prediction
from revision.descriptor_baselines import GROUND_SCALARS, target_arrays
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development
from revision.richer_descriptors import load_features, load_protocol, subset_scores, task_map
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def check_receipt(task, audit, expected_task, protocol, smoke, protocol_hash, source_hash):
    tier, mode, setting = expected_task
    expected = {"status": "complete_audited", "tier": tier, "solvent_mode": mode, "setting": setting,
                "scope": "training_validation_only", "test_data_used": False, "smoke": smoke,
                "seed": protocol["tuning_seed"], "completed": protocol["families"],
                "protocol_sha256": protocol_hash, "source_manifest_sha256": source_hash}
    if any(task.get(k) != v for k, v in expected.items()):
        raise ValueError("Incomplete or mismatched richer descriptor task")
    expected = {"status": "passed", "smoke": smoke, "scope": "training_validation_only",
                "test_data_used": False, "n_task_families": len(protocol["families"]),
                "protocol_sha256": protocol_hash, "source_manifest_sha256": source_hash,
                "native_validation_replay": "exact_array_equality"}
    if any(audit.get(k) != v for k, v in expected.items()):
        raise ValueError("Invalid native richer descriptor receipt")
    if [r["family"] for r in audit["rows"]] != protocol["families"]:
        raise ValueError("Missing, reordered or duplicate family receipt")
    if any(r["native_replay_max_difference"] != 0 for r in audit["rows"]):
        raise ValueError("Native replay was not exact")


def main(args):
    root = C.REPO_ROOT
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Refusing to overwrite an independent audit")
    protocol = load_protocol(root)
    protocol_hash = sha256_file(root / "revision/protocol_richer_descriptors.json")
    execution = root / "revision/executions/richer_descriptors_20261014"
    source_hash = sha256_file(execution / "source_manifest.json")
    verify_snapshot(root, execution.name, source_hash)
    data, splits = load_development(root)
    parent = pd.read_csv(args.parent, usecols=["id", "metal_center", *GROUND_SCALARS]).set_index("id", verify_integrity=True).loc[data.index]
    rows, receipts = [], {}
    smoke = args.stage == "smoke"
    tier_cache = {}
    for tier, mode, setting_name in task_map(protocol, smoke):
        folder = root / f"revision/results/richer_descriptor_{args.stage}" / f"{tier}_{mode}_{setting_name}"
        task = json.loads((folder / "task.json").read_text())
        audit_path = folder / "audit.json"
        audit = json.loads(audit_path.read_text())
        check_receipt(task, audit, (tier, mode, setting_name), protocol, smoke, protocol_hash, source_hash)
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if task["audit_sha256"] != sha256_file(audit_path):
            raise ValueError("Native audit receipt changed")
        receipts[str(audit_path.relative_to(root))] = sha256_file(audit_path)
        if tier not in tier_cache:
            features, provenance, groups = load_features(root, args.parent, parent, data.index, tier, protocol)
            feature_hash = object_sha256({"ids": list(features.index), "values_hash": hashlib.sha256(features.to_numpy().tobytes()).hexdigest()})
            tier_cache[tier] = (features.columns.tolist(), provenance, groups, feature_hash)
        columns, provenance, groups, feature_hash = tier_cache[tier]
        setting = {k: v for k, v in next(s for s in protocol["settings"] if s["name"] == setting_name).items() if k != "name"}
        if smoke:
            setting.update(n_estimators=3, early_stopping_rounds=None)
        names = columns + (["solvent_flag"] if mode == "shared_flag" else [])
        for row in audit["rows"]:
            family = row["family"]
            path = folder / family
            if str(path.relative_to(root)) != row["folder"]:
                raise ValueError("Native receipt points to another task")
            report_path, prediction_path = path / "report.json", path / "validation_predictions.npz"
            if sha256_file(report_path) != row["report_sha256"] or sha256_file(prediction_path) != row["prediction_sha256"]:
                raise ValueError("Retrieved report/predictions differ from native receipt")
            report = json.loads(report_path.read_text())
            expected = {"status": "complete", "scope": "development_only", "test_data_used": False,
                        "smoke": smoke, "tier": tier, "solvent_mode": mode, "family": family,
                        "seed": protocol["tuning_seed"], "setting": setting_name, "parameters": setting,
                        "source_parent_sha256": sha256_file(args.parent), "protocol_sha256": protocol_hash,
                        "train_ids_sha256": object_sha256(splits["train"]), "validation_ids_sha256": object_sha256(splits["val"]),
                        "feature_array_sha256": feature_hash, "feature_names": names, "n_features": len(names),
                        "feature_provenance": provenance, "prediction_sha256": row["prediction_sha256"],
                        "script_sha256": sha256_file(execution / "revision/descriptor_baselines.py"),
                        "development_fingerprint_sha256": sha256_file(root / "outputs/phase1/data_fingerprint.json")}
            if any(report.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Invalid retrieved fit report: {path}")
            if {f"{f['output']}.ubj": f["model_sha256"] for f in report["fits"]} != row["model_sha256"]:
                raise ValueError("Native model hash map differs from fit report")
            y, mask = target_arrays(data.loc[splits["val"]], family)
            with np.load(prediction_path, allow_pickle=False) as saved:
                score = verify_prediction(saved, splits["val"], y, mask, family)
                # Compare the recomputed numbers with their reference values, allowing the stated
                # numerical tolerance.
                np.testing.assert_allclose(score, row["score"], atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(score, report["selection_score"], atol=1e-12, rtol=1e-12)
                if row["valid_labels_by_solvent_output"] != mask.sum(0).tolist():
                    raise ValueError("Valid label counts differ")
                coverage = subset_scores(y, mask, saved["prediction"], family, groups.loc[splits["val"]])
                for group, expected_coverage in coverage.items():
                    native = row["feature_coverage_subsets"][group]
                    if {k: v for k, v in native.items() if k != "score"} != {k: v for k, v in expected_coverage.items() if k != "score"}:
                        raise ValueError("Feature-availability evaluation cohorts differ")
                    if expected_coverage["score"] is None:
                        if native["score"] is not None:
                            raise ValueError("Empty cohort has a score")
                    else:
                        np.testing.assert_allclose(native["score"], expected_coverage["score"], rtol=1e-12, atol=1e-12)
                rows.append({"tier": tier, "mode": mode, "setting": setting_name, "family": family,
                             "score": score, "validation_molecules": len(y), "valid_labels": mask.sum(0).tolist(),
                             "report_sha256": row["report_sha256"], "prediction_sha256": row["prediction_sha256"]})
        print(f"Independently checked {tier}/{mode}/{setting_name}: all eight families", flush=True)
    result = {"status": "passed", "stage": args.stage, "scope": "training_validation_only",
              "test_data_used": False, "test_inference_authorized": False, "n_task_families": len(rows),
              "protocol_sha256": protocol_hash, "source_manifest_sha256": source_hash,
              "native_receipts_sha256": receipts, "rows": rows,
              "verification_scope": "All retrieved arrays, target masks, IDs, feature reconstruction/hashes, scores and source-availability subsets checked locally; model-file hashes and exact native Booster replay verified through immutable native receipts. Large model files remain on Vulcan.",
              "script_sha256": sha256_file(Path(__file__))}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--stage", choices=["smoke", "search"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
