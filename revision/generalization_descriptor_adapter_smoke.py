"""Native smoke of the new adapter on the first32 inner-validation IDs only."""

import argparse
import hashlib
import json
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from revision.descriptor_baselines import GROUND_SCALARS, target_arrays
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_descriptor_predict import predict_member
from revision.generalization_inputs import load_inner
from revision.generalization_prediction_arrays import bundle, support_from_counts
from revision.predict_geometry import load_development
from revision.richer_descriptors import load_features
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file

PLAN = "revision/protocol_generalization_evaluation.json"
PLAN_SHA = "dedf2afdcaf38b76444fb0ae970de2740cd20e4329118682513c1c32e1795193"
OUTPUT = "revision/results/generalization_descriptor_adapter_smoke"


def write(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


def inputs(root, task):
    tier = task["condition"].removeprefix("descriptor_")
    if task["study"] != "learning_1.0":
        table, split, _, preparation = load_inner(root, task["study"])
        relative = f"revision/data/generalization/{task['study']}/{tier}.parquet"
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(root / relative) != preparation["files_sha256"][relative]:
            raise ValueError("Inner descriptor feature hash changed")
        features = pd.read_parquet(root / relative)
        if features.index.tolist() != split["train"] + split["val"]:
            raise ValueError("Inner features contain other/reordered IDs")
    else:
        table, split = load_development(root)
        protocol = json.loads((root / "revision/protocol_richer_descriptors.json").read_text())
        parent_path = root / "revision/data/tmQMg_properties_and_targets.csv"
        parent = pd.read_csv(parent_path, usecols=["id", "metal_center", *GROUND_SCALARS]).set_index("id", verify_integrity=True).loc[table.index]
        features, _, _ = load_features(root, parent_path, parent, table.index, tier, protocol)
    if {k: object_sha256(split[k]) for k in ("train", "val")} != task["inner_ids_sha256"]:
        raise ValueError("Smoke inner partition roles changed")
    return table, split, features


def smoke(root, plan, task, output):
    table, split, features = inputs(root, task)
    ids = split["val"][:32]
    if len(ids) != 32:
        raise ValueError("Smoke requires the fixed32 inner-validation prefix")
    features = features.loc[ids]
    counts, target, masks = {}, {}, {}
    for family in plan["families"]:
        _, mask = target_arrays(table.loc[split["train"]], family)
        counts[family] = mask.sum(0)
        target[family], masks[family] = target_arrays(table.loc[ids], family)
    support = support_from_counts(counts, shared_solvents=True)
    families, file_hashes, saved_arrays = {}, {}, {"molecule_ids": np.asarray(ids)}
    for family in plan["families"]:
        predictions = []
        for i, member in enumerate(task["selection"]["family_members"][family]):
            if member["seed"] != plan["seeds"][i]:
                raise ValueError("Ordered seed selection changed")
            path = root / member["folder"] / "validation_predictions.npz"
            if sha256_file(path) != member["prediction_sha256"]:
                raise ValueError("Audited saved validation prediction changed")
            value, available = predict_member(root, task, family, i, features, ids)
            np.testing.assert_array_equal(available, support[family])
            with np.load(path, allow_pickle=False) as saved:
                if saved["molecule_ids"].tolist() != split["val"]:
                    raise ValueError("Native smoke reference is not the audited inner validation")
                np.testing.assert_array_equal(value, saved["prediction"][:32])
            predictions.append(value)
            file_hashes[str(path.relative_to(root))] = member["prediction_sha256"]
            file_hashes[f"{member['folder']}/report.json"] = member["report_sha256"]
            file_hashes.update({f"{member['folder']}/{name}": digest for name, digest in member["model_sha256"].items()})
        values = np.stack(predictions)
        families[family] = {"ids": ids, "seeds": plan["seeds"], "prediction": values}
        saved_arrays.update({family + "_prediction": values, family + "_target": target[family],
                             family + "_mask": masks[family], family + "_support": support[family]})
    bundle(families, ids, plan["seeds"], support, "descriptor")
    np.savez_compressed(output / "predictions.npz", **saved_arrays)
    return {"status": "passed_native_adapter_smoke", "task_id": task["task_id"],
            "study": task["study"], "condition": task["condition"], "scope": "fixed_inner_validation_prefix32",
            "ids_sha256": object_sha256(ids), "inner_ids_sha256": task["inner_ids_sha256"],
            "protocol_sha256": PLAN_SHA, "families": plan["families"], "seeds": plan["seeds"],
            "exact_saved_prediction_replay": True, "training_support_checked": True,
            "outer_targets_read": False, "test_or_held_domain_inference_performed": False,
            "new_fitting": False, "n_molecules": 32,
            "feature_names": features.columns.tolist(),
            "selected_feature_bytes_sha256": hashlib.sha256(features.to_numpy().tobytes()).hexdigest(),
            "artifact_sha256": file_hashes, "predictions_sha256": sha256_file(output / "predictions.npz"),
            "source_manifest_sha256": sha256_file(C.REPO_ROOT / "source_manifest.json"),
            "script_sha256": sha256_file(Path(__file__)), "runtime": runtime_manifest(C.REPO_ROOT)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True, help="Index within the24 descriptor tasks")
    args = parser.parse_args()
    root = args.project_root.resolve()
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or sha256_file(root / PLAN) != PLAN_SHA or sha256_file(C.REPO_ROOT / PLAN) != PLAN_SHA:
        raise ValueError("Changed project or frozen plan")
    source = C.REPO_ROOT / "source_manifest.json"
    if not source.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("Native smoke requires a clean frozen execution")
    verify_snapshot(root, C.REPO_ROOT.name, sha256_file(source))
    plan = json.loads((root / PLAN).read_text())
    # Verify that the inputs are the same files used to define this calculation.
    for path, digest in plan["input_sha256"].items():
        if sha256_file(root / path) != digest:
            raise ValueError("Changed plan metadata: " + path)
    tasks = [task for task in plan["tasks"] if task["kind"] == "descriptor"]
    if len(tasks) != 24 or not 0 <= args.task < len(tasks):
        raise ValueError("Unknown descriptor smoke task")
    task = tasks[args.task]
    output = root / OUTPUT / f"task_{task['task_id']:03d}"
    output.mkdir(parents=True, exist_ok=False)
    write(output / "started.json", {"array_task": args.task, "task_id": task["task_id"],
                                    "protocol_sha256": PLAN_SHA, "runtime": runtime_manifest(C.REPO_ROOT)})
    try:
        result = smoke(root, plan, task, output)
        write(output / "native_audit.json", result)
        print(json.dumps({"status": result["status"], "task_id": task["task_id"]}), flush=True)
    except Exception:
        write(output / "failure.json", {"traceback": traceback.format_exc(), "task_id": task["task_id"],
                                         "protocol_sha256": PLAN_SHA, "runtime": runtime_manifest(C.REPO_ROOT)})
        raise


if __name__ == "__main__":
    main()
