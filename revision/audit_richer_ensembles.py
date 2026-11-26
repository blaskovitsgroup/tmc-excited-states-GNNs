"""Independent saved-array aggregation and score audit for richer ensembles."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, mean_absolute_error

from revision.audit_descriptor_final import verify_prediction
from revision.audit_xtb_ensemble import close
from revision.descriptor_baselines import target_arrays
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.predict_geometry import load_development
from revision.richer_ensembles import OUTPUT, compute
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file

MANIFEST_SHA = "7230e0034e2e8d2dcfb12230c8dac9ee25803d5b29d0d674f00c453d83a9e58b"
SOURCE_SHA = "f629d3ad7de3208d0038e9520f5b4a24f8cfd3e29b6637572f714e5627d4e364"


def reference_score(y, mask, prediction, family):
    if family not in ("ct", "band"):
        return float(mean_absolute_error(y[mask], prediction[mask]))
    # For each row, select the class with the largest predicted score.
    labels = np.argmax(prediction, axis=-1) if family == "ct" else prediction[..., 1] >= .5
    scores = []
    for j in range(y.shape[-1]):
        actual, guessed = y[:, :, j][mask[:, :, j]], labels[:, :, j][mask[:, :, j]]
        scores.append(f1_score(actual, guessed, labels=list(range(4)) if family == "ct" else None,
                               average="macro" if family == "ct" else "binary", zero_division=0))
    return -float(np.mean(scores))


def reference_calibration(members, y, mask):
    if len(members) != 5:
        raise ValueError("All five members required")
    mean = np.add.reduce(members) / 5.
    variance = np.add.reduce([(p - mean)**2 for p in members]) / 5.
    return float(np.mean((y[mask] - mean[mask])**2 / np.maximum(variance[mask], 1e-8)))


def main(args):
    root = args.project_root.resolve()
    out = root / "revision/results" / f"richer_ensembles_{'native' if args.native else 'local'}_audit.json"
    source = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source)
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or out.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("Isolated root, new receipt and clean execution required")
    path = root / OUTPUT
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(path) != MANIFEST_SHA:
        raise ValueError("Frozen ensemble manifest changed")
    record = json.loads(path.read_text())
    body = {k: v for k, v in record.items() if k != "content_sha256"}
    if object_sha256(body) != record["content_sha256"] or record["source_manifest_sha256"] != SOURCE_SHA:
        raise ValueError("Wrong ensemble content/source")
    verify_snapshot(root, record["execution"], SOURCE_SHA)
    replay = compute(root)
    close(replay, {k: record[k] for k in replay})
    data, split = load_development(root)
    count = 0
    for name, model in record["models"].items():
        for family, entry in model["families"].items():
            if [m["seed"] for m in entry["members"]] != record["fixed_seeds"]:
                raise ValueError("Member order changed")
            y, mask = target_arrays(data.loc[split["val"]], family)
            members = []
            for member in entry["members"]:
                path = root / member["folder"] / "validation_predictions.npz"
                if sha256_file(path) != member["prediction_sha256"]:
                    raise ValueError("Changed member predictions")
                with np.load(path, allow_pickle=False) as saved:
                    verify_prediction(saved, split["val"], y, mask, family)
                    members.append(saved["prediction"].astype(np.float64))
            mean = np.add.reduce(members) / 5.
            close(reference_score(y, mask, mean, family), entry["validation_score"])
            close(mask.sum(0).tolist(), entry["valid_labels_by_solvent_output"])
            if family == "energy":
                close(reference_calibration(members, y, mask),
                      model["energy_uncertainty_calibration"]["epistemic_variance_scale"])
            count += 1
        print("Independently audited " + name, flush=True)
    receipt = {"status": "passed", "manifest_sha256": MANIFEST_SHA, "source_manifest_sha256": source,
               "configurations": len(record["models"]), "families_checked": count,
               "n_validation_molecules": len(split["val"]), "states": 30,
               "test_data_used": False, "held_domain_targets_used": False, "new_model_inference": False,
               "scope": "Saved inner-validation arrays; independent sklearn scores and explicit aggregation/calibration. Native Booster replay remains bound through member receipts.",
               "runtime": runtime_manifest(C.REPO_ROOT), "script_sha256": sha256_file(Path(__file__))}
    out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    main(parser.parse_args())
