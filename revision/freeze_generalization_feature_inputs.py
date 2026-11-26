"""Bind audited feature slices without authorizing inference or changing data."""

import json
from pathlib import Path

from revision.audit_generalization_feature_tables import audit
from revision.generalization_descriptor_adapter_smoke import PLAN, PLAN_SHA
from revision.replay_generalization_features import chosen_ids
from tmqmg_es.provenance import object_sha256, sha256_file


def freeze(root):
    table_audit = audit(root)
    paths = {"native": "revision/results/generalization_features_native_replay.json",
             "local": "revision/results/generalization_features_local_frozen_replay.json"}
    records = {k: json.loads((root / p).read_text()) for k, p in paths.items()}
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / paths["native"]) != "26bb4183c4d98b764735a3acc5e704c66172dfc7039ba720a580167d10e0bc53":
        raise ValueError("Native receipt differs from retrieved native hash")
    for record in records.values():
        if (record["status"] != "passed_raw_feature_replay" or record["outer_targets_read"]
                or record["model_inference_performed"] or record["table_audit"] != table_audit
                or [row["id"] for row in record["rows"]] != chosen_ids(root)
                or not all(row["exact_replay"] is True for row in record["rows"])):
            raise ValueError("Incomplete replay evidence")
    for key in ("rows", "script_sha256", "selection", "preparation_rdkit_version"):
        if records["native"][key] != records["local"][key]:
            raise ValueError("Native/local replay disagreement: " + key)
    plan = json.loads((root / PLAN).read_text())
    if sha256_file(root / PLAN) != PLAN_SHA:
        raise ValueError("Changed evaluation plan")
    base = root / "revision/data/generalization_outer_features"
    preparation = json.loads((base / "preparation.json").read_text())
    output = root / "revision/results/generalization_feature_inputs"
    output.mkdir(exist_ok=False)
    manifests = {}
    for task in plan["tasks"]:
        if task["kind"] != "descriptor":
            continue
        cohort, condition = task["cohort"], task["condition"]
        tier = condition.removeprefix("descriptor_")
        folder = output / f"task_{task['task_id']:03d}"
        folder.mkdir()
        feature = str((base / cohort / (tier + ".parquet")).relative_to(root))
        available = str((base / cohort / (tier + "_availability.parquet")).relative_to(root))
        hashes = {path: sha256_file(root / path) for path in (feature, available, *paths.values())}
        fields = dict(ids_sha256=object_sha256(plan["cohorts"][cohort]["ids"]),
                      features_sha256=hashes[feature], availability_sha256=hashes[available])
        derived = {}
        for runtime, evidence in paths.items():
            path = folder / (runtime + "_audit.json")
            record = dict(status="passed", **fields, runtime=runtime,
                          raw_replay_evidence=evidence, raw_replay_sha256=hashes[evidence],
                          scope="All-row table integrity and assembly;256 hash-selected raw replays, not exhaustive raw replay",
                          preparation_sha256=table_audit["preparation_sha256"])
            with path.open("x") as handle:
                json.dump(record, handle, indent=2, allow_nan=False)
            relative = str(path.relative_to(root))
            derived[runtime + "_audit"] = relative
            hashes[relative] = sha256_file(path)
        manifest = dict(status="audited_outer_descriptor_inputs", task_id=task["task_id"],
                        cohort=cohort, condition=condition, ids_sha256=fields["ids_sha256"],
                        features=feature, availability=available, **derived,
                        columns=preparation["tiers"][tier]["columns"], files_sha256=hashes,
                        new_fitting=False, excited_state_targets_used=False,
                        evaluation_authorized=False, protocol_sha256=PLAN_SHA)
        path = folder / "manifest.json"
        with path.open("x") as handle:
            json.dump(manifest, handle, indent=2, allow_nan=False)
        manifests[str(task["task_id"])] = dict(path=str(path.relative_to(root)), sha256=sha256_file(path))
    with (output / "index.json").open("x") as handle:
        json.dump(dict(status="frozen_input_manifests_only", tasks=manifests,
                       evaluation_authorized=False, script_sha256=sha256_file(Path(__file__))), handle, indent=2)


if __name__ == "__main__":
    from tmqmg_es import config as C
    freeze(C.REPO_ROOT)
