"""Bind original graph/hybrid artifacts for validation-only all-head export."""

import argparse
import json
from pathlib import Path

from revision.audit_original_selection import MODELS, sha
from revision.predict_geometry import load_development
from tmqmg_es.provenance import object_sha256


def runtime_configuration(config, root):
    """Relocate I/O only; never change architecture, seeds, or learned parameters."""
    if config["model_id"] not in MODELS or config["regime"] not in ("G", "C"):
        raise ValueError("Only original graph/hybrid anchors are permitted")
    if config.get("subset") is not None or config.get("revision_readout") is not None:
        raise ValueError("Subsets or modified readouts are not original anchors")
    if config["cutoff"] != 5.0 or not all(config.get(k) for k in ("use_ct", "use_nto", "use_peak", "use_band")):
        raise ValueError("Unexpected original architecture/target scope")
    cfg = dict(config)
    cfg.update(cache_dir=str(root / "revision/cache/architecture"),
               out_dir=str(root / "revision/results/original_anchor_validation" /
                           f"{config['model_id']}_seed{config['seed']}"),
               development_table=str(root / "outputs/phase1/development_cleaned.parquet"),
               development_split=str(root / "outputs/phase1/splits/development.json"),
               data_fingerprint_file=str(root / "outputs/phase1/data_fingerprint.json"))
    return cfg


def prepare(root):
    bindings = {}

    def bind(relative):
        bindings[relative] = sha(root / relative)
        return json.loads((root / relative).read_text())

    reconciled = bind("revision/results/original_selection_reconciled.json")
    prior = bind("revision/results/original_selection_audit.json")
    energy = bind("revision/results/original_energy_validation_audit.json")
    manifest = bind("manifests/final_ensemble_manifest.json")
    architecture = bind("revision/protocol_architecture.json")
    if (reconciled["status"] != "passed_selection_replay_with_documented_historical_metadata"
            or energy["status"] != "passed_saved_energy_validation_audit"
            or reconciled["prior_failed_receipt_sha256"] != bindings["revision/results/original_selection_audit.json"]
            or energy["reconciliation_sha256"] != bindings["revision/results/original_selection_reconciled.json"]
            or energy["manifest_sha256"] != bindings["manifests/final_ensemble_manifest.json"]
            or prior["manifest_sha256"] != bindings["manifests/final_ensemble_manifest.json"]):
        raise ValueError("Original-anchor prerequisite receipts disagree")
    for relative, digest in reconciled["source_sha256"].items():
        if sha(root / relative) != digest:
            raise ValueError("Reconciliation source changed")
        bindings[relative] = digest
    table, split = load_development(root)
    counts = {k: len(split[k]) for k in ("train", "val")}
    ids_hash = {k: object_sha256(split[k]) for k in ("train", "val")}
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if counts != {"train": 59417, "val": 7431} or ids_hash != energy["ids_sha256"]:
        raise ValueError("Original development split changed")
    if counts != architecture["counts"] or ids_hash != architecture["ids_sha256"]:
        raise ValueError("Architecture cache cohort differs")
    for relative in ("outputs/phase1/splits/development.json", "outputs/phase1/data_fingerprint.json"):
        bind(relative)
    bindings["outputs/phase1/development_cleaned.parquet"] = sha(root / "outputs/phase1/development_cleaned.parquet")
    cache_bindings = {}
    for kind in ("baseline", "u-NatQ", "d-NatQ"):
        relative = f"revision/results/architecture_cache_audit/{kind}.json"
        receipt = bind(relative)
        source_relative = f"revision/results/architecture_cache_audit/{kind}.sources.json"
        bindings[source_relative] = sha(root / source_relative)
        if (receipt["status"] != "passed" or receipt["smoke"] or receipt["test_data_used"]
                or receipt["ids_sha256"] != ids_hash or receipt["counts"] != counts
                or not receipt["all_cache_targets_and_masks_checked"]
                or not receipt["all_geometry_sources_verified"] or not receipt["independent_networkx_replay"]
                or receipt["protocol_sha256"] != bindings["revision/protocol_architecture.json"]
                or receipt["source_records_sha256"] != bindings[source_relative]):
            raise ValueError("Incomplete or inconsistent graph-cache audit")
        cache_bindings.update(receipt["cache_files_sha256"])
    records = []
    for model in MODELS:
        members = manifest["models"][model]["members"]
        if [m["seed"] for m in members] != manifest["fixed_seeds"]:
            raise ValueError("Fixed seeds differ")
        for member in members:
            record = next(r for r in reconciled["members"] if r["model"] == model and r["seed"] == member["seed"])
            for relative, digest in ((member["artifact"], member["artifact_sha256"]),
                                     (member["validation_predictions"], member["validation_predictions_sha256"]),
                                     (member["run_dir"] + "/report.json", record["report_sha256"]),
                                     (member["run_dir"] + "/run_manifest.json", record["run_manifest_sha256"])):
                if sha(root / relative) != digest:
                    raise ValueError("Original anchor artifact changed")
                bindings[relative] = digest
            cfg = json.loads((root / member["run_dir"] / "report.json").read_text())["config"]
            runtime_configuration(cfg, root)
            records.append({"model": model, "seed": member["seed"], "run_dir": member["run_dir"],
                            "canonical_config_sha256": object_sha256(cfg),
                            "configuration_reconciliation": record["configuration_reconciliation"]})
    return {"status": "frozen_validation_export_scope", "scope": "original_validation_only",
            "models": list(MODELS), "seeds": manifest["fixed_seeds"], "members": records,
            "counts": counts, "ids_sha256": ids_hash, "bound_files_sha256": bindings,
            "native_cache_files_sha256": cache_bindings,
            "cache_hashes_verified_locally": False,
            "native_cache_gate_required": True, "state_count": 30,
            "target_scope": "30 energies and f in each solvent; available regional heads; CT/NTO only qualifying visible transition",
            "test_inference_authorized": False, "held_domain_inference_authorized": False,
            "training_authorized": False, "export_complete": False,
            "requirements": ["Clean immutable exporter snapshot required before execution",
                             "Verify all bound artifacts and native cache hashes before inference",
                             "Use validation IDs only; never train or resume",
                             "Strict state-dict loading and finite tensor checks",
                             "Compare native energy replay to original saved energies with atol=rtol=1e-5",
                             "Independent local all-head target/mask/ID/range audit before downstream comparison"],
            "preparation_source_sha256": sha(Path(__file__))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    root = parser.parse_args().project_root.resolve()
    destination = root / "revision/protocol_original_anchor_validation.json"
    if destination.exists():
        raise FileExistsError(destination)
    protocol = prepare(root)
    destination.write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    print(destination, len(protocol["members"]))


if __name__ == "__main__":
    main()
