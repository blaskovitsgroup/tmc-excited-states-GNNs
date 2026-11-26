"""Freeze the comparison design, not an executable training authorization."""

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tmqmg_es.provenance import sha256_file, object_sha256


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / "revision/protocol_cheap_topology_design.json"
    if out.exists():
        raise RuntimeError("Design already frozen")
    architecture = json.loads((root / "revision/protocol_architecture.json").read_text())
    identity_path = root / "revision/results/cheap_topology_identity.json"
    identity = json.loads(identity_path.read_text())
    # Verify that the inputs are the same files used to define this calculation.
    for rel, digest in identity["input_sha256"].items():
        if sha256_file(root / rel) != digest:
            raise ValueError(f"Identity evidence changed: {rel}")
    assert identity["status"] == "passed_existing_composition_evidence_crosscheck"
    coverage = pd.read_csv(root / "revision/results/cheap_topology_coverage/coverage.csv",
                           keep_default_na=False)
    split_path = root / "outputs/phase1/splits/development.json"
    split = json.loads(split_path.read_text())
    assert coverage.id.tolist() == split["train"] + split["val"]
    assert not coverage.id.duplicated().any()
    available = set(coverage.loc[coverage.status == "available", "id"])
    parts = {p: [i for i in split[p] if i in available] for p in ("train", "val")}
    assert len(parts["train"]) == 56953 and len(parts["val"]) == 7125
    anchor = next(r for r in architecture["conditions"]
                  if r["condition"]["name"] == "graph_baseline_mean")
    config = copy.deepcopy(anchor["configuration_first_seed_relative_paths"])
    # Runtime paths and graph-source adapters must be supplied by a later
    # execution freeze; do not accidentally reuse the architecture cache.
    for key in ("out_dir", "cache_dir", "development_split", "natqg_root"):
        config.pop(key)
    paths = ["revision/protocol_architecture.json",
             "revision/results/cheap_topology_identity.json",
             "revision/results/cheap_topology_coverage/audit.json",
             "revision/results/cheap_topology_coverage/coverage.csv",
             "revision/cheap_topology.py", "outputs/phase1/splits/development.json",
             "revision/protocol_test_eligibility.json",
             "revision/freeze_cheap_topology_design.py"]
    record = {
        "status": "design_frozen_before_training_implementation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_ready": False,
        "test_inference_authorized": False,
        "seeds": architecture["seeds"],
        "conditions": ["supplied_smiles_binary_mean", "nbo_connectivity_matched_subset_mean"],
        "new_fits_planned": 10,
        "partition_ids": parts,
        "partition_ids_sha256": {p: object_sha256(v) for p, v in parts.items()},
        "input_sha256": {p: sha256_file(root / p) for p in paths},
        "configuration_template": config,
        "architecture": "Same graph_baseline mean readout, hidden192, three graph layers, four node channels and one edge channel; same downstream heads.",
        "selection": "Inherit architecture energy-only validation checkpoint rule and original optimizer/loss budget; no new hyperparameter search.",
        "targets": architecture["targets"],
        "validity": "All five fixed seeds must yield technically valid selected checkpoints and pass all-head audits before a five-member comparison. Preserve failures, do not replace seeds or silently reduce membership. Finite selected energies in (0,15] eV.",
        "input_semantics": {
            "supplied_smiles_binary_mean": "Atomic number, formal atomic charge, degree, covalent radius; explicit-H SMILES order; binary bidirectional connectivity.",
            "nbo_connectivity_matched_subset_mean": "Original baseline GML atomic number, covalent radius, electronegativity, degree; integer Wiberg edge feature; original graph order.",
        },
        "interpretation": "A bundled representation comparison, not an isolated bond-source experiment: node semantics and edge features differ. No XYZ positions or NBO values enter the SMILES model, but supplied SMILES are geometry-derived upstream.",
        "missing_input_policy": "Retain all2770 unavailable cases and reasons; no repairs, no repartitioning. Both fits use identical available training IDs and validation IDs. Full-data original models provide context only.",
        "pre_submission_requirements": [
            "Implement isolated target-free graph adapter and matching training wrappers.",
            "Audit graph tensors, atom-order-specific metal indices, all targets/masks and ordered subset IDs independently.",
            "Verify no XYZ-coordinate or NBO-feature dependency in the SMILES model forward path.",
            "Native optimizer/all-head smoke for both conditions and parameter-count equality.",
            "Freeze executable source/configuration/cache manifests, then reconcile scheduler and receipts before each submission.",
        ],
        "outer_evaluation": "Separate authorization/readiness amendment required; do not alter the existing frozen71-task plan or reuse its authorization for this new control.",
    }
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(out.name, sha256_file(out))


if __name__ == "__main__":
    main()
