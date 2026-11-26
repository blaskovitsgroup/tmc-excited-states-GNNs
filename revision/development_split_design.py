"""Outcome-independent domain and nested-subset design on development IDs only."""

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import pandas as pd

from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file

DESIGN_SEED = 20261014


# Build a connectivity graph from identity and geometry links. Every molecule in a connected
# component gets a common group label.
def merged_groups(identity, links):
    graph = nx.Graph()
    graph.add_nodes_from(identity["id"])
    for _, rows in identity.groupby("identity_group", sort=False):
        ids = rows["id"].tolist()
        graph.add_edges_from((ids[0], other) for other in ids[1:])
    known = set(graph.nodes)
    for a, b in links:
        if a not in known or b not in known:
            raise ValueError("Geometry overlap references an unknown identity ID")
        graph.add_edge(a, b)
    return {m: min(component) for component in nx.connected_components(graph) for m in component}


# Start with the original development pool and identify every group touched by the selected holdout.
# Separate exact holdouts from excluded companions.
def domain_split(split, groups, selected):
    pool = set(split["train"]) | set(split["val"])
    if not selected or not selected <= pool:
        raise ValueError("Domain must be a nonempty subset of original development IDs")
    # Find the groups associated with the held-out molecules.
    held_groups = {groups[m] for m in selected}
    excluded = {m for m in pool if groups[m] in held_groups} - selected
    # Remove those groups from both training and validation.
    result = {p: [m for m in split[p] if groups[m] not in held_groups] for p in ("train", "val")}
    result.update(held_out_domain=sorted(selected), group_companions_excluded=sorted(excluded))
    parts = [set(result[p]) for p in result]
    # Verify that the resulting partitions account for every molecule and that groups cannot cross
    # from inner training or validation into the held domain.
    if set.union(*parts) != pool or sum(map(len, parts)) != len(pool):
        raise ValueError("Domain split is incomplete or overlapping")
    group_sets = [{groups[m] for m in result[p]} for p in ("train", "val", "held_out_domain")]
    if any(a & b for i, a in enumerate(group_sets) for b in group_sets[i+1:]):
        raise ValueError("Identity/geometry component crosses a domain partition")
    if not result["train"] or not result["val"]:
        raise ValueError("Empty inner development partition")
    return result


# Build groups within chemical strata, then order them reproducibly for the reduced-data experiment.
def nested_subsets(train_ids, metadata, groups, fractions=(.01, .1, .5, 1.)):
    strata, members = {}, {}
    for m in train_ids:
        members.setdefault(groups[m], []).append(m)
    for group, ids in members.items():
        row = metadata.loc[min(ids)]
        size = "small" if row.n_atoms <= 40 else "medium" if row.n_atoms <= 65 else "large"
        stratum = (str(row.metal_center), int(row.charge), size)
        strata.setdefault(stratum, []).append(group)
    for group_list in strata.values():
        group_list.sort(key=lambda g: hashlib.sha256(f"{DESIGN_SEED}|{g}".encode()).hexdigest())
    result = {}
    # Accumulate whole groups at each fraction and check that every smaller training set is contained
    # in the next larger one.
    previous = set()
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError("Invalid learning fraction")
        selected = {g for values in strata.values() for g in values[:math.ceil(fraction * len(values))]}
        ids = [m for m in train_ids if groups[m] in selected]
        if not previous <= set(ids):
            raise ValueError("Learning subsets are not nested")
        previous = set(ids)
        result[str(fraction)] = {"train": ids, "identity_components": len(selected),
                                 "molecules": len(ids), "actual_molecule_fraction": len(ids)/len(train_ids),
                                 "ids_sha256": object_sha256(ids)}
    if fractions[-1] == 1. and result["1.0"]["train"] != train_ids:
        raise ValueError("Full subset does not recover original training order")
    return result


# Check the saved split and table against their fingerprints before reading molecular metadata.
def main(args):
    root = C.REPO_ROOT
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Split-design record already exists")
    fingerprint_path = root / "outputs/phase1/data_fingerprint.json"
    fingerprint = json.loads(fingerprint_path.read_text())
    table_path = root / "outputs/phase1/development_cleaned.parquet"
    split_path = root / "outputs/phase1/splits/development.json"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if (sha256_file(table_path) != fingerprint["development_table_sha256"]
            or sha256_file(split_path) != fingerprint["development_split_sha256"]):
        raise ValueError("Development inputs changed")
    split = json.loads(split_path.read_text())
    metadata = pd.read_parquet(table_path, columns=["id", "metal_center", "charge", "n_atoms"]).set_index("id", verify_integrity=True)
    pool = set(split["train"]) | set(split["val"])
    if set(metadata.index) != pool:
        raise ValueError("Unexpected development metadata IDs")
    identity_path = root / "outputs/phase1/splits/identity_groups.csv"
    # Merge the identity and geometry links. Explicit rules select Fe, Ru, Ir, charge and size
    # domains, and domain_split applies the same grouping logic to each.
    identity = pd.read_csv(identity_path, usecols=["id", "identity_group"])
    overlap_path = root / "revision/results/all_geometry_overlap_components.json"
    links = json.loads(overlap_path.read_text())["all_distinct_id_links"]
    groups = merged_groups(identity, links)
    if {groups[m] for m in split["train"]} & {groups[m] for m in split["val"]}:
        raise ValueError("New geometry component links original training and validation")
    selectors = {f"metal_{m}": set(metadata.index[metadata.metal_center == m]) for m in ("Fe", "Ru", "Ir")}
    selectors.update({f"charge_{q:+d}": set(metadata.index[metadata.charge == q]) for q in (-1, 1)})
    selectors["size_above_72_atoms"] = set(metadata.index[metadata.n_atoms > 72])
    domains = {}
    for name, selected in selectors.items():
        parts = domain_split(split, groups, selected)
        domains[name] = {"partitions": parts, "counts": {p: len(v) for p, v in parts.items()},
                         "ids_sha256": {p: object_sha256(v) for p, v in parts.items()}}
    curves = nested_subsets(split["train"], metadata, groups)
    # Save the domain assignments and nested training subsets with their counts and fingerprints.
    # These files define the later fits.
    result = {"status": "split_design_only_pending_training_protocol", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "original_development_pool_only", "original_test_ids_included": False,
              "excited_state_target_columns_read": False, "test_inference_authorized": False,
              "models_trained": False, "domain_predictions_performed": False,
              "domain_rationale": "Fe, Ru and Ir provide populated 3d, 4d and 5d metal holdouts; -1 and +1 test charge extrapolation. More than 72 atoms is the upper approximately 20 percent by development covariates. No outcome/error was used to choose a domain.",
              "split_policy": "Keep original in-domain training and validation roles; all out-of-domain development molecules become the held-out domain for newly trained scratch models. Remove all identity/geometry companions from inner development even when they do not meet the domain selector. Original test set is untouched and excluded from this study design.",
              "initialization_policy": "Never initialize domain models from original or full-development checkpoints: those have seen held-out-domain molecules. Fit normalizers/class weights and any descriptor tuning exclusively inside each domain's inner train/val partition. Use all 30 states and all actually available target families in both environments.",
              "metal_holdout_limit": "Element-specific atomic embedding rows for entirely withheld metals have no trained gradient updates; record this limitation and held-element coverage. An unseen metal one-hot column similarly has no learned tree split. Do not call these pretrained cross-element models.",
              "historical_exposure": "These IDs belonged to earlier development data. Scratch fits can test model-specific OOD transfer, but the study is not an untouched confirmatory holdout.",
              "domains": domains, "learning_subsets": curves, "learning_validation_ids_sha256": object_sha256(split["val"]),
              "learning_subset_policy": "One deterministic hash order per metal/charge/size stratum of merged identity components; ceiling(fraction * stratum group count), so rare strata survive and realized molecule fractions exceed nominal small fractions. Same nested IDs for all model families and all five optimization seeds; original validation IDs unchanged. No target-based balancing.",
              "group_merge_policy": "Transitive union of original chemical/geometry identity groups and every audited DFT/xTB/CSD geometry link, including paths through IDs outside the development pool; only development IDs may enter new partitions.",
              "missing_work": ["Ligand-defined holdouts with explicit ligand identity/scaffold definition and SMILES coverage audit", "Frozen model/tuning/compute budgets and domain-specific training/validation guards", "Native optimizer smokes and independent split audit", "Saved evaluation authorization before any held-out-domain prediction"],
              "input_sha256": {str(p.relative_to(root)): sha256_file(p) for p in
                               (fingerprint_path, table_path, split_path, identity_path, overlap_path)},
              "script_sha256": sha256_file(Path(__file__))}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"domains": {k: v["counts"] for k,v in domains.items()},
                      "learning_molecules": {k: v["molecules"] for k,v in curves.items()}, "sha256": sha256_file(out)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
