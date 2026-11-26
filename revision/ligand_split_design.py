"""Exact supplied-ligand holdouts, defined without excited-state outcomes."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rdkit import Chem

from revision.development_split_design import domain_split, merged_groups
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file

INVENTORY_SHA = "a3005d4bacaefce7a36b06f500b4c70b5266011389db945aa3d085b6bbb6a35b"
AUDIT_SHA = "0df73696d3a7f6829724cb6ef3bc877b08c7d13e1d97330cc3c86b731c70f3de"
AUDIT_SOURCE = "4803c85c4e31825a93fed277188e03a1e54022ef19587bb8bc71a58ee465cd0f"
# Give each study an explicit ligand definition so the selection can be reproduced.
LIGANDS = {
    "triphenylphosphine": {
        "unbound_identity_smiles": "P(c1ccccc1)(c1ccccc1)c1ccccc1",
        "key_sha256": "99f37b129f5fce2fdf296b86dc15ad2d2e3465588548e77f604f65c21664658c",
    },
    "2_2_bipyridine": {
        "unbound_identity_smiles": "n1ccccc1-c1ccccn1",
        "key_sha256": "46255250ede3872882e1c52eae21129fb9629e8b4e9721989cc0085f57ac65c3",
    },
}


# Convert a ligand structure to a canonical molecular string. Different input atom orders should
# produce the same lookup key.
def identity_key(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    for atom in mol.GetAtoms():
        atom.SetNoImplicit(True)
    mol.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(mol)
    # Canonical ordering keeps atom order from deciding ligand identity.
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False,
                           allHsExplicit=True, allBondsExplicit=True)


# Identify development molecules whose ligands are known. Exclude entire related groups when some
# ligand identities cannot be established.
def known_identity_pool(split, groups, rows):
    pool = set(split["train"]) | set(split["val"])
    if len(rows) != len(pool) or {r["id"] for r in rows} != pool:
        raise ValueError("Ligand inventory does not cover exactly the development pool")
    unknown = {r["id"] for r in rows if r["status"] != "available"}
    blocked_groups = {groups[m] for m in unknown}
    blocked = {m for m in pool if groups[m] in blocked_groups}
    known = {p: [m for m in split[p] if m not in blocked] for p in ("train", "val")}
    return known, {"unknown_ligand_identity": sorted(unknown),
                   "unknown_identity_group_companions": sorted(blocked - unknown)}


# Verify the ligand inventory and the evidence for its preparation before making a new split.
def main(args):
    root = C.REPO_ROOT
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Refusing to overwrite ligand split design")
    inventory_path = root / "revision/results/development_ligand_inventory.json"
    audit_path = root / "revision/results/development_ligand_inventory_native_audit.json"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(inventory_path) != INVENTORY_SHA or sha256_file(audit_path) != AUDIT_SHA:
        raise ValueError("Unexpected ligand inventory or audit")
    audit = json.loads(audit_path.read_text())
    if (audit["status"] != "passed" or audit["inventory_sha256"] != INVENTORY_SHA
            or audit["source_manifest_sha256"] != AUDIT_SOURCE
            or audit["available_complexes_independently_replayed"] != 65702
            or audit["atom_order_invariance_checked"] != 65702
            or audit["unavailable_sources_checked"] != 1146 or audit["distinct_ligand_keys"] != 35793):
        raise ValueError("Incomplete ligand identity audit")
    verify_snapshot(root, "ligand_audit_induced_20261014", AUDIT_SOURCE)
    source = root / "revision/executions/ligand_audit_induced_20261014/revision/audit_ligand_inventory.py"
    if sha256_file(source) != audit["script_sha256"]:
        raise ValueError("Unexpected independent ligand audit implementation")
    inventory = json.loads(inventory_path.read_text())
    base_path = root / "revision/results/development_domain_split_design.json"
    base = json.loads(base_path.read_text())
    # Verify that the inputs are the same files used to define this calculation.
    for relative, digest in base["input_sha256"].items():
        if sha256_file(root / relative) != digest:
            raise ValueError("Development split source changed")
    # Combine the original development assignments with identity and geometry groups to construct the
    # eligible pool.
    split = json.loads((root / "outputs/phase1/splits/development.json").read_text())
    identity = pd.read_csv(root / "outputs/phase1/splits/identity_groups.csv", usecols=["id", "identity_group"])
    links = json.loads((root / "revision/results/all_geometry_overlap_components.json").read_text())["all_distinct_id_links"]
    groups = merged_groups(identity, links)
    known, exclusions = known_identity_pool(split, groups, inventory["rows"])
    pool = set(known["train"]) | set(known["val"])
    metadata = pd.read_parquet(root / "outputs/phase1/development_cleaned.parquet",
                              columns=["id", "metal_center", "charge", "n_atoms"]).set_index("id", verify_integrity=True)
    entries = {row["key_sha256"]: row for row in inventory["ligand_identities"]}
    domains = {}
    # Find molecules containing the selected exact ligand and compare those IDs with the saved
    # inventory. Then withhold the groups they touch.
    for name, definition in LIGANDS.items():
        key = identity_key(definition["unbound_identity_smiles"])
        if hashlib.sha256(key.encode()).hexdigest() != definition["key_sha256"]:
            raise ValueError("Named ligand does not reproduce the supplied-graph identity key")
        entry = entries[definition["key_sha256"]]
        selected = {r["id"] for r in inventory["rows"] if r["id"] in pool
                    and any(x["key"] == key for x in r.get("ligands", []))}
        if selected != set(entry["molecules"]) & pool:
            raise ValueError("Inventory row and key-index ligand selectors disagree")
        parts = domain_split(known, groups, selected)
        held = metadata.loc[parts["held_out_domain"]]
        # Save the partitions, coverage and selection rules so later workers can train and evaluate
        # against the same definition.
        domains[name] = {"definition": {**definition, "key": key}, "partitions": parts,
                         "counts": {p: len(ids) for p, ids in parts.items()},
                         "ids_sha256": {p: object_sha256(ids) for p, ids in parts.items()},
                         "held_out_metals": held.metal_center.value_counts().sort_index().to_dict(),
                         "held_out_charges": {str(int(k)): int(v) for k, v in held.charge.value_counts().sort_index().items()},
                         "held_out_atom_count_range": [int(held.n_atoms.min()), int(held.n_atoms.max())]}
    result = {"status": "split_design_only_pending_training_protocol", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "original_development_pool_only", "original_test_ids_included": False,
              "excited_state_target_columns_read": False, "test_inference_authorized": False,
              "models_trained": False, "domain_predictions_performed": False,
              "rationale": "Two common chemically distinct coordinating ligands, triphenylphosphine and 2,2'-bipyridine, selected by ground-state identity/coverage only. Each exact ligand is withheld in a separate study; no error-based domain selection.",
              "identity_scope": "Exact metal-removed supplied-graph identity with explicit H, charges and bond orders; stereochemistry and source attachment mode do not distinguish keys. Substituted analogues, other phosphines/pyridines and related chelate scaffolds may remain in training. These are exact-ligand transfer tests, not scaffold-disjoint or universal ligand-family generalization.",
              "unknown_policy": "Exclude all complexes with unknown/invalid coordinating ligand identities and every known-identity companion in their transitive identity/geometry components before defining either ligand study. Their absence of the held ligand cannot be established. This restriction applies only to the strict ligand studies, not the original or other-domain studies.",
              "common_exclusions": exclusions, "common_exclusion_counts": {k: len(v) for k, v in exclusions.items()},
              "known_pool_counts": {p: len(v) for p, v in known.items()},
              "domains": domains,
              "training_policy": base["initialization_policy"],
              "historical_exposure": base["historical_exposure"],
              "group_merge_policy": base["group_merge_policy"],
              "remaining": "Independently audit these splits; freeze model/optimization budgets and domain-specific input/normalization guards; save explicit held-domain evaluation authorization before prediction.",
              "input_sha256": {**base["input_sha256"], **{str(p.relative_to(root)): sha256_file(p)
                                for p in (base_path, inventory_path, audit_path)}},
              "script_sha256": sha256_file(Path(__file__))}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"domains": {k: v["counts"] for k, v in domains.items()},
                      "exclusions": result["common_exclusion_counts"], "sha256": sha256_file(out)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
