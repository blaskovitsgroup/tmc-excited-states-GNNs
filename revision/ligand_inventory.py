"""Ground-state-only inventory of supplied-graph coordinating ligand identities."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase

from revision.geometry_inputs import revision_output
from revision.structural_features import FeatureUnavailable, coordinating_fragments, supplied_molecule
from tmqmg_es import config as C
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.provenance import object_sha256, sha256_file


def ligand_records(explicit, adjacency, metal):
    coordinating = coordinating_fragments(adjacency, metal)
    donor_counts = {frozenset(i - (i > metal) for i in atoms): len(donors) for atoms, donors in coordinating}
    cut = Chem.RWMol(explicit)
    for atom in cut.GetAtoms():
        atom.SetNoImplicit(True)
    cut.RemoveAtom(metal)
    cut.UpdatePropertyCache(strict=False)
    mappings = []
    fragments = Chem.GetMolFrags(cut, asMols=True, sanitizeFrags=False, fragsMolAtomMapping=mappings)
    records, seen = [], set()
    # Walk the inputs together. Strict pairing catches different lengths instead of silently dropping
    # trailing entries.
    for fragment, indices in zip(fragments, mappings, strict=True):
        index_key = frozenset(indices)
        if index_key not in donor_counts:
            continue
        fragment.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(fragment)
        key = Chem.MolToSmiles(fragment, canonical=True, isomericSmiles=False,
                               allHsExplicit=True, allBondsExplicit=True)
        if not key:
            raise FeatureUnavailable("empty_ligand_identity")
        records.append({"key": key, "key_sha256": hashlib.sha256(key.encode()).hexdigest(),
                        "n_heavy_atoms": sum(a.GetAtomicNum() > 1 for a in fragment.GetAtoms()),
                        "n_atoms_including_h": fragment.GetNumAtoms(),
                        "source_graph_donor_atoms": donor_counts[index_key]})
        seen.add(index_key)
    if seen != set(donor_counts):
        raise FeatureUnavailable("unmapped_coordinating_fragment")
    return sorted(records, key=lambda r: (r["key"], r["source_graph_donor_atoms"]))


def main(args):
    root = C.REPO_ROOT
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Refusing to replace ligand inventory")
    previous_path = root / "revision/data/structural_features/summary.json"
    previous = json.loads(previous_path.read_text())
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(args.parent) != previous["source_parent_sha256"]:
        raise ValueError("Changed ground-state parent CSV")
    split_path = root / "outputs/phase1/splits/development.json"
    split = json.loads(split_path.read_text())
    fingerprint = json.loads((root / "outputs/phase1/data_fingerprint.json").read_text())
    if "test" in split or sha256_file(split_path) != fingerprint["development_split_sha256"]:
        raise ValueError("Invalid development split")
    ids = split["train"] + split["val"]
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if len(set(ids)) != 66848 or len(ids) != 66848:
        raise ValueError("Missing/duplicate development IDs")
    parent = pd.read_csv(args.parent, usecols=["id", "smiles", "charge", "metal_center", "n_atoms"]).set_index("id", verify_integrity=True).loc[ids]
    match_path = root / "revision/data/tmQM_2024/matched_geometries.csv"
    if sha256_file(match_path) != previous["matching_sha256"]:
        raise ValueError("Changed geometry matching table")
    matching = pd.read_csv(match_path).set_index("id", verify_integrity=True)
    prep_path = root / "revision/data/structural_features/preparation.csv"
    # The prior native/local feature audits verified these per-molecule source records.
    if sha256_file(prep_path) != previous["preparation_sha256"]:
        raise ValueError("Changed structural feature source records")
    preparation = pd.read_csv(prep_path).set_index("id", verify_integrity=True)
    rows, index = [], defaultdict(lambda: {"molecules": [], "metals": Counter(), "charges": Counter(),
                                         "donor_counts": Counter()})
    for i, molecule_id in enumerate(ids):
        source = parent.loc[molecule_id]
        xyz = args.xyz / f"{molecule_id}.xyz"
        if sha256_file(xyz) != matching.loc[molecule_id, "dft_sha256"]:
            raise ValueError("Changed DFT XYZ input")
        z, _ = parse_xyz(xyz)
        if len(z) != source.n_atoms:
            raise ValueError("XYZ and ground-state table atom counts differ")
        smiles = source.smiles if isinstance(source.smiles, str) else ""
        digest = hashlib.sha256(smiles.encode()).hexdigest()
        if digest != preparation.loc[molecule_id, "smiles_sha256"]:
            raise ValueError("Supplied SMILES differs from audited feature input")
        record = {"id": molecule_id, "partition": "train" if i < len(split["train"]) else "val",
                  "xyz_sha256": matching.loc[molecule_id, "dft_sha256"], "smiles_sha256": digest}
        try:
            _, explicit, _, adjacency, metal = supplied_molecule(source.smiles, z, source.charge)
            ligands = ligand_records(explicit, adjacency, metal)
        except (FeatureUnavailable, RuntimeError, ValueError) as exc:
            record.update(status="unavailable", reason=f"{type(exc).__name__}:{exc}")
        else:
            record.update(status="available", ligands=ligands)
            for key in sorted({r["key"] for r in ligands}):
                item = index[key]
                item["molecules"].append(molecule_id)
                item["metals"][source.metal_center] += 1
                item["charges"][str(int(source.charge))] += 1
                item["donor_counts"].update(str(r["source_graph_donor_atoms"]) for r in ligands if r["key"] == key)
                sizes = {r["n_heavy_atoms"] for r in ligands if r["key"] == key}
                if len(sizes) != 1:
                    raise ValueError("Canonical identity has inconsistent heavy-atom counts")
                item["n_heavy_atoms"] = sizes.pop()
        if (record["status"] == "available") != (preparation.loc[molecule_id, "ligand_morgan_status"] == "available"):
            raise ValueError(f"Ligand availability differs from audited structural features: {molecule_id}")
        rows.append(record)
        if (i+1) % 10000 == 0:
            print(f"Ligand inventory {i+1}/{len(ids)}", flush=True)
    ordered = [{"key": key, "key_sha256": hashlib.sha256(key.encode()).hexdigest(),
                "n_molecules": len(value["molecules"]), **value}
               for key, value in sorted(index.items(), key=lambda kv: (-len(kv[1]["molecules"]), kv[0]))]
    result = {"status": "inventory_only_no_domain_selected", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "original_development_ground_state_inputs_only", "excited_state_targets_read": False,
              "test_data_used": False, "test_inference_authorized": False, "n_molecules": len(ids),
              "availability": dict(Counter(r["status"] for r in rows)),
              "failure_reasons": dict(Counter(r["reason"] for r in rows if r["status"] != "available")),
              "definition": "Connected components after deleting the sole metal from validated supplied SMILES with explicit hydrogens. Keep only components bonded to the metal in that supplied graph. Preserve atomic formal charges, bond orders and hydrogens; do not cap, protonate or reassign ligand charges. Canonical all-explicit SMILES without stereochemistry groups stereoisomers. Attachment/denticity is recorded but not part of the identity key, so alternative coordination modes cannot evade a ligand identity holdout.",
              "limitations": "These are supplied-graph ligand identities, not independently validated free ligands or chemical scaffold classes. Agreement with XYZ composition/charge does not prove every TMC bond is correct. Missing/invalid identities must be excluded from a strict ligand-holdout study because absence of the held ligand cannot be verified, not because their model errors are large. Other studies retain them under their original protocols.",
              "rdkit_version": rdBase.rdkitVersion, "partition_ids_sha256": {p: object_sha256(split[p]) for p in ("train", "val")},
              "input_sha256": {"parent_ground_state_csv": sha256_file(args.parent),
                               str(match_path.relative_to(root)): sha256_file(match_path),
                               str(prep_path.relative_to(root)): sha256_file(prep_path),
                               str(previous_path.relative_to(root)): sha256_file(previous_path),
                               str(split_path.relative_to(root)): sha256_file(split_path)},
              "rows": rows, "ligand_identities": ordered, "script_sha256": sha256_file(Path(__file__))}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps({"availability": result["availability"], "ligand_identities": len(ordered),
                      "sha256": sha256_file(out)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--xyz", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
