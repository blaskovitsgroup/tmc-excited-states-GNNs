"""Check UFF coverage using supplied SMILES topology and untouched CIF coordinates."""

import argparse
import json
import signal
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file


def mapped_molecule(smiles, charge, graph):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES unavailable")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("SMILES parse failure")
    mol = Chem.AddHs(mol)
    Chem.SanitizeMol(mol)
    if Chem.GetFormalCharge(mol) != charge:
        raise ValueError("SMILES formal charge mismatch")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Disconnected SMILES")
    topology = nx.Graph()
    for atom in mol.GetAtoms():
        topology.add_node(atom.GetIdx(), z=atom.GetAtomicNum())
    topology.add_edges_from((b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds())
    if Counter(nx.get_node_attributes(topology, "z").values()) != Counter(nx.get_node_attributes(graph, "z").values()):
        raise ValueError("SMILES/CIF composition mismatch")
    mapping = nx.vf2pp_isomorphism(topology, graph, node_label="z")
    if mapping is None:
        raise ValueError("SMILES/CIF connectivity mismatch")
    conformer = Chem.Conformer(mol.GetNumAtoms())
    conformer.Set3D(True)
    for atom, label in mapping.items():
        conformer.SetAtomPosition(atom, tuple(graph.nodes[label]["pos"]))
    mol.RemoveAllConformers()
    mol.AddConformer(conformer)
    return mol


def check_parameters(mol):
    if not AllChem.UFFHasAllMoleculeParams(mol):
        raise ValueError("UFF atom parameters unavailable")
    for bond in mol.GetBonds():
        if AllChem.GetUFFBondStretchParams(mol, bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) is None:
            raise ValueError("UFF bond parameters unavailable")
    for atom in mol.GetAtoms():
        neighbors = [a.GetIdx() for a in atom.GetNeighbors()]
        for i, left in enumerate(neighbors):
            for right in neighbors[i + 1:]:
                if AllChem.GetUFFAngleBendParams(mol, left, atom.GetIdx(), right) is None:
                    raise ValueError("UFF angle parameters unavailable")
    ff = AllChem.UFFGetMoleculeForceField(mol, vdwThresh=10.0, ignoreInterfragInteractions=False)
    if ff is None or not np.isfinite(ff.CalcEnergy()) or not np.isfinite(ff.CalcGrad()).all():
        raise ValueError("UFF force field cannot be constructed with finite energy/gradient")
    return float(ff.CalcEnergy())


def serialize_molecule(mol):
    return {"rdkit_json": Chem.MolToJSON(mol), "coordinates_angstrom": mol.GetConformer().GetPositions().tolist()}


def deserialize_molecule(payload):
    mol = Chem.JSONToMols(payload["rdkit_json"])[0]
    # JSON retains the molecular graph, but derived hybridization must be rebuilt.
    Chem.SanitizeMol(mol)
    coordinates = np.asarray(payload["coordinates_angstrom"], dtype=float)
    if coordinates.shape != (mol.GetNumAtoms(), 3) or not np.isfinite(coordinates).all():
        raise ValueError("Invalid serialized coordinates")
    conformer = mol.GetConformer()
    for index, position in enumerate(coordinates):
        conformer.SetAtomPosition(index, tuple(position))
    return mol


def main(args):
    from revision.cif_geometries import read_structure

    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("Refusing to overwrite force-field feasibility records")
    split_path = C.REPO_ROOT / "outputs/phase1/splits/development.json"
    table_path = C.REPO_ROOT / "outputs/phase1/development_cleaned.parquet"
    fingerprint = json.loads((C.REPO_ROOT / "outputs/phase1/data_fingerprint.json").read_text())
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(split_path) != fingerprint["development_split_sha256"] or sha256_file(table_path) != fingerprint["development_table_sha256"]:
        raise ValueError("Development provenance changed")
    split = json.loads(split_path.read_text())
    if "test" in split:
        raise ValueError("No test inputs authorized")
    table = pd.read_parquet(table_path, columns=["id", "smiles", "charge", "metal_center"]).set_index("id")
    extraction_path = C.REPO_ROOT / "revision/data/csd_geometries/extraction.csv"
    summary = json.loads(extraction_path.with_name("summary.json").read_text())
    if sha256_file(extraction_path) != summary["extraction_sha256"]:
        raise ValueError("CSD extraction changed")
    extraction = pd.read_csv(extraction_path).set_index("id")
    ids = [m for m in split["val"] if extraction.loc[m, "status"] == "extracted"]
    (out / "mols").mkdir(parents=True)
    records = []
    def timed_out(signum, frame):
        raise TimeoutError("UFF preparation exceeded 5-second per-complex budget")

    previous_handler = signal.signal(signal.SIGALRM, timed_out)
    for i, molecule_id in enumerate(ids):
        started = time.monotonic()
        row = extraction.loc[molecule_id]
        record = {"id": molecule_id, "metal": table.loc[molecule_id, "metal_center"]}
        try:
            signal.setitimer(signal.ITIMER_REAL, 5.0)
            path = Path(row.cif_path)
            if sha256_file(path) != row.cif_sha256:
                raise ValueError("CIF changed")
            graph, structural_hash = read_structure(path, molecule_id)
            if structural_hash != row.structural_sha256:
                raise ValueError("CIF structural content changed")
            graph = graph.subgraph(json.loads(row.atom_labels)).copy()
            with rdBase.BlockLogs():
                mol = mapped_molecule(table.loc[molecule_id, "smiles"], int(table.loc[molecule_id, "charge"]), graph)
                energy = check_parameters(mol)
            mol_path = out / "mols" / f"{molecule_id}.json"
            mol_path.write_text(json.dumps(serialize_molecule(mol)) + "\n")
            reloaded = deserialize_molecule(json.loads(mol_path.read_text()))
            if reloaded is None or Chem.MolToSmiles(reloaded) != Chem.MolToSmiles(mol):
                raise ValueError("JSON topology round trip failed")
            if not np.array_equal(reloaded.GetConformer().GetPositions(), mol.GetConformer().GetPositions()):
                raise ValueError("JSON coordinate round trip failed")
            record.update(status="prepared", initial_energy_kcal_mol=energy, mol_sha256=sha256_file(mol_path),
                          cif_sha256=row.cif_sha256, n_atoms=mol.GetNumAtoms(),
                          n_dative_bonds=sum(b.GetBondType() == Chem.BondType.DATIVE for b in mol.GetBonds()))
        except Exception as exc:
            record.update(status="excluded", reason=str(exc))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
        record["preparation_seconds"] = time.monotonic() - started
        records.append(record)
        if (i + 1) % 500 == 0:
            print(f"UFF preparation {i + 1}/{len(ids)}", flush=True)
    signal.signal(signal.SIGALRM, previous_handler)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "feasibility.csv", index=False)
    report = {"scope": "validation_only", "excited_state_targets_read": False,
              "n_eligible_csd_validation": len(ids), "n_prepared": int((frame.status == "prepared").sum()),
              "exclusion_counts": frame.loc[frame.status == "excluded", "reason"].value_counts().to_dict(),
              "rdkit_version": rdBase.rdkitVersion, "extraction_sha256": sha256_file(extraction_path),
              "per_complex_preparation_timeout_seconds": 5,
              "feasibility_sha256": sha256_file(out / "feasibility.csv"),
              "script_sha256": sha256_file(Path(__file__)),
              "definition": "UFF eligibility only, not optimization or predictive validation. Supplied tmQMg SMILES provides bond orders/atom charges; its H-complete element-labeled topology must be isomorphic to the complete CIF component. CIF coordinates mapped by topology, not DFT coordinate similarity. No bond-order, formal-charge or atom-type repairs.",
              "limitations": ["This is not a complete XYZ-only force-field preparation pipeline: supplied SMILES is an additional input.",
                              "Parameter availability and finite gradients do not establish chemically accurate metal coordination energetics.",
                              "No inference of oxidation state or electronic-state character is made.",
                              "CSD-derived files remain private pending licensing review."],
              "documentation": "https://www.rdkit.org/docs/source/rdkit.Chem.rdForceFieldHelpers.html"}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
