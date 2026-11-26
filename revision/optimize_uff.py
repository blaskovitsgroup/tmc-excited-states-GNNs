"""Run the frozen UFF validation-geometry experiment, preserving failures."""

import argparse
import io
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem

from revision.geometry_inputs import revision_output
from revision.uff_feasibility import check_parameters, deserialize_molecule
from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file


def optimize(mol, protocol):
    check_parameters(mol)
    ff = AllChem.UFFGetMoleculeForceField(mol, vdwThresh=protocol["vdw_threshold"],
                                        ignoreInterfragInteractions=protocol["ignore_interfragment_interactions"])
    before = float(ff.CalcEnergy())
    started = time.monotonic()
    code = ff.Minimize(maxIts=protocol["max_iterations"], forceTol=protocol["force_tolerance"],
                       energyTol=protocol["energy_tolerance"])
    elapsed = time.monotonic() - started
    energy, gradient = float(ff.CalcEnergy()), np.asarray(ff.CalcGrad(), dtype=float)
    positions = mol.GetConformer().GetPositions()
    finite = np.isfinite(positions).all() and np.isfinite(energy) and np.isfinite(gradient).all()
    decreased = energy <= before + 1e-6 * max(1, abs(before))
    accepted = code == 0 and finite and decreased
    return {"status": "converged" if accepted else "not_accepted", "return_code": code,
            "initial_energy_kcal_mol": before, "final_energy_kcal_mol": energy,
            "finite": bool(finite), "energy_nonincreasing": bool(decreased),
            "max_gradient_component": float(np.max(np.abs(gradient))), "optimization_seconds": elapsed}


def main(args):
    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("UFF optimization already exists")
    protocol_path = C.REPO_ROOT / "revision/protocol_uff.json"
    protocol = json.loads(protocol_path.read_text())
    summary_path = args.inputs / "summary.json"
    summary = json.loads(summary_path.read_text())
    feasibility_path = args.inputs / "feasibility.csv"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if summary["scope"] != "validation_only" or summary["feasibility_sha256"] != sha256_file(feasibility_path):
        raise ValueError("Unverified UFF input manifest")
    prepared = pd.read_csv(feasibility_path)
    prepared = prepared.loc[prepared.status == "prepared"]
    val_ids = set(json.loads((C.REPO_ROOT / "outputs/phase1/splits/development.json").read_text())["val"])
    if not set(prepared.id).issubset(val_ids) or len(prepared) != summary["n_prepared"]:
        raise ValueError("Nonvalidation or incomplete UFF inputs")
    (out / "xyz").mkdir(parents=True)
    (out / "not_accepted_xyz").mkdir()
    records = []
    diagnostics = io.StringIO()
    logger = logging.getLogger("rdkit")
    original_handlers = logger.handlers[:]
    logger.handlers = [logging.StreamHandler(diagnostics)]
    rdBase.LogToPythonLogger()
    for row in prepared.itertuples(index=False):
        diagnostics.seek(0)
        diagnostics.truncate(0)
        started = time.monotonic()
        result = {"id": row.id, "metal": row.metal, "input_mol_sha256": row.mol_sha256}
        try:
            path = args.inputs / "mols" / f"{row.id}.json"
            if sha256_file(path) != row.mol_sha256:
                raise ValueError("UFF input molecule changed")
            mol = deserialize_molecule(json.loads(path.read_text()))
            before = Chem.MolToSmiles(mol)
            result.update(optimize(mol, protocol))
            if Chem.MolToSmiles(mol) != before:
                raise ValueError("UFF changed molecular topology")
            if result["finite"]:
                positions = mol.GetConformer().GetPositions()
                folder = "xyz" if result["status"] == "converged" else "not_accepted_xyz"
                xyz = out / folder / f"{row.id}.xyz"
                lines = [str(mol.GetNumAtoms()), f"CSD_code = {row.id} | q = {Chem.GetFormalCharge(mol)} | geometry = UFF_from_CSD"]
                # Walk the inputs together. Strict pairing catches different lengths instead of
                # silently dropping trailing entries.
                lines += [f"{atom.GetSymbol()} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for atom, p in zip(mol.GetAtoms(), positions, strict=True)]
                xyz.write_text("\n".join(lines) + "\n")
                result["xyz_sha256"] = sha256_file(xyz)
        except Exception as exc:
            result.update(status="failed", reason=str(exc))
        result["rdkit_diagnostics"] = diagnostics.getvalue()
        result["setup_and_optimization_seconds"] = time.monotonic() - started
        records.append(result)
        print(f"{row.id}: {result['status']}", flush=True)
    logger.handlers = original_handlers
    rdBase.LogToCppStreams()
    frame = pd.DataFrame(records)
    frame.to_csv(out / "optimization.csv", index=False)
    report = {"scope": "validation_only", "test_data_used": False, "excited_state_targets_read": False,
              "n_attempted": len(frame), "status_counts": frame.status.value_counts().to_dict(),
              "input_summary_sha256": sha256_file(summary_path), "protocol_sha256": sha256_file(protocol_path),
              "optimization_table_sha256": sha256_file(out / "optimization.csv"),
              "rdkit_version": rdBase.rdkitVersion, "script_sha256": sha256_file(Path(__file__)),
              "optimization_seconds_sum": float(frame.optimization_seconds.sum()) if "optimization_seconds" in frame else 0.0,
              "setup_and_optimization_seconds_sum": float(frame.setup_and_optimization_seconds.sum()),
              "predictions_performed": False}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
