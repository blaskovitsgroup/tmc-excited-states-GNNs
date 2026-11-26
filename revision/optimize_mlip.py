"""Relax CSD-derived validation geometries with a frozen MLIP, preserving failures.

Runs in the separate MLIP environment, never in the frozen inference runtime.
No excited-state target, test identifier or prediction error is read here.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.provenance import sha256_file

CLASH_ANGSTROM = 0.35


def minimum_distance(positions):
    if len(positions) < 2:
        return float("inf")
    distances = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    return float(distances[np.triu_indices(len(positions), 1)].min())


def relax(atoms, protocol, calculator):
    """Relax one structure; return the record and the final positions."""
    from ase.optimize import LBFGS

    atoms.calc = calculator
    started = time.monotonic()
    initial_energy = float(atoms.get_potential_energy())
    initial_fmax = float(np.abs(atoms.get_forces()).max())
    optimizer = LBFGS(atoms, logfile=None)
    converged = bool(optimizer.run(fmax=protocol["force_convergence_eV_per_angstrom"],
                                   steps=protocol["max_steps"]))
    steps = int(optimizer.get_number_of_steps())
    elapsed = time.monotonic() - started
    positions = np.asarray(atoms.get_positions(), dtype=float)
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=float)
    final_fmax = float(np.abs(forces).max())
    finite = bool(np.isfinite(positions).all() and np.isfinite(energy) and np.isfinite(forces).all())
    separation = minimum_distance(positions)
    record = {
        "status": "converged" if (converged and finite and separation >= CLASH_ANGSTROM) else "not_accepted",
        "optimizer_converged": converged, "steps": steps, "finite": finite,
        "initial_energy_eV": initial_energy, "final_energy_eV": energy,
        "initial_max_force_eV_per_angstrom": initial_fmax,
        "final_max_force_eV_per_angstrom": final_fmax,
        "energy_nonincreasing": bool(energy <= initial_energy + 1e-6 * max(1.0, abs(initial_energy))),
        "minimum_interatomic_distance_angstrom": separation,
        "has_overlapping_sites": bool(separation < CLASH_ANGSTROM),
        "relaxation_seconds": elapsed,
    }
    if not record["optimizer_converged"]:
        record["reason"] = f"did not reach fmax within {protocol['max_steps']} steps"
    elif not finite:
        record["reason"] = "nonfinite coordinates, energy or forces"
    elif record["has_overlapping_sites"]:
        record["reason"] = f"interatomic distance below {CLASH_ANGSTROM} Angstrom"
    return record, positions


CALCULATORS = ("mace_omol", "mace_polar")


def build_calculator(protocol, device):
    selection = protocol["model_selection"]
    name = selection.get("calculator", "mace_omol")
    if name not in CALCULATORS:
        raise ValueError(f"Unsupported MLIP calculator: {name}")
    import mace.calculators

    model_path = C.REPO_ROOT / selection["selected_asset"]
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(model_path) != selection["selected_asset_sha256"]:
        raise ValueError("MLIP checkpoint hash differs from the frozen protocol")
    factory = getattr(mace.calculators, name)
    return factory(model=str(model_path), device=device, default_dtype=protocol["dtype"])


def assign_state(atoms, charge, protocol):
    """Attach the per-structure state the calculator reads from atoms.info."""
    atoms.info["charge"] = charge
    atoms.info["spin"] = protocol["spin_multiplicity"]
    if "external_field_V_per_angstrom" in protocol:
        atoms.info["external_field"] = list(protocol["external_field_V_per_angstrom"])
    atoms.pbc = False
    return atoms


def cohort_ids(protocol, extraction, split, cohort):
    extracted = [m for m in split["val"] if m in extraction.index and extraction.loc[m, "status"] == "extracted"]
    if cohort == "extended_csd_eligible":
        return extracted
    eligibility_path = C.REPO_ROOT / "revision/protocol_uff_eligibility.json"
    eligibility = json.loads(eligibility_path.read_text())
    if eligibility["test_inference_authorized"] or eligibility["prediction_errors_used_for_selection"]:
        raise ValueError("Invalid UFF eligibility record")
    selected = eligibility["eligible_validation_ids"]
    if not set(selected).issubset(extracted):
        raise ValueError("Paired cohort is not a subset of the CSD-eligible validation set")
    return selected


def main(args):
    from ase import Atoms

    out = revision_output(args.out)
    protocol_path = C.REPO_ROOT / args.protocol
    protocol = json.loads(protocol_path.read_text())
    if protocol["test_inference_authorized"] or protocol["excited_state_targets_read"]:
        raise ValueError("Protocol scope is not validation-only")
    geometry_tag = protocol.get("geometry_tag", "MACE_OMOL_0_from_CSD")
    extraction_path = C.REPO_ROOT / "revision/data/csd_geometries/extraction.csv"
    csd_protocol = json.loads((C.REPO_ROOT / "revision/protocol_csd.json").read_text())
    if sha256_file(extraction_path) != csd_protocol["extraction_sha256"]:
        raise ValueError("CSD extraction manifest changed")
    extraction = pd.read_csv(extraction_path).set_index("id", verify_integrity=True)
    split = json.loads((C.REPO_ROOT / "outputs/phase1/splits/development.json").read_text())
    if "test" in split:
        raise ValueError("Development split unexpectedly contains test IDs")
    ids = cohort_ids(protocol, extraction, split, args.cohort)
    if args.shards > 1:
        ids = [m for i, m in enumerate(ids) if i % args.shards == args.shard]
    if args.limit:
        ids = ids[: args.limit]
    if not ids:
        raise ValueError("No MLIP relaxation inputs")
    out.mkdir(parents=True, exist_ok=True)
    xyz_dir = out / "xyz"
    rejected_dir = out / "not_accepted_xyz"
    xyz_dir.mkdir(exist_ok=True)
    rejected_dir.mkdir(exist_ok=True)
    table_path = C.REPO_ROOT / "outputs/phase1/development_cleaned.parquet"
    charges = pd.read_parquet(table_path, columns=["id", "charge"]).set_index("id", verify_integrity=True)
    calculator = build_calculator(protocol, args.device)
    source_dir = C.REPO_ROOT / "revision/data/csd_geometries/xyz"
    records = []
    for molecule_id in ids:
        source = source_dir / f"{molecule_id}.xyz"
        record = {"id": molecule_id, "source_xyz_sha256": sha256_file(source)}
        try:
            if record["source_xyz_sha256"] != extraction.loc[molecule_id, "xyz_sha256"]:
                raise ValueError("CSD coordinate hash changed")
            charge = int(charges.loc[molecule_id, "charge"])
            if charge != int(extraction.loc[molecule_id, "charge"]):
                raise ValueError("Charge disagreement between sources")
            z, pos = parse_xyz(source)
            atoms = assign_state(Atoms(numbers=z, positions=np.asarray(pos, dtype=float)), charge, protocol)
            record["charge"] = charge
            record["n_atoms"] = len(z)
            result, positions = relax(atoms, protocol, calculator)
            record.update(result)
            if not np.array_equal(atoms.get_atomic_numbers(), z):
                raise ValueError("Relaxation changed elemental composition or atom order")
            if record["finite"]:
                folder = xyz_dir if record["status"] == "converged" else rejected_dir
                destination = folder / f"{molecule_id}.xyz"
                lines = [str(len(z)),
                         f"CSD_code = {molecule_id} | q = {charge} | geometry = {geometry_tag}"]
                lines += [f"{symbol} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}"
                          for symbol, p in zip(atoms.get_chemical_symbols(), positions, strict=True)]
                destination.write_text("\n".join(lines) + "\n")
                record["xyz_sha256"] = sha256_file(destination)
        except Exception as exc:  # preserved, never silently skipped
            record.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        records.append(record)
        print(f"{molecule_id}: {record['status']}", flush=True)
    frame = pd.DataFrame(records)
    suffix = "" if args.shards == 1 else f"_shard{args.shard:03d}"
    table = out / f"relaxation{suffix}.csv"
    frame.to_csv(table, index=False)
    report = {
        "scope": "validation_only", "test_data_used": False, "excited_state_targets_read": False,
        "cohort": args.cohort, "shard": args.shard, "shards": args.shards,
        "n_attempted": len(frame), "status_counts": frame.status.value_counts().to_dict(),
        "protocol_sha256": sha256_file(protocol_path),
        "model_sha256": protocol["model_selection"]["selected_asset_sha256"],
        "extraction_sha256": sha256_file(extraction_path),
        "relaxation_table_sha256": sha256_file(table),
        "relaxation_seconds_sum": float(frame.relaxation_seconds.sum()) if "relaxation_seconds" in frame else 0.0,
        "steps_sum": int(frame.steps.sum()) if "steps" in frame else 0,
        "device": args.device, "script_sha256": sha256_file(Path(__file__)),
        "predictions_performed": False,
    }
    (out / f"summary{suffix}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["paired_856", "extended_csd_eligible"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--protocol", default="revision/protocol_mlip.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int)
    main(parser.parse_args())
