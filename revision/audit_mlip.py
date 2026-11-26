"""Independently check MLIP-relaxed coordinates, identities and force convergence.

Re-reads every saved structure, verifies its hash, composition and atom order
against the CSD source, and recomputes the maximum force at the saved
coordinates with the same frozen checkpoint. Runs in the MLIP environment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revision.geometry_inputs import revision_output
from revision.optimize_mlip import CLASH_ANGSTROM, assign_state, build_calculator, minimum_distance
from tmqmg_es import config as C
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.provenance import sha256_file


def maximum_force_norm(forces):
    forces = np.asarray(forces, dtype=float)
    if forces.ndim != 2 or forces.shape[1] != 3 or not len(forces) or not np.isfinite(forces).all():
        raise ValueError("Invalid recomputed forces")
    return float(np.linalg.norm(forces, axis=1).max())


def collect(folder):
    """Merge per-shard relaxation tables and summaries without dropping rows."""
    tables = sorted(folder.glob("relaxation*.csv"))
    summaries = sorted(folder.glob("summary*.json"))
    if not tables:
        raise ValueError(f"No relaxation table in {folder}")
    # Join the pieces in their existing order. The resulting row or column positions follow that
    # order.
    frame = pd.concat([pd.read_csv(p) for p in tables], ignore_index=True)
    if frame.id.duplicated().any():
        raise ValueError("Duplicate molecule across relaxation shards")
    return frame.set_index("id", verify_integrity=True), tables, summaries


def main(args):
    from ase import Atoms

    out = revision_output(args.out)
    if out.exists():
        raise RuntimeError("MLIP audit already exists")
    protocol_path = C.REPO_ROOT / args.protocol
    protocol = json.loads(protocol_path.read_text())
    folder = C.REPO_ROOT / args.relaxation
    records, tables, summaries = collect(folder)
    for path in summaries:
        summary = json.loads(path.read_text())
        if summary["test_data_used"] or summary["excited_state_targets_read"]:
            raise ValueError(f"Invalid relaxation scope: {path}")
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if summary["protocol_sha256"] != sha256_file(protocol_path):
            raise ValueError(f"Relaxation used a different protocol: {path}")
        table = folder / path.name.replace("summary", "relaxation").replace(".json", ".csv")
        if summary["relaxation_table_sha256"] != sha256_file(table):
            raise ValueError(f"Relaxation table changed: {table}")
        if summary["model_sha256"] != protocol["model_selection"]["selected_asset_sha256"]:
            raise ValueError(f"Relaxation used a different checkpoint: {path}")
    split = json.loads((C.REPO_ROOT / "outputs/phase1/splits/development.json").read_text())
    if not set(records.index).issubset(set(split["val"])):
        raise ValueError("Nonvalidation molecule in MLIP relaxation")
    extraction = pd.read_csv(C.REPO_ROOT / "revision/data/csd_geometries/extraction.csv").set_index("id")
    if args.expected_shards is not None:
        if len(tables) != args.expected_shards or len(summaries) != args.expected_shards:
            raise ValueError("Incomplete relaxation shard inventory")
        expected = [m for m in split["val"] if m in extraction.index and extraction.loc[m, "status"] == "extracted"]
        if set(records.index) != set(expected):
            raise ValueError("Relaxation cohort differs from full CSD-eligible validation cohort")
        for shard in range(args.expected_shards):
            summary = json.loads((folder / f"summary_shard{shard:03d}.json").read_text())
            frame = pd.read_csv(folder / f"relaxation_shard{shard:03d}.csv")
            if (summary["shard"] != shard or summary["shards"] != args.expected_shards
                    or frame.id.tolist() != expected[shard::args.expected_shards]
                    or summary["n_attempted"] != len(frame)
                    or summary["status_counts"] != frame.status.value_counts().to_dict()):
                raise ValueError(f"Shard identity or counts disagree: {shard}")
    charges = pd.read_parquet(C.REPO_ROOT / "outputs/phase1/development_cleaned.parquet",
                              columns=["id", "charge"]).set_index("id", verify_integrity=True)
    source_dir = C.REPO_ROOT / "revision/data/csd_geometries/xyz"
    calculator = build_calculator(protocol, args.device) if args.recompute_forces else None
    threshold = protocol["force_convergence_eV_per_angstrom"]
    checked, flagged = [], []
    for molecule_id, row in records.iterrows():
        if row.status != "converged":
            continue
        if row.charge != charges.loc[molecule_id, "charge"] or row.charge != extraction.loc[molecule_id, "charge"]:
            raise ValueError(f"Charge differs from source: {molecule_id}")
        if row.source_xyz_sha256 != extraction.loc[molecule_id, "xyz_sha256"]:
            raise ValueError(f"Recorded source hash differs: {molecule_id}")
        path = folder / "xyz" / f"{molecule_id}.xyz"
        if sha256_file(path) != row.xyz_sha256:
            raise ValueError(f"Saved MLIP coordinates changed: {molecule_id}")
        if sha256_file(source_dir / f"{molecule_id}.xyz") != extraction.loc[molecule_id, "xyz_sha256"]:
            raise ValueError(f"CSD source changed: {molecule_id}")
        z, pos = parse_xyz(path)
        source_z, _ = parse_xyz(source_dir / f"{molecule_id}.xyz")
        if not np.array_equal(z, source_z):
            raise ValueError(f"Composition or atom order changed: {molecule_id}")
        positions = np.asarray(pos, dtype=float)
        if not np.isfinite(positions).all():
            raise ValueError(f"Nonfinite saved coordinates: {molecule_id}")
        separation = minimum_distance(positions)
        if separation < CLASH_ANGSTROM:
            raise ValueError(f"Accepted structure has overlapping sites: {molecule_id}")
        entry = {"id": molecule_id, "n_atoms": int(len(z)),
                 "minimum_interatomic_distance_angstrom": separation,
                 "recorded_max_force_eV_per_angstrom": float(row.final_max_force_eV_per_angstrom)}
        if calculator is not None:
            atoms = assign_state(Atoms(numbers=z, positions=positions), int(row.charge), protocol)
            atoms.calc = calculator
            energy = float(atoms.get_potential_energy())
            if not np.isfinite(energy):
                raise ValueError(f"Nonfinite recomputed energy: {molecule_id}")
            fmax = maximum_force_norm(atoms.get_forces())
            entry.update(recomputed_energy_eV=energy, recomputed_max_force_eV_per_angstrom=fmax,
                         energy_difference_eV=energy - float(row.final_energy_eV),
                         force_within_threshold=bool(fmax <= threshold * args.force_tolerance_factor))
            if not entry["force_within_threshold"]:
                flagged.append(molecule_id)
        checked.append(entry)
    accepted = set(records.index[records.status == "converged"])
    if {p.stem for p in (folder / "xyz").glob("*.xyz")} != accepted:
        raise ValueError("Saved accepted coordinate files do not match the accepted set")
    report = {
        "status": "requires_force_review" if flagged else "passed",
        "scope": "validation_geometry_only", "test_data_used": False,
        "n_attempts": int(len(records)), "n_accepted": int(len(accepted)),
        "status_counts": records.status.value_counts().to_dict(),
        "not_accepted_ids": sorted(records.index[records.status != "converged"]),
        "force_threshold_eV_per_angstrom": threshold,
        "force_definition": "maximum per-atom Euclidean force norm (ASE convergence criterion)",
        "recorded_force_definition": "maximum absolute Cartesian force component in original relaxation tables",
        "force_tolerance_factor": args.force_tolerance_factor,
        "forces_recomputed": bool(calculator is not None),
        "force_review_ids": flagged,
        "max_recomputed_force_eV_per_angstrom": max((e["recomputed_max_force_eV_per_angstrom"] for e in checked
                                                     if "recomputed_max_force_eV_per_angstrom" in e), default=None),
        "max_absolute_energy_difference_eV": max((abs(e["energy_difference_eV"]) for e in checked
                                                  if "energy_difference_eV" in e), default=None),
        "relaxation_tables_sha256": {p.name: sha256_file(p) for p in tables},
        "protocol_sha256": sha256_file(protocol_path),
        "script_sha256": sha256_file(Path(__file__)),
        "rows": checked,
        "geometry_overlap_check_still_required": True,
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--relaxation", default="revision/data/mlip_relaxed_validation")
    parser.add_argument("--protocol", default="revision/protocol_mlip.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--recompute-forces", action="store_true")
    parser.add_argument("--force-tolerance-factor", type=float, default=1.5)
    parser.add_argument("--expected-shards", type=int)
    main(parser.parse_args())
