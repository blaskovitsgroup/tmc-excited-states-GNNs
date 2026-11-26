"""Read-only CSD CIF coverage and asymmetric-unit completeness audit."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import gemmi
import pandas as pd

from revision.geometry_inputs import revision_output
from tmqmg_es.provenance import sha256_file


def audit(source, table, out, xyz_dir):
    out = revision_output(out)
    if out.exists():
        raise RuntimeError("Refusing to overwrite the CSD inventory")
    out.mkdir(parents=True)
    targets = pd.read_parquet(table, columns=["id", "metal_center", "charge"])
    wanted = set(targets.id)
    matches = defaultdict(list)
    n_cif = 0
    # Index the available crystal structures before matching them to molecules in the target table.
    for folder in sorted(source.iterdir()):
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if path.suffix.lower() != ".cif":
                continue
            n_cif += 1
            if path.stem.upper() in wanted:
                matches[path.stem.upper()].append(path)
    records = []
    # Start from every target molecule so the inventory also records cases without a usable crystal structure.
    for i, row in enumerate(targets.itertuples(index=False)):
        paths = sorted(matches[row.id])
        record = {"id": row.id, "metal": row.metal_center, "formal_charge": row.charge,
                  "n_matching_files": len(paths), "status": "absent"}
        if paths:
            hashes = [sha256_file(p) for p in paths]
            record.update(paths=json.dumps([str(p) for p in paths]), sha256=json.dumps(hashes))
            if len(set(hashes)) > 1:
                record["status"] = "conflicting_cif_copies"
            else:
                try:
                    doc = gemmi.cif.read_file(str(paths[0]))
                    if len(doc) != 1 or doc[0].name.upper() != row.id:
                        raise ValueError("CIF data block/ID mismatch")
                    block = doc[0]
                    labels = list(block.find_values("_atom_site_label"))
                    elements = [gemmi.Element(v).name for v in block.find_values("_atom_site_type_symbol")]
                    if len(labels) != len(elements) or len(labels) != len(set(labels)):
                        raise ValueError("Invalid or repeated atom labels")
                    cif = gemmi.make_small_structure_from_block(block)
                    if len(cif.sites) != len(labels):
                        raise ValueError("Incomplete site parsing")
                    expected = Counter(line.split()[0] for line in (xyz_dir / f"{row.id}.xyz").read_text().splitlines()[2:] if line.strip())
                    observed = Counter(elements)
                    syms = list(block.find_values("_geom_bond_site_symmetry_1")) + list(block.find_values("_geom_bond_site_symmetry_2"))
                    record.update(status="parsed", n_asymmetric_atoms=len(elements),
                                  asymmetric_composition_matches=observed == expected,
                                  n_hydrogens=observed["H"], expected_hydrogens=expected["H"],
                                  n_partial_occupancy=sum(site.occ < 0.999 for site in cif.sites),
                                  has_nonidentity_bond_symmetry=any(s not in (".", "?", "1_555") for s in syms),
                                  has_bond_table=bool(list(block.find_values("_geom_bond_atom_site_label_1"))))
                except Exception as exc:
                    record.update(status="parse_failure", error=f"{type(exc).__name__}: {exc}")
        records.append(record)
        if (i + 1) % 10000 == 0:
            print(f"CIF audit: {i + 1}/{len(targets)}", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "inventory.csv", index=False)
    summary = {"n_source_cifs": n_cif, "n_target_ids": len(targets),
               "n_ids_with_cif": int((frame.n_matching_files > 0).sum()),
               "status_counts": frame.status.value_counts().to_dict(),
               "source_directory": str(source), "source_modified": False,
               "table_columns_used": ["id", "metal_center", "charge"],
               "targets_used_for_selection": False,
               "interpretation": "File coverage and asymmetric-unit audit only. Symmetry expansion, molecular-fragment selection, complete hydrogen coverage and formal-charge compatibility must be verified before prediction.",
               "inventory_sha256": sha256_file(out / "inventory.csv"), "gemmi": gemmi.__version__}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("source", "table", "out", "xyz-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    audit(args.source, args.table, args.out, args.xyz_dir)
