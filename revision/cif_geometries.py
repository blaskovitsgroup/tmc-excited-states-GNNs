"""Extract complete molecular components from supplied CSD CIF bond tables.

Non-identity bond symmetry is rejected, not silently ignored. The inspected
CSD exports already list complete molecules with identity-image bonds.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import gemmi
import networkx as nx
import numpy as np
import pandas as pd

from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.provenance import sha256_file, object_sha256


def read_structure(path, expected_id):
    doc = gemmi.cif.read_file(str(path))
    if len(doc) != 1 or doc[0].name.upper() != expected_id:
        raise ValueError("CIF block/ID mismatch")
    block = doc[0]
    small = gemmi.make_small_structure_from_block(block)
    if not small.sites or not small.cell.is_crystal():
        raise ValueError("Missing coordinates or unit cell")
    graph = nx.Graph()
    for site in small.sites:
        if site.occ < 0.999 or site.disorder_group != 0:
            raise ValueError("Partial/disordered site")
        p = small.cell.orthogonalize(site.fract)
        xyz = [p.x, p.y, p.z]
        if not np.isfinite(xyz).all() or site.label in graph:
            raise ValueError("Nonfinite/repeated site")
        graph.add_node(site.label, z=site.element.atomic_number, pos=xyz)
    labels1 = list(block.find_values("_geom_bond_atom_site_label_1"))
    labels2 = list(block.find_values("_geom_bond_atom_site_label_2"))
    if not labels1 or len(labels1) != len(labels2):
        raise ValueError("Missing/incomplete bond table")
    ops = list(block.find_values("_symmetry_equiv_pos_as_xyz")) or list(block.find_values("_space_group_symop_operation_xyz"))
    op_ids = list(block.find_values("_symmetry_equiv_pos_site_id")) or list(block.find_values("_space_group_symop_id"))
    if not ops or len(ops) != len(op_ids):
        raise ValueError("Missing explicit symmetry-operation IDs")
    # Walk the inputs together. Strict pairing catches different lengths instead of silently dropping
    # trailing entries.
    operations = {key: gemmi.Op(gemmi.cif.as_string(op)) for key, op in zip(op_ids, ops, strict=True)}
    for end in (1, 2):
        codes = list(block.find_values(f"_geom_bond_site_symmetry_{end}"))
        if len(codes) != len(labels1):
            raise ValueError("Missing bond symmetry column")
        for code in codes:
            if code == ".":
                continue
            if "_" not in code:
                raise ValueError("Unknown bond symmetry")
            operator, shift = code.split("_", 1)
            if shift != "555" or operator not in operations or operations[operator] != gemmi.Op("x,y,z"):
                raise ValueError("Nonidentity bond symmetry requires separate reconstruction")
    for a, b in zip(labels1, labels2, strict=True):
        if a not in graph or b not in graph or a == b:
            raise ValueError("Invalid bond endpoint")
        graph.add_edge(a, b)
    payload = {"cell": list(small.cell.parameters),
               "nodes": sorted((key, value) for key, value in graph.nodes(data=True)),
               "edges": sorted(tuple(sorted(edge)) for edge in graph.edges)}
    return graph, object_sha256(payload)


def matching_component(graph, expected_z):
    expected = Counter(expected_z.tolist())
    candidates = []
    metals = {C.SYMBOL_TO_Z[s] for s in C.TRANSITION_METALS}
    for component in nx.connected_components(graph):
        keys = sorted(component)
        z = np.array([graph.nodes[key]["z"] for key in keys])
        if Counter(z.tolist()) == expected and sum(int(v) in metals for v in z) == 1:
            candidates.append((keys, z, np.array([graph.nodes[key]["pos"] for key in keys])))
    if len(candidates) != 1:
        raise ValueError(f"Expected one composition-matched molecular component; found {len(candidates)}")
    keys, z, pos = candidates[0]
    distances = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    if np.min(distances[np.triu_indices(len(z), 1)]) < .35:
        raise ValueError("Overlapping atom sites")
    return keys, z, pos


def prepare(inventory, table, dft_dir, out):
    out = revision_output(out)
    if out.exists():
        raise RuntimeError("Refusing to overwrite CIF extraction")
    (out / "xyz").mkdir(parents=True)
    targets = pd.read_parquet(table, columns=["id", "charge"]).set_index("id", verify_integrity=True)
    records = []
    symbols = {v: k for k, v in C.SYMBOL_TO_Z.items()}
    for i, row in enumerate(pd.read_csv(inventory).itertuples(index=False)):
        result = {"id": row.id, "status": "unavailable"}
        try:
            if not row.n_matching_files:
                raise ValueError("CIF absent")
            paths, hashes = json.loads(row.paths), json.loads(row.sha256)
            graphs, fingerprints = [], []
            for path, expected_sha in zip(paths, hashes, strict=True):
                # Compare the file contents with the recorded fingerprint before relying on this
                # input.
                if sha256_file(Path(path)) != expected_sha:
                    raise ValueError("CIF changed since inventory")
                g, fingerprint = read_structure(Path(path), row.id)
                graphs.append(g)
                fingerprints.append(fingerprint)
            if len(set(fingerprints)) != 1:
                raise ValueError("CIF copies have different structural content")
            dz, _ = parse_xyz(dft_dir / f"{row.id}.xyz")
            labels, z, pos = matching_component(graphs[0], dz)
            charge = int(targets.loc[row.id, "charge"])
            xyz = out / "xyz" / f"{row.id}.xyz"
            lines = [str(len(z)), f"CSD_code = {row.id} | q = {charge} | geometry = CSD_CIF_export_unrelaxed"]
            lines += [f"{symbols[int(zi)]} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for zi, p in zip(z, pos, strict=True)]
            xyz.write_text("\n".join(lines) + "\n")
            result.update(status="extracted", cif_path=paths[0], cif_sha256=hashes[0],
                          structural_sha256=fingerprints[0], xyz_sha256=sha256_file(xyz),
                          dft_sha256=sha256_file(dft_dir / f"{row.id}.xyz"),
                          n_atoms=len(z), atom_labels=json.dumps(labels), charge=charge,
                          formal_charge_source="tmQMg, not independently inferred from CIF",
                          equivalent_source_copies=len(paths))
        except Exception as exc:
            result.update(status="excluded", reason=str(exc))
        records.append(result)
        if (i + 1) % 10000 == 0:
            print(f"CIF extraction {i + 1}: {sum(r['status'] == 'extracted' for r in records)} complete", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(out / "extraction.csv", index=False)
    summary = {"n_requested": len(frame), "n_extracted": int((frame.status == "extracted").sum()),
               "exclusion_counts": frame.loc[frame.status == "excluded", "reason"].value_counts().to_dict(),
               "inventory_sha256": sha256_file(inventory), "extraction_sha256": sha256_file(out / "extraction.csv"),
               "geometry_definition": "Cartesian conversion of unrelaxed CSD-export coordinates; unique composition-matched bonded component, including supplied H atoms. No hydrogen generation, geometric alignment, relaxation or DFT coordinates inserted.",
               "caveats": ["CSD exports may contain CCDC-curated or normalized coordinates; not necessarily raw refinement coordinates", "Elemental composition and CSD ID do not independently validate formal oxidation state or bonding", "CSD-derived coordinates must not be redistributed without checking the applicable CSD license"],
               "prediction_results_used": False}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("inventory", "table", "dft-dir", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    a = parser.parse_args()
    prepare(a.inventory, a.table, a.dft_dir, a.out)
