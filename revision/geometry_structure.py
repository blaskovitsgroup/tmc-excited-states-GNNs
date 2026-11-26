"""Target-free, validation-only coordinate and metal-contact diagnostics."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_inputs import write_json
from tmqmg_es import config as C
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.data.splits import _element_preserving_assignment
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file

PROTOCOL = "revision/protocol_geometry_structure.json"
OUTPUT = "revision/results/geometry_structure_validation"
METALS = {C.SYMBOL_TO_Z[s] for s in C.TRANSITION_METALS}


def validate(z, p):
    if (p.shape != (len(z), 3) or not np.isfinite(p).all()
            or sum(int(v) in METALS for v in z) != 1):
        raise ValueError("Invalid single-metal geometry")


def proper_fit(reference, query):
    a = np.asarray(reference, dtype=float) - np.mean(reference, axis=0)
    b = np.asarray(query, dtype=float) - np.mean(query, axis=0)
    # Decompose the coordinate matrix into directions and scales for the alignment calculation.
    u, _, vt = np.linalg.svd(b.T @ a)
    d = np.eye(3)
    d[2, 2] = 1 if np.linalg.det(u @ vt) > 0 else -1
    rotation = u @ d @ vt
    return float(np.sqrt(np.mean(np.sum((b @ rotation - a) ** 2, axis=1)))), rotation


def assign(z, a, w, b):
    mapping = np.empty(len(z), dtype=int)
    for element in np.unique(z):
        i, j = np.flatnonzero(z == element), np.flatnonzero(w == element)
        # Choose the one-to-one pairing with the smallest total cost. Choosing the nearest match
        # separately could reuse the same atom.
        rows, cols = linear_sum_assignment(np.sum((a[i, None] - b[j][None]) ** 2, axis=-1))
        mapping[i[rows]] = j[cols]
    return mapping


def axes(p):
    _, v = np.linalg.eigh(p.T @ p)
    v[:, -1] *= 1 if np.linalg.det(v) > 0 else -1
    return v


def heavy_alignment(z, p, w, q, iterations=50):
    validate(z, p)
    validate(w, q)
    if sorted(z.tolist()) != sorted(w.tolist()):
        raise ValueError("Composition mismatch")
    ih, jh = np.flatnonzero(z != 1), np.flatnonzero(w != 1)
    a, b = p[ih].astype(float), q[jh].astype(float)
    a -= a.mean(0)
    b -= b.mean(0)
    zz, ww = z[ih], w[jh]
    starts = [_element_preserving_assignment(zz, a, ww, b)]
    if np.array_equal(zz, ww):
        starts.append(np.arange(len(zz)))
    av, bv = axes(a), axes(b)
    for r in Rotation.create_group("O").as_matrix():
        starts.append(assign(zz, a, ww, b @ bv @ r @ av.T))
    best = None
    converged = 0
    for start in starts:
        mapping = start.copy()
        seen = set()
        for step in range(iterations):
            key = tuple(mapping.tolist())
            if key in seen:
                converged += 1
                break
            seen.add(key)
            value, rotation = proper_fit(a, b[mapping])
            if best is None or value < best[0]:
                best = (value, mapping.copy())
            mapping = assign(zz, a, ww, b @ rotation)
    return {"rmsd_angstrom": best[0], "reference_heavy_indices": ih.tolist(),
            "query_heavy_indices": jh[best[1]].tolist(), "starts": len(starts),
            "starts_reaching_repeated_assignment": converged,
            "global_optimum_proven": False, "chemical_atom_correspondence_proven": False}


def metal_distances(z, p):
    validate(z, p)
    m = next(i for i, v in enumerate(z) if int(v) in METALS)
    d = np.linalg.norm(p.astype(float) - p[m].astype(float), axis=1)
    return m, d


def contact_counts(z, p, factor):
    m, d = metal_distances(z, p)
    pt = Chem.GetPeriodicTable()
    rc = np.array([pt.GetRcovalent(int(v)) for v in z])
    selected = (d <= factor * (rc[m] + rc)) & (np.arange(len(z)) != m)
    return {str(k): int(v) for k, v in sorted(Counter(z[selected].tolist()).items())}


def radial_difference(z, p, w, q):
    m, d = metal_distances(z, p)
    n, e = metal_distances(w, q)
    diff = []
    for element in sorted(set(z) - {1, z[m]}):
        diff.extend((np.sort(e[w == element]) - np.sort(d[z == element])).tolist())
    if int(z[m]) != int(w[n]) or not diff:
        raise ValueError("No matched heavy-atom radial profile")
    delta = np.asarray(diff)
    return {"rms_angstrom": float(np.sqrt(np.mean(delta ** 2))),
            "max_absolute_angstrom": float(np.max(np.abs(delta)))}


def context(root):
    protocol = json.loads((root / PROTOCOL).read_text())
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / PROTOCOL) != sha256_file(C.REPO_ROOT / PROTOCOL):
        raise ValueError("Protocol differs from frozen source")
    for name, digest in protocol["evidence_sha256"].items():
        if sha256_file(root / name) != digest:
            raise ValueError("Changed source evidence: " + name)
    split = json.loads((root / "outputs/phase1/splits/development.json").read_text())
    ids = split["val"]
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if "test" in split or set(ids) & set(split["train"]) or object_sha256(ids) != protocol["validation_ids_sha256"]:
        raise ValueError("Validation population changed")
    xtb = pd.read_csv(root / "revision/data/tmQM_2024/matched_geometries.csv").set_index("id", verify_integrity=True)
    csd = pd.read_csv(root / "revision/data/csd_geometries/extraction.csv").set_index("id", verify_integrity=True)
    uff = json.loads((root / "revision/protocol_uff_eligibility.json").read_text())
    return protocol, ids, xtb, csd, uff


def paths(root, dft, key, source):
    source_dirs = {"xtb": "tmQM_2024", "csd": "csd_geometries", "uff": "uff_optimized_validation"}
    return dft / (key + ".xyz"), root / "revision/data" / source_dirs[source] / "xyz" / (key + ".xyz")


def cohorts(ids, xtb, csd, uff):
    accepted_uff = set(uff["eligible_validation_ids"])
    rows = []
    for source in ("xtb", "csd", "uff"):
        for key in ids:
            if source == "xtb":
                eligible, reason = key in xtb.index, "not_in_frozen_xtb_match"
            elif source == "csd":
                eligible = csd.loc[key, "status"] == "extracted"
                reason = "" if eligible else str(csd.loc[key, "reason"])
            else:
                eligible = key in accepted_uff
                reason = ("excluded_clash" if key in uff["excluded_clash_ids"] else
                          "not_converged" if key in uff["not_converged_ids"] else "not_uff_preparation_eligible")
            rows.append({"id": key, "source": source, "eligible": eligible, "reason": "" if eligible else reason})
    return rows


def distribution(values):
    a = np.asarray(values, float)
    return {"mean": float(a.mean()), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "max": float(a.max())} if len(a) else None


def summarize(rows, factors):
    out = {}
    for source in ("xtb", "csd", "uff"):
        all_rows = [r for r in rows if r["source"] == source]
        selected = [r for r in all_rows if r["eligible"]]
        out[source] = {"n_eligible": len(selected),
            "exclusion_reasons": dict(Counter(r["reason"] for r in all_rows if not r["eligible"])),
            "heavy_rmsd_angstrom": distribution([r["alignment"]["rmsd_angstrom"] for r in selected]),
            "radial_rms_angstrom": distribution([r["radial"]["rms_angstrom"] for r in selected]),
            "radial_max_absolute_angstrom": distribution([r["radial"]["max_absolute_angstrom"] for r in selected]),
            "contacts": {}}
        for factor in factors:
            pairs = [r["contacts"][str(factor)] for r in selected]
            out[source]["contacts"][str(factor)] = {
                "element_counts_changed": sum(p["reference"] != p["query"] for p in pairs),
                "total_changed": sum(sum(p["reference"].values()) != sum(p["query"].values()) for p in pairs),
                "same_total_different_elements": sum(p["reference"] != p["query"] and sum(p["reference"].values()) == sum(p["query"].values()) for p in pairs)}
    return out


def main(args):
    root, dft = args.project_root.resolve(), args.dft_dir.resolve()
    protocol, ids, xtb, csd, uff = context(root)
    source_hash = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source_hash)
    folder = root / OUTPUT
    if folder.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("Clean source and new output directory required")
    folder.mkdir(parents=True)
    start = time.monotonic()
    rows = cohorts(ids, xtb, csd, uff)
    for i, row in enumerate(rows):
        key, source = row["id"], row["source"]
        diagnostic = source == "uff" and key == protocol["excluded_uff_diagnostic_id"]
        if not row["eligible"] and not diagnostic:
            continue
        a, b = paths(root, dft, key, source)
        expected = xtb.loc[key, "xtb_sha256"] if source == "xtb" else csd.loc[key, "xyz_sha256"] if source == "csd" else uff["geometry_sha256"].get(key)
        if diagnostic:
            optimization = pd.read_csv(root / "revision/data/uff_optimized_validation/optimization.csv").set_index("id")
            expected = optimization.loc[key, "xyz_sha256"]
        if sha256_file(a) != xtb.loc[key, "dft_sha256"] or sha256_file(b) != expected:
            raise ValueError("Geometry source changed: " + key + "/" + source)
        z, p = parse_xyz(a)
        w, q = parse_xyz(b)
        row.update(dft_sha256=sha256_file(a), query_sha256=sha256_file(b),
                   diagnostic_only=diagnostic, alignment=heavy_alignment(z, p, w, q, protocol["alignment_iterations"]),
                   radial=radial_difference(z, p, w, q),
                   contacts={str(f): {"reference": contact_counts(z, p, f), "query": contact_counts(w, q, f)} for f in protocol["contact_factors"]})
        if i % 500 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)
    summary = summarize(rows, protocol["contact_factors"])
    if {k: v["n_eligible"] for k, v in summary.items()} != protocol["expected_eligible_counts"]:
        raise ValueError("Geometry cohort changed")
    write_json(folder / "records.json", rows)
    write_json(folder / "summary.json", summary)
    write_json(folder / "manifest.json", {"status": "computed_pending_independent_audit",
        "scope": protocol["scope"], "test_data_used": False, "excited_state_targets_read": False,
        "held_domain_targets_used": False, "new_model_inference": False,
        "protocol_sha256": sha256_file(root / PROTOCOL), "source_manifest_sha256": source_hash,
        "validation_ids_sha256": object_sha256(ids), "dft_dir": str(dft),
        "outputs_sha256": {name: sha256_file(folder / name) for name in ("records.json", "summary.json")},
        "elapsed_seconds": time.monotonic() - start, "runtime": runtime_manifest(C.REPO_ROOT)})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--dft-dir", type=Path, required=True)
    main(p.parse_args())
