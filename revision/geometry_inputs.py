"""Strict tmQM XYZ ingestion and deterministic geometry interventions."""

import argparse
import gzip
import hashlib
import json
import re
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from tmqmg_es import config as C
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.provenance import sha256_file

COMMIT = "ece824419c9006fe66436daf233822b75533b82f"
SOURCES = [
    ("tmQM/tmQM_X1.xyz.gz", "93a288e6c1c5dc846c193ab3cfdf5ef1f74a81ed", 68010672),
    ("tmQM/tmQM_X2.xyz.gz", "855cca2b9ae5e64502d487e522690b06e54580ce", 68016824),
    ("tmQM/tmQM_X3.xyz.gz", "68c2e981357ca70060329c45378062bc5cb0c7f2", 67924252),
]


def revision_output(path, root=None):
    path = Path(path).resolve()
    root = C.REPO_ROOT if root is None else Path(root).resolve()
    # Check where the resolved path points before using it. A relative path can still lead outside
    # the expected directory.
    if not path.is_relative_to((root / "revision").resolve()):
        raise ValueError(f"Output must remain inside this V3 revision directory: {path}")
    return path


def xyz_records(stream):
    while True:
        line = stream.readline()
        if not line:
            return
        if not line.strip():
            continue
        n = int(line.strip())
        if n < 2:
            raise ValueError("Invalid molecular atom count")
        comment = stream.readline().strip()
        metadata = {}
        for item in comment.split("|"):
            if "=" in item:
                key, value = item.split("=", 1)
                metadata[key.strip()] = value.strip()
        molecule_id = metadata.get("CSD_code")
        if not molecule_id or not re.fullmatch(r"[A-Za-z0-9_-]+", molecule_id):
            raise ValueError(f"Missing/unsafe CSD ID: {comment}")
        q = float(metadata["q"])
        if not np.isfinite(q) or q != int(q):
            raise ValueError(f"Invalid charge for {molecule_id}")
        atom_lines = [stream.readline().strip() for _ in range(n)]
        fields = [line.split() for line in atom_lines]
        if any(len(row) != 4 for row in fields):
            raise ValueError(f"Truncated/invalid geometry: {molecule_id}")
        z = np.array([C.SYMBOL_TO_Z[row[0]] for row in fields], dtype=np.int64)
        pos = np.array([[float(x) for x in row[1:]] for row in fields], dtype=float)
        if not np.isfinite(pos).all():
            raise ValueError(f"Nonfinite geometry: {molecule_id}")
        text = f"{n}\n{comment}\n" + "\n".join(atom_lines) + "\n"
        yield molecule_id, q, z, pos, text


def noise_positions(pos, molecule_id, sigma, replicate, seed=20261013):
    key = f"{seed}:{molecule_id}:{replicate}".encode("ascii")
    # Start the random draws from the recorded seed so the same calculation can be repeated.
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    noise = rng.normal(size=pos.shape)
    noise -= noise.mean(axis=0)
    return (np.asarray(pos, dtype=float) + sigma * noise).astype(np.float32)


def rigid_positions(pos):
    angle = 0.731
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (np.asarray(pos, dtype=float) @ rotation + np.array([2.3, -1.7, 0.9])).astype(np.float32)


def fetch_sources(directory):
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for name, blob, size in SOURCES:
        path = directory / Path(name).name
        url = f"https://raw.githubusercontent.com/uiocompcat/tmQM/{COMMIT}/{name}"
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".part")
            print(f"Downloading {url}", flush=True)
            with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as dest:
                shutil.copyfileobj(response, dest)
            temporary.replace(path)
        digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if path.stat().st_size != size or digest.hexdigest() != blob:
            raise ValueError(f"Source integrity mismatch: {path}")
        records.append({"url": url, "file": path.name, "git_blob": blob,
                        "sha256": sha256_file(path), "bytes": size})
    (directory / "sources.json").write_text(json.dumps(records, indent=2) + "\n")
    return [directory / Path(name).name for name, _, _ in SOURCES]


def prepare(table_path, dft_dir, dest):
    dest = revision_output(dest)
    if (dest / "matching.json").exists():
        raise RuntimeError("Matching is already frozen; refusing replacement")
    sources = fetch_sources(dest / "downloads")
    # Only structure identifiers and charge are accessed, not excited-state labels.
    table = pd.read_parquet(table_path, columns=["id", "charge"]).set_index("id", verify_integrity=True)
    wanted = set(table.index)
    matched, failures, seen = [], [], set()
    xyz_dir = dest / "xyz"
    xyz_dir.mkdir(parents=True, exist_ok=True)
    metals = {C.SYMBOL_TO_Z[s] for s in C.TRANSITION_METALS}
    for source in sources:
        with gzip.open(source, "rt") as stream:
            for mol_id, charge, z, pos, xyz in xyz_records(stream):
                if mol_id not in wanted:
                    continue
                if mol_id in seen:
                    raise ValueError(f"Duplicate source ID: {mol_id}")
                seen.add(mol_id)
                reason = None
                path = dft_dir / f"{mol_id}.xyz"
                if charge != float(table.loc[mol_id, "charge"]):
                    reason = "charge_mismatch"
                elif not path.exists():
                    reason = "missing_dft_geometry"
                else:
                    dz, dp = parse_xyz(path)
                    if Counter(z.tolist()) != Counter(dz.tolist()):
                        reason = "composition_mismatch"
                    elif sum(int(v) in metals for v in z) != 1:
                        reason = "not_single_metal"
                    elif not np.isfinite(dp).all():
                        reason = "nonfinite_dft_geometry"
                if reason:
                    failures.append({"id": mol_id, "reason": reason})
                    continue
                out = xyz_dir / f"{mol_id}.xyz"
                out.write_text(xyz)
                matched.append({"id": mol_id, "n_atoms": len(z), "charge": charge,
                                "atom_element_order_equal": bool(np.array_equal(z, dz)),
                                "dft_sha256": sha256_file(path), "xtb_sha256": sha256_file(out)})
    failures.extend({"id": key, "reason": "absent_from_tmQM_2024"} for key in sorted(wanted - seen))
    pd.DataFrame(matched).sort_values("id").to_csv(dest / "matched_geometries.csv", index=False)
    pd.DataFrame(failures, columns=["id", "reason"]).sort_values("id").to_csv(dest / "unmatched_geometries.csv", index=False)
    summary = {"source_commit": COMMIT, "source_release": "tmQM_2024", "n_requested": len(wanted),
               "n_matched": len(matched), "failure_counts": dict(Counter(r["reason"] for r in failures)),
               "matching_used_excited_state_labels": False,
               "identity_limit": "CSD ID, charge and composition checked. Coordination/RMSD flags pending; matching does not prove unchanged bonding or atom correspondence.",
               "matched_table_sha256": sha256_file(dest / "matched_geometries.csv"),
               "sources_sha256": sha256_file(dest / "downloads" / "sources.json")}
    (dest / "matching.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--dft-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.table, args.dft_dir, args.out)
