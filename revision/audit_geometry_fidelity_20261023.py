"""Model-independent geometric fidelity of substituted coordinates against the DFT reference.

Two measures per complex and coordinate source, neither of which needs atom
correspondence with the DFT file (CSD extraction does not guarantee the tmQM
atom order):

1. First coordination shell of the metal. Neighbours are heavy atoms within
   1.25 times the sum of covalent radii of the metal and the neighbour. The
   shell is summarised by its element multiset and by the sorted metal-neighbour
   distances. A source "retains" the DFT shell when the element multisets agree;
   the distance MAE is reported over the shared count.
2. Heavy-atom RMSD after optimal superposition, with the atom assignment solved
   per element by the Hungarian method and alternated with Kabsch alignment from
   principal-axis starts. This is a heuristic assignment-based RMSD, without
   a global-minimum or bound guarantee for a chemically fixed correspondence.

Hydrogens are excluded from both measures because CSD exports place them by
riding models. No excited-state target is read.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from tmqmg_es import config as C
from tmqmg_es.data.geometry import parse_xyz
from tmqmg_es.provenance import object_sha256, sha256_file

# Covalent radii exported from ase.data (ase 3.29.0) with provenance, so the
# audit runs in the frozen study environment without the MLIP stack.
RADII_PATH = C.REPO_ROOT / "revision/data/covalent_radii_ase.json"
_RADII = json.loads(RADII_PATH.read_text())["radii_angstrom"]
SYMBOLS = list(_RADII)  # index 0 -> H, so Z = index + 1
ATOMIC_NUMBERS = {s: i + 1 for i, s in enumerate(SYMBOLS)}
COVALENT_RADII = np.array([0.0] + [_RADII[s] for s in SYMBOLS])
TRANSITION_METALS = {ATOMIC_NUMBERS[s] for s in
                     "Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd La Hf Ta W Re Os Ir Pt Au Hg".split()}
SHELL_FACTOR = 1.25


def coordination_shell(z, pos):
    z = np.asarray(z); pos = np.asarray(pos, dtype=float)
    metal = [i for i, zi in enumerate(z) if int(zi) in TRANSITION_METALS]
    if len(metal) != 1:
        raise ValueError("expected exactly one metal centre")
    m = metal[0]
    heavy = [i for i in range(len(z)) if i != m and z[i] > 1]
    d = np.linalg.norm(pos[heavy] - pos[m], axis=1)
    cut = SHELL_FACTOR * (COVALENT_RADII[z[m]] + COVALENT_RADII[z[heavy]])
    inside = [(int(z[i]), float(di)) for i, di, ci in zip(heavy, d, cut) if di <= ci]
    inside.sort(key=lambda t: t[1])
    return int(z[m]), Counter(e for e, _ in inside), np.array([di for _, di in inside])


def kabsch(P, Q):
    """Rotate P onto Q (both centred); return rotated P."""
    H = P.T @ Q
    # Decompose the coordinate matrix into directions and scales for the alignment calculation.
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    return P @ R.T


def principal_axes(X):
    """Express centred coordinates in their principal frame by a proper rotation."""
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    if np.linalg.det(Vt) < 0:
        Vt = Vt.copy(); Vt[2] *= -1  # keep handedness, so no reflection enters
    return X @ Vt.T


def assignment_rmsd(zA, A, zB, B, iterations=20):
    """Heavy-atom RMSD with per-element optimal assignment alternated with Kabsch."""
    zA, zB = np.asarray(zA), np.asarray(zB)
    keep_a, keep_b = zA > 1, zB > 1
    zA, A = zA[keep_a], np.asarray(A, float)[keep_a]
    zB, B = zB[keep_b], np.asarray(B, float)[keep_b]
    if sorted(zA.tolist()) != sorted(zB.tolist()):
        raise ValueError("heavy-atom composition differs")
    A = A - A.mean(0); B = B - B.mean(0)
    best = None
    PA, PB = principal_axes(A), principal_axes(B)
    # SVD sign conventions are arbitrary, so all eight axis-sign seeds are
    # tried for the initial assignment. Only the seed is flipped; the Kabsch
    # rotation is always applied to the unflipped PA, so mirror images never
    # superpose and the result is a proper-rotation RMSD.
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                cur = PA * np.array([sx, sy, sz])
                last = None
                for _ in range(iterations):
                    perm = np.empty(len(zA), int)
                    for e in np.unique(zA):
                        ia, ib = np.where(zA == e)[0], np.where(zB == e)[0]
                        cost = np.linalg.norm(cur[ia][:, None] - PB[ib][None], axis=-1)
                        # Choose the one-to-one pairing with the smallest total cost. Choosing the
                        # nearest match separately could reuse the same atom.
                        r, c = linear_sum_assignment(cost)
                        perm[ia[r]] = ib[c]
                    cur = kabsch(PA, PB[perm])
                    rmsd = float(np.sqrt(((cur - PB[perm]) ** 2).sum(1).mean()))
                    if best is None or rmsd < best:
                        best = rmsd
                    if last is not None and rmsd >= last - 1e-9:
                        break
                    last = rmsd
    return best


def main(args):
    out = C.REPO_ROOT / args.out
    if out.exists():
        raise RuntimeError("fidelity audit already exists")
    ids = json.loads((C.REPO_ROOT / args.eligibility).read_text())["eligible_validation_ids"]
    sources, allowed = {}, {}
    for spec in args.source:
        name, folder = spec.split("=", 1)
        if "@" in folder:
            folder, eligibility = folder.split("@", 1)
            allowed[name] = set(json.loads((C.REPO_ROOT / eligibility).read_text())["eligible_validation_ids"])
        sources[name] = folder
    dft_dir = C.REPO_ROOT / args.dft_dir
    rows = []
    for mid in ids:
        zD, pD = parse_xyz(dft_dir / f"{mid}.xyz")
        mD, shellD, distD = coordination_shell(zD, pD)
        row = {"id": mid, "metal": int(mD), "dft_shell_size": int(sum(shellD.values()))}
        for name, folder in sources.items():
            path = C.REPO_ROOT / folder / f"{mid}.xyz"
            if not path.exists() or (name in allowed and mid not in allowed[name]):
                continue
            z, p = parse_xyz(path)
            m, shell, dist = coordination_shell(z, p)
            k = min(len(dist), len(distD))
            row[f"{name}_shell_size"] = int(sum(shell.values()))
            row[f"{name}_shell_retained"] = bool(shell == shellD)
            row[f"{name}_shell_distance_mae"] = float(np.abs(dist[:k] - distD[:k]).mean()) if k else float("nan")
            row[f"{name}_heavy_rmsd"] = assignment_rmsd(zD, pD, z, p)
        rows.append(row)
        if len(rows) % 500 == 0:
            print(len(rows), flush=True)
    frame = pd.DataFrame(rows).set_index("id")
    summary = {"n": int(len(frame)), "ids_sha256": object_sha256(ids), "shell_factor": SHELL_FACTOR,
               "dft_dir": args.dft_dir, "radii_sha256": sha256_file(RADII_PATH), "sources": {},
               "script_sha256": sha256_file(__file__)}
    for name in sources:
        col = f"{name}_heavy_rmsd"
        if col not in frame:
            continue
        sub = frame.dropna(subset=[col])
        retained = sub[f"{name}_shell_retained"].astype(bool)
        summary["sources"][name] = {
            "n": int(len(sub)),
            "shell_retained_fraction": float(retained.mean()),
            "shell_lost_or_gained_n": int((~retained).sum()),
            "shell_distance_mae_angstrom_median": float(sub[f"{name}_shell_distance_mae"].median()),
            "shell_distance_mae_angstrom_mean": float(sub[f"{name}_shell_distance_mae"].mean()),
            "heavy_rmsd_angstrom_median": float(sub[col].median()),
            "heavy_rmsd_angstrom_mean": float(sub[col].mean()),
            "heavy_rmsd_angstrom_p90": float(sub[col].quantile(0.9)),
            "heavy_rmsd_over_1A_n": int((sub[col] > 1.0).sum()),
        }
    table = out.with_suffix(".csv")
    frame.to_csv(table)
    summary["table_sha256"] = sha256_file(table)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["sources"], indent=1)); print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eligibility", default="revision/protocol_mlip_eligibility.json")
    parser.add_argument("--dft-dir", default="revision/data/tmQM_2024/xyz")
    parser.add_argument("--source", action="append", required=True,
                        help="name=folder[@eligibility.json], repeatable")
    parser.add_argument("--out", default="revision/results/geometry_fidelity_20261023.json")
    main(parser.parse_args())
