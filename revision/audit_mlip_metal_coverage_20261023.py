"""Metal coverage of the UFF-eligible and MLIP-eligible validation cohorts.

Reads only the saved coordinate files and the two frozen eligibility records.
Each tmQMg complex is mononuclear, so the first transition-metal symbol in a
file identifies its metal centre.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file

TRANSITION_METALS = set(
    "Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd "
    "La Hf Ta W Re Os Ir Pt Au Hg".split()
)


def metal_counts(folder, ids):
    counts, missing = Counter(), []
    # Read the elements in each coordinate file to count how many complexes represent each metal.
    for molecule in ids:
        path = Path(folder) / f"{molecule}.xyz"
        if not path.exists():
            missing.append(molecule)
            continue
        for line in path.read_text().splitlines()[2:]:
            fields = line.split()
            if fields and fields[0] in TRANSITION_METALS:
                counts[fields[0]] += 1
                break
        else:
            missing.append(molecule)
    return counts, missing


def main(args):
    out = C.REPO_ROOT / args.out
    report = {"scope": "validation_geometry_only", "test_data_used": False, "cohorts": {}}
    # Count each geometry cohort separately so losses in coverage are visible metal by metal.
    for name, eligibility, folder in (
        ("uff", "revision/protocol_uff_eligibility.json", "revision/data/uff_optimized_validation/xyz"),
        ("mlip", "revision/protocol_mlip_eligibility.json", "revision/data/mlip_relaxed_validation/xyz"),
    ):
        ids = json.loads((C.REPO_ROOT / eligibility).read_text())["eligible_validation_ids"]
        counts, missing = metal_counts(C.REPO_ROOT / folder, ids)
        report["cohorts"][name] = {
            "n_complexes": len(ids),
            "n_metals": len(counts),
            "metals": dict(sorted(counts.items())),
            "unresolved_ids": missing,
            "eligibility_sha256": sha256_file(C.REPO_ROOT / eligibility),
        }
    uff, mlip = set(report["cohorts"]["uff"]["metals"]), set(report["cohorts"]["mlip"]["metals"])
    report["metals_only_in_mlip_cohort"] = sorted(mlip - uff)
    report["metals_only_in_uff_cohort"] = sorted(uff - mlip)
    report["script_sha256"] = sha256_file(__file__)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"UFF {report['cohorts']['uff']['n_metals']} metals, "
          f"MLIP {report['cohorts']['mlip']['n_metals']} metals, "
          f"{len(report['metals_only_in_mlip_cohort'])} reachable only through the potential")
    print(f"{out}: written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="revision/results/mlip_metal_coverage_20261023.json")
    main(parser.parse_args())
