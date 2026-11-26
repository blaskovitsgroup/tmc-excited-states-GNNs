"""Paired identity-group contrasts between the MLIP input and the other sources.

Point MAEs alone cannot establish that one coordinate source beats another,
because the per-source confidence intervals are not independent. This computes
the molecule-level paired difference directly, with the frozen bootstrap used
elsewhere in the revision. Consumes only saved validation predictions and the
original DFT-geometry targets; no inference, fitting or calibration.
"""

import argparse
import json

import numpy as np
import pandas as pd

from revision.analyze_mlip_geometry_20261023 import SOURCES, covers, load
from revision.audit_geometry import paired_group_interval
from revision.evaluation import finite_json
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file


def state_energy_mae(arrays):
    """Per-molecule, per-solvent mean absolute error over the 30 states."""
    # Average the ensemble predictions first. Scoring each member separately would answer how well a typical model performs.
    prediction = arrays["energy_prediction"].astype(float).mean(0)
    target = arrays["energy_target"].astype(float)
    return np.abs(prediction - target).mean(-1)


def main(args):
    out = C.REPO_ROOT / args.out
    if out.exists():
        raise RuntimeError("MLIP contrast analysis already exists")
    eligibility = json.loads((C.REPO_ROOT / args.eligibility).read_text())
    if eligibility["test_targets_read"] or eligibility["prediction_errors_used_for_selection"]:
        raise ValueError("Invalid MLIP eligibility scope")
    identities = pd.read_csv(C.REPO_ROOT / "outputs/phase1/splits/identity_groups.csv").set_index("id", verify_integrity=True)
    # Keep a separate list of molecules for each comparison so competing geometry sources are scored on the same cases.
    cohorts = {"paired_five_source": ("paired_856", eligibility["paired_uff_cohort_ids"]),
               "mlip_extended": ("extended_csd_eligible", eligibility["eligible_validation_ids"])}
    report = {
        "scope": "Saved validation predictions only; unchanged original DFT-geometry targets",
        "quantity": "Molecule-level 30-state energy MAE difference, MLIP minus the named source",
        "sign_convention": "Negative favours the MLIP input",
        "bootstrap": {"seed": 20261013, "resamples": 2000, "unit": "identity group"},
        "mlip_eligibility_sha256": sha256_file(C.REPO_ROOT / args.eligibility),
        "mlip_results_directory": args.mlip_results,
        "contrasts": {},
        "script_sha256": sha256_file(__file__),
    }
    for report_key, (cohort, ids) in cohorts.items():
        report["contrasts"][report_key] = {"n": len(ids), "ids_sha256": object_sha256(list(ids)), "models": {}}
        groups = identities.loc[ids, "identity_group"].to_numpy()
        for model in ("painn_3d", "schnet_3d"):
            paths = {name: C.REPO_ROOT / template.format(model=model, cohort=cohort, mlip_results=args.mlip_results)
                     for name, template in SOURCES.items()}
            available = {name: path for name, path in paths.items() if path.exists() and covers(path, ids)}
            if "mlip" not in available:
                raise ValueError(f"MLIP predictions do not cover the {report_key} cohort for {model}")
            reference = state_energy_mae(load(available["mlip"], ids))
            entry = {}
            for name, path in available.items():
                if name == "mlip":
                    continue
                other = state_energy_mae(load(path, ids))
                entry[name] = {solvent: paired_group_interval(reference[:, s] - other[:, s], groups)
                               for s, solvent in enumerate(C.SOLVENTS)}
            report["contrasts"][report_key]["models"][model] = entry
            print(f"{report_key}/{model}: MLIP contrasted with {sorted(entry)}", flush=True)
    out.write_text(json.dumps(finite_json(report), indent=2, allow_nan=False) + "\n")
    print(f"{out}: paired MLIP contrasts written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eligibility", default="revision/protocol_mlip_eligibility.json")
    parser.add_argument("--mlip-results", default="mlip_validation")
    parser.add_argument("--out", default="revision/results/mlip_contrasts_20261023.json")
    main(parser.parse_args())
