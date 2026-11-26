"""Independent all-head and identity-bootstrap audit of readout comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision.audit_model_baseline_comparison import independent_checks
from revision.audit_xtb_ensemble import close
from revision.audit_xtb_training_comparison import independent_measurements, reference_intervals
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.model_baseline_comparison import BASELINE, ensemble, evaluate
from revision.readout_comparison import CONDITIONS, CONTRASTS, FILES, OUTPUT, PROTOCOL, context, load_condition
from revision.trivial_baselines import targets
from revision.xtb_training_comparison import measurements, member_records
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, runtime_manifest, sha256_file


def main(args, *, protocol_path=PROTOCOL, output=OUTPUT, conditions=CONDITIONS, contrast_pairs=CONTRASTS, condition_loader=load_condition, member_summary=member_records):
    root = args.project_root.resolve()
    protocol, parent, bp, table, split, groups = context(root, protocol_path=protocol_path, conditions=conditions, contrast_pairs=contrast_pairs)
    folder = root / output
    out = folder / ("native_audit.json" if args.native else "local_audit.json")
    source = sha256_file(C.REPO_ROOT / "source_manifest.json")
    verify_snapshot(root, C.REPO_ROOT.name, source)
    if out.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError("New audit and clean frozen execution required")
    record = json.loads((folder / "manifest.json").read_text())
    expected = {"status": "computed_pending_independent_audit", "scope": "saved_validation_only",
                "test_data_used": False, "held_domain_targets_used": False, "new_model_inference": False,
                "source_manifest_sha256": source, "protocol_sha256": sha256_file(root / protocol_path),
                "ids_sha256": bp["ids_sha256"], "input_sha256": protocol["input_sha256"]}
    if (any(record.get(k) != v for k, v in expected.items()) or record["runtime"]["git_dirty"]
            or record["runtime"]["git_commit"] != git_commit(C.REPO_ROOT)
            or set(record["outputs_sha256"]) != FILES):
        raise ValueError("Changed calculation provenance")
    for name, digest in record["outputs_sha256"].items():
        if sha256_file(folder / name) != digest:
            raise ValueError("Changed comparison output")
    if not args.native:
        native = json.loads((folder / "native_audit.json").read_text())
        if native["status"] != "passed" or native["manifest_sha256"] != sha256_file(folder / "manifest.json"):
            raise ValueError("Passed native audit required")
    validation = targets(table.loc[split["val"]], bp["families"])
    fitted = json.loads((root / BASELINE / "fitted_constants.json").read_text())
    reports, paired, members = (json.loads((folder / f).read_text()) for f in ("metrics.json", "paired.json", "members.json"))
    if set(reports) != set(conditions) or set(members) != set(conditions):
        raise ValueError("Missing condition")
    measured = {}
    with np.load(folder / "per_complex_spectrum_scores.npz", allow_pickle=False) as saved:
        if saved["molecule_ids"].tolist() != split["val"]:
            raise ValueError("Wrong validation ID order")
        keys = {"molecule_ids"}
        for name in conditions:
            arrays, manifest = condition_loader(root, name, parent, table, split)
            prediction = ensemble(arrays)
            report, spectral = evaluate(validation, prediction, fitted, groups, protocol["bootstrap"])
            close(reports[name], report)
            close(members[name], {"architecture": manifest["architecture"],
                  "members": member_summary(arrays, validation, parent["seeds"], manifest)})
            for i, member in enumerate(members[name]["members"]):
                for s, solvent in enumerate(C.SOLVENTS):
                    actual = [np.abs(arrays["energy_prediction"][i, :, s, j] - validation["energy"][0][:, s, j]).mean() for j in range(30)]
                    close(member["energy"][solvent]["mae_by_state_eV"], actual)
            for k, v in spectral.items():
                keys.add(f"{name}__{k}")
                np.testing.assert_allclose(saved[f"{name}__{k}"], v, rtol=1e-12, atol=1e-12)
            independent_checks(validation, prediction, fitted, report, spectral)
            measured[name] = {}
            for s, solvent in enumerate(C.SOLVENTS):
                measured[name][solvent] = independent_measurements(validation, prediction, spectral, s)
                other = measurements(validation, prediction, spectral, s)
                if other.keys() != measured[name][solvent].keys():
                    raise ValueError("Missing paired measurement")
                for k in other:
                    np.testing.assert_allclose(other[k], measured[name][solvent][k], rtol=1e-12, atol=1e-12, equal_nan=True)
            print("Audited all heads/spectra " + name, flush=True)
        if keys != set(saved.files):
            raise ValueError("Wrong spectral-score keys")
    if set(paired) != {a + "_minus_" + b for a, b in contrast_pairs}:
        raise ValueError("Missing contrast")
    for a, b in contrast_pairs:
        name = a + "_minus_" + b
        if set(paired[name]) != set(C.SOLVENTS):
            raise ValueError("Missing solvent contrast")
        for solvent in C.SOLVENTS:
            delta = {k: measured[a][solvent][k] - measured[b][solvent][k] for k in measured[a][solvent]}
            close(paired[name][solvent], reference_intervals(delta, groups, protocol["bootstrap"]))
        print("Audited paired contrast " + name, flush=True)
    receipt = {"status": "passed", "scope": "saved_validation_only", "new_model_inference": False,
               "test_data_used": False, "held_domain_targets_used": False,
               "manifest_sha256": sha256_file(folder / "manifest.json"), "source_manifest_sha256": source,
               "protocol_sha256": sha256_file(root / protocol_path), "outputs_sha256": record["outputs_sha256"],
               "n_validation_molecules": len(split["val"]), "states": 30,
               "checks": f"{len(conditions)} fixed five-seed ensembles; canonical labels/masks; independent sklearn all-head regression/classification, state-loop spectra, molecule error/gating and identity-group bootstrap for all {len(contrast_pairs)} contrasts. Full metric replay1e-12.",
               "runtime": runtime_manifest(C.REPO_ROOT)}
    out.write_text(json.dumps(finite_json(receipt), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--native", action="store_true")
    main(parser.parse_args())
