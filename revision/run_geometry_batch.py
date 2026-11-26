"""Validation-only task map shared by local audits and the SLURM jobs."""

import argparse
import json
from pathlib import Path

import numpy as np

from tmqmg_es import config as C
from revision.predict_geometry import main, PREDICTION_HEADS


def task_map():
    tasks = []
    protocol = json.loads((C.REPO_ROOT / "revision/protocol_geometry.json").read_text())
    for model in protocol["models"]:
        for condition in ["dft", *protocol["negative_controls"], *protocol["geometry_conditions"][1:]]:
            reps = protocol["noise_replicates"] if condition.startswith("noise_") else [0]
            tasks.extend((model, condition, rep) for rep in reps)
    return tasks


def execute(model, condition, rep, destination, limit=None):
    main(argparse.Namespace(
        baseline_root=C.REPO_ROOT, geometry_root=C.REPO_ROOT / "revision/data/tmQM_2024",
        dft_dir=Path("/scratch/ismael/tmqmg_es_data/xyz"), model=model, condition=condition,
        replicate=rep, device="cuda", batch_size=128, limit=limit, out=destination))


def smoke():
    root = C.REPO_ROOT / "revision/results/vulcan_smoke"
    for model in ("schnet_3d", "painn_3d"):
        for condition in ("dft", "rigid", "permuted"):
            execute(model, condition, 0, root / f"{model}_{condition}", limit=32)
    audit_smoke()


def audit_smoke():
    root = C.REPO_ROOT / "revision/results/vulcan_smoke"
    precision = json.loads((C.REPO_ROOT / "revision/results/precision_control.json").read_text())
    report = {"numerical_diagnosis": "Float64 rigid-motion differences below 1e-9; float32 repeated identical GPU evaluations also vary. Auxiliary float32 tolerance 1e-4 (0.01 percentage point for probabilities); original energy reproduction tolerance unchanged.", "models": {}}
    for model in ("schnet_3d", "painn_3d"):
        assert len(precision[model]) == 5
        assert all(r["dtype_safe_readout_cpu_bitwise_equal"] for r in precision[model])
        assert max(max(r["maximum_double_precision_differences"].values()) for r in precision[model]) < 1e-9
        report["models"][model] = {}
        # Read the saved predictions for this calculation. The model need not be trained again to
        # check its scores.
        with np.load(root / f"{model}_dft/predictions.npz") as reference:
            for condition in ("rigid", "permuted"):
                differences = {}
                with np.load(root / f"{model}_{condition}/predictions.npz") as control:
                    # Check the order as well as the identities. Equal lengths alone would allow a
                    # prediction to be scored against the wrong molecule.
                    np.testing.assert_array_equal(reference["molecule_ids"], control["molecule_ids"])
                    for key in PREDICTION_HEADS:
                        atol = 1e-5 if key == "energy_prediction" else 1e-4
                        # Compare the recomputed numbers with their reference values, allowing the
                        # stated numerical tolerance.
                        np.testing.assert_allclose(reference[key], control[key], atol=atol, rtol=1e-5)
                        differences[key] = float(np.max(np.abs(reference[key] - control[key])))
                    np.testing.assert_array_equal(reference["ct_probability"].argmax(-1), control["ct_probability"].argmax(-1))
                    np.testing.assert_array_equal(reference["band_probability"] >= .5, control["band_probability"] >= .5)
                report["models"][model][condition] = differences
    if (root / "controls_passed.json").exists():
        raise RuntimeError("Smoke audit is already frozen")
    (root / "controls_passed.json").write_text(json.dumps(report, indent=2) + "\n")
    print("All-head rigid-motion and atom-order controls passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--audit-smoke", action="store_true")
    parser.add_argument("--task", type=int)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(task_map(), indent=2))
    elif args.smoke:
        smoke()
    elif args.audit_smoke:
        audit_smoke()
    else:
        if not (C.REPO_ROOT / "revision/results/vulcan_smoke/controls_passed.json").exists():
            raise RuntimeError("Vulcan controls have not passed")
        tasks = task_map()
        if args.task is None or not 0 <= args.task < len(tasks):
            raise ValueError("Invalid task number")
        model, condition, rep = tasks[args.task]
        execute(model, condition, rep, C.REPO_ROOT / "revision/results/geometry_validation" / f"{model}_{condition}_r{rep}")
