"""Explicit ground-state scalar controls with development-only target access."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score

from revision.evaluation import finite_json
from revision.geometry_inputs import revision_output
from revision.predict_geometry import load_development
from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file, object_sha256

GROUND_SCALARS = (
    "charge", "molecular_mass", "n_atoms", "n_electrons", "tzvp_lumo_energy", "tzvp_homo_energy",
    "tzvp_homo_lumo_gap", "homo_lumo_gap_delta", "tzvp_electronic_energy", "electronic_energy_delta",
    "tzvp_dispersion_energy", "dispersion_energy_delta", "enthalpy_energy", "enthalpy_energy_correction",
    "gibbs_energy", "gibbs_energy_correction", "zpe_correction", "heat_capacity", "entropy",
    "tzvp_dipole_moment", "dipole_moment_delta", "polarisability", "lowest_vibrational_frequency",
    "highest_vibrational_frequency")


def feature_frame(parent, tier):
    if tier not in ("nine", "nine_metal", "all_gs_metal"):
        raise ValueError(tier)
    names = list(GROUND_SCALARS if tier == "all_gs_metal" else C.PARENT_DESCRIPTOR_COLS)
    features = parent[names].apply(pd.to_numeric, errors="raise").astype(np.float32).copy()
    if not parent.metal_center.isin(C.TRANSITION_METALS).all():
        raise ValueError("Unknown metal identity")
    if tier != "nine":
        for metal in C.TRANSITION_METALS:
            features[f"metal_{metal}"] = (parent.metal_center == metal).astype(np.float32)
    if np.isinf(features.to_numpy()).any():
        raise ValueError("Infinite descriptor")
    return features


def target_arrays(table, family):
    by_env, masks = [], []
    for solvent in C.SOLVENTS:
        if family in ("energy", "logf"):
            names = [f"E_{i}_{solvent}_eV" if family == "energy" else f"logf_{i}_{solvent}" for i in range(1, 31)]
            y = table[names].to_numpy(float)
            mask = np.isfinite(y)
        elif family == "band":
            y = table[[f"mask_peak_{r}_{solvent}" for r in C.REGIONS]].to_numpy(float)
            mask = np.ones(y.shape, bool)
        elif family.startswith("peak_"):
            prefix = {"peak_energy": "E_max", "peak_logf": "f_max", "peak_logwidth": "sigma"}[family]
            suffix = "_eV" if family == "peak_energy" else ""
            y = table[[f"{prefix}_{r}_{solvent}{suffix}" for r in C.REGIONS]].to_numpy(float)
            if family != "peak_energy":
                # Work with log(1 + x), which maps a zero to zero and compresses large values.
                y = np.log1p(y)
            mask = table[[f"mask_peak_{r}_{solvent}" for r in C.REGIONS]].to_numpy(bool) & np.isfinite(y)
        elif family == "ct":
            mapping = {name: i for i, name in enumerate(C.CT_CLASSES)}
            y = table[f"transition_nature_vis_{solvent}"].map(mapping).to_numpy(float)[:, None]
            mask = table[f"mask_ct_{solvent}"].to_numpy(bool)[:, None] & np.isfinite(y)
        elif family == "nto":
            y = table[[f"M_frac_{k}_{solvent}" for k in ("occ", "virt")]].to_numpy(float)
            mask = table[f"mask_nto_{solvent}"].to_numpy(bool)[:, None] & np.isfinite(y)
        else:
            raise ValueError(family)
        by_env.append(y)
        masks.append(mask)
    return np.stack(by_env, axis=1), np.stack(masks, axis=1)


def shared_inputs(x, y, mask, column):
    """Keep each molecule's gas/acetone rows adjacent with the matching flag."""
    features = np.column_stack([np.repeat(x, 2, axis=0), np.tile([0., 1.], len(x))])
    return features, y[:, :, column].reshape(-1), mask[:, :, column].reshape(-1)


def selection_score(y, mask, prediction, family):
    if family in ("ct", "band"):
        selected = prediction.argmax(-1) if family == "ct" else (prediction[..., 1] >= 0.5).astype(int)
        classes = np.arange(4 if family == "ct" else 2)
        per_output = [float(f1_score(y[:, :, k][mask[:, :, k]], selected[:, :, k][mask[:, :, k]],
                                    labels=classes, average="macro" if family == "ct" else "binary",
                                    zero_division=0)) for k in range(y.shape[-1])]
        return -float(np.mean(per_output)), per_output, "negative_macro_f1" if family == "ct" else "negative_mean_regional_f1"
    absolute = np.where(mask, np.abs(prediction - y), np.nan)
    per_output = np.nanmean(absolute, axis=(0, 1)).tolist()
    return float(np.nanmean(absolute)), per_output, "pooled_valid_label_mae"


def main(args):
    root = Path(getattr(args, "project_root", C.REPO_ROOT)).resolve()
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev":
        raise ValueError("Descriptor experiment root must be V3_After_Rev")
    out = revision_output(args.out, root=root)
    if out.exists():
        raise RuntimeError("Refusing to overwrite a descriptor run")
    richer = bool(getattr(args, "richer_features", False))
    protocol_path = root / ("revision/protocol_richer_descriptors.json" if richer else "revision/protocol_descriptors.json")
    if richer:
        from revision.richer_descriptors import load_protocol, load_features
        protocol = load_protocol(root)
    else:
        protocol = json.loads(protocol_path.read_text())
    if args.seed not in protocol["final_seeds"] or args.mode not in protocol["solvent_modes"]:
        raise ValueError("Unspecified seed/solvent mode")
    setting = dict(next(p for p in protocol["settings"] if p["name"] == args.setting))
    setting.pop("name")
    table, splits = load_development(root)
    parent = pd.read_csv(args.parent, usecols=["id", "metal_center", *GROUND_SCALARS]).set_index("id", verify_integrity=True)
    parent = parent.loc[table.index]
    if not np.array_equal(parent.charge.to_numpy(), table.charge.to_numpy()):
        raise ValueError("Parent/development charge mismatch")
    if richer:
        features, feature_provenance, _ = load_features(root, args.parent, parent, table.index, args.tier, protocol)
    else:
        features, feature_provenance = feature_frame(parent, args.tier), None
    if args.family not in protocol["families"]:
        raise ValueError("Unspecified target family")
    train_ids, val_ids = splits["train"], splits["val"]
    if args.smoke:
        if not args.smoke_full_data:
            train_ids, val_ids = train_ids[:512], val_ids[:128]
        setting.update(n_estimators=3, early_stopping_rounds=None)
    xtrain, xval = features.loc[train_ids].to_numpy(), features.loc[val_ids].to_numpy()
    ytrain, mtrain = target_arrays(table.loc[train_ids], args.family)
    yval, mval = target_arrays(table.loc[val_ids], args.family)
    out.mkdir(parents=True)
    classification = args.family in ("ct", "band")
    nclasses = 4 if args.family == "ct" else 2
    prediction = np.empty((*yval.shape, nclasses)) if classification else np.empty(yval.shape)
    logs = []
    start = time.monotonic()
    for column in range(ytrain.shape[-1]):
        for solvent_index in ([None] if args.mode == "shared_flag" else range(2)):
            if solvent_index is None:
                xt, yt, mt = shared_inputs(xtrain, ytrain, mtrain, column)
                xv, yv, mv = shared_inputs(xval, yval, mval, column)
            else:
                xt, xv = xtrain, xval
                yt, yv = ytrain[:, solvent_index, column], yval[:, solvent_index, column]
                mt, mv = mtrain[:, solvent_index, column], mval[:, solvent_index, column]
            if not mt.any() or not mv.any():
                raise RuntimeError(f"No eligible training/validation labels: {args.family}/{column}/{solvent_index}")
            params = dict(setting, random_state=args.seed, n_jobs=args.threads, tree_method="hist")
            if classification:
                classes = np.unique(yt[mt]).astype(int)
                if not np.array_equal(classes, np.arange(nclasses)):
                    raise RuntimeError("Missing training class: requires an explicitly specified constant-class control")
                params.update(objective="multi:softprob" if nclasses == 4 else "binary:logistic", eval_metric="mlogloss" if nclasses == 4 else "logloss")
                model = xgb.XGBClassifier(**params)
            else:
                model = xgb.XGBRegressor(objective="reg:squarederror", eval_metric="mae", **params)
            model.fit(xt[mt], yt[mt], eval_set=[(xv[mv], yv[mv])], verbose=False)
            raw = model.predict_proba(xv) if classification else model.predict(xv)
            p = raw.copy()
            if args.family in ("logf", "peak_logf", "peak_logwidth"):
                p = np.maximum(p, 0)
            elif args.family == "nto":
                p = np.clip(p, 0, 1)
            name = f"output_{column + 1}_{'shared' if solvent_index is None else C.SOLVENTS[solvent_index]}"
            model.save_model(out / f"{name}.ubj")
            if solvent_index is None:
                prediction[:, :, column] = p.reshape((len(xval), 2, nclasses) if classification else (len(xval), 2))
            else:
                prediction[:, solvent_index, column] = p
            logs.append({"output": name, "n_train": int(mt.sum()), "n_validation": int(mv.sum()),
                         "train_class_counts": np.bincount(yt[mt].astype(int), minlength=nclasses).tolist() if classification else None,
                         "validation_class_counts": np.bincount(yv[mv].astype(int), minlength=nclasses).tolist() if classification else None,
                         "best_iteration": int(model.best_iteration) if setting["early_stopping_rounds"] else setting["n_estimators"] - 1,
                         "unclipped_min": float(raw.min()), "unclipped_max": float(raw.max()), "n_clipped": int(np.sum(raw != p)),
                         "model_sha256": sha256_file(out / f"{name}.ubj")})
            print(f"{args.tier}/{args.mode}/{args.family}: {name} complete", flush=True)
    if not np.isfinite(prediction).all():
        raise RuntimeError("Nonfinite predictions")
    score, per_output, metric_name = selection_score(yval, mval, prediction, args.family)
    np.savez_compressed(out / "validation_predictions.npz", molecule_ids=np.array(val_ids), prediction=prediction, target=yval, mask=mval)
    record = {"status": "complete", "scope": "development_only", "test_data_used": False, "smoke": args.smoke,
              "tier": args.tier, "family": args.family, "solvent_mode": args.mode, "seed": args.seed,
              "setting": args.setting, "parameters": setting,
              "molecular_feature_names": features.columns.tolist(),
              "feature_names": features.columns.tolist() + (["solvent_flag"] if args.mode == "shared_flag" else []),
              "n_features": features.shape[1] + (args.mode == "shared_flag"), "feature_array_sha256": object_sha256({"ids": list(features.index), "values_hash": hashlib.sha256(features.to_numpy().tobytes()).hexdigest()}),
              "train_ids_sha256": object_sha256(train_ids), "validation_ids_sha256": object_sha256(val_ids),
              "development_fingerprint_sha256": sha256_file(root / "outputs/phase1/data_fingerprint.json"),
              "selection_metric": metric_name, "selection_score": score, "per_output_metric": per_output,
              "fits": logs, "elapsed_seconds": time.monotonic() - start, "xgboost_version": xgb.__version__,
              "protocol_sha256": sha256_file(protocol_path), "source_parent_sha256": sha256_file(args.parent),
              "script_sha256": sha256_file(Path(__file__)), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "prediction_sha256": sha256_file(out / "validation_predictions.npz")}
    if richer:
        record["feature_provenance"] = feature_provenance
    (out / "report.json").write_text(json.dumps(finite_json(record), indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--tier", choices=["nine", "nine_metal", "all_gs_metal"], required=True)
    p.add_argument("--family", choices=["energy", "logf", "band", "peak_energy", "peak_logf", "peak_logwidth", "ct", "nto"], required=True)
    p.add_argument("--mode", choices=["separate", "shared_flag"], required=True)
    p.add_argument("--setting", default="original_fixed")
    p.add_argument("--seed", type=int, default=2737188456)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--smoke-full-data", action="store_true", help="Use all development IDs for a 3-tree smoke fit, retaining rare labels")
    p.add_argument("--out", type=Path, required=True)
    main(p.parse_args())
