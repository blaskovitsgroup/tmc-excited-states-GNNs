"""Fit and independently audit constants using each study's inner train only."""

import argparse
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

from revision.audit_trivial_baselines import independent_spectra
from revision.audit_xtb_ensemble import close
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_descriptor_adapter_smoke import PLAN, PLAN_SHA, write
from revision.generalization_inputs import load_inner
from revision.trivial_baselines import CONTINUOUS, GRID, fit, targets
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file

OUTPUT = "revision/results/generalization_baseline_constants"


def study_tasks(plan):
    result = {}
    for task in plan["tasks"]:
        if task["study"] != "learning_1.0":
            # Check the requested molecule IDs against the recorded IDs before using positions to
            # match the rows.
            if task["study"] in result and result[task["study"]]["inner_ids_sha256"] != task["inner_ids_sha256"]:
                raise ValueError("Study training partitions disagree")
            result.setdefault(task["study"], task)
    if len(result) != 11:
        raise ValueError("Expected eleven new studies; full-data constants must be reused")
    return list(result.values())


def independent_constants(training, fitted):
    for family in CONTINUOUS:
        values, mask = training[family]
        expected = np.full(values.shape[1:], np.nan)
        for s in range(2):
            for j in range(values.shape[-1]):
                selected = values[:,s,j][mask[:,s,j]]
                if len(selected):expected[s,j] = math.fsum(map(float,selected))/len(selected)
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(np.asarray(fitted["continuous"][family]["mean"],dtype=float),expected,atol=1e-12,rtol=1e-12,equal_nan=True)
        np.testing.assert_array_equal(fitted["continuous"][family]["counts"],mask.sum(0))
    energy, emask = training["energy"]
    both = emask[:,0] & emask[:,1]
    shift = energy[:,1]-energy[:,0]
    expected = [math.fsum(map(float,shift[:,j][both[:,j]]))/both[:,j].sum() if both[:,j].any() else np.nan for j in range(30)]
    np.testing.assert_allclose(np.asarray(fitted["shift_mean"],dtype=float),expected,atol=1e-12,rtol=1e-12,equal_nan=True)
    np.testing.assert_array_equal(fitted["shift_counts"],both.sum(0))
    for s, solvent in enumerate(C.SOLVENTS):
        ct, cm = training["ct"][0][:,s,0],training["ct"][1][:,s,0]
        band, bm = training["band"][0][:,s],training["band"][1][:,s]
        if not bm.all() or np.any(cm & (band[:,1] != 1)):
            raise ValueError("Training band/CT annotation contract changed")
        conditional, joint = [0]*4,[0]*5
        bands = [[0,0] for _ in range(3)]
        missing = 0
        for i in range(len(ct)):
            for j in range(3):bands[j][int(band[i,j])] += 1
            if cm[i]:conditional[int(ct[i])] += 1
            if band[i,1] == 0:joint[4] += 1
            elif cm[i]:joint[int(ct[i])] += 1
            else:missing += 1
        def majority(counts):
            return counts.index(max(counts)) if sum(counts) else None
        expected = {"ct_majority":majority(conditional),"ct_counts":conditional,
                    "end_to_end_majority":majority(joint),"end_to_end_counts":joint,
                    "visible_without_ct":missing,"band_majority":[majority(c) for c in bands],"band_counts":bands}
        close(finite_json(fitted["classification"][solvent]),expected)
        raw, fm = training["raw_f"][0][:,s],training["raw_f"][1][:,s]
        if not fm.all():raise ValueError("Complete finite training oscillator strengths required")
        close(fitted["spectra"][solvent]["uniform_f"],math.fsum(map(float,raw.flat))/raw.size)
        complete = emask[:,s].all(-1) & fm.all(-1)
        if not complete.any():raise ValueError("No complete training spectra")
        total = np.zeros(len(GRID))
        selected = np.flatnonzero(complete)
        for start in range(0,len(selected),128):
            ix = selected[start:start+128]
            total += independent_spectra(energy[ix,s],raw[ix]).sum(0)
        np.testing.assert_allclose(fitted["spectra"][solvent]["training_average"],total/len(selected),atol=1e-12,rtol=1e-12)
        assert fitted["spectra"][solvent]["complete_training_spectra"] == int(complete.sum())
        assert fitted["spectra"][solvent]["excluded_incomplete_training_spectra"] == int((~complete).sum())
    return {"all_masked_means_scalar_fsum":True,"paired_shift_means_scalar_fsum":True,
            "all_class_counts_majorities_direct_loop":True,"all_training_spectra_independent_state_sum":True,
            "unsupported_training_outputs_preserved":True}


def context(root,index):
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or sha256_file(root/PLAN) != PLAN_SHA or git_is_dirty(C.REPO_ROOT):
        raise ValueError("Wrong root, plan or dirty execution")
    source_sha = sha256_file(C.REPO_ROOT/"source_manifest.json")
    verify_snapshot(root,C.REPO_ROOT.name,source_sha)
    plan = json.loads((root/PLAN).read_text())
    # Verify that the inputs are the same files used to define this calculation.
    for path,digest in plan["input_sha256"].items():
        if sha256_file(root/path) != digest:raise ValueError("Changed evaluation metadata: "+path)
    tasks = study_tasks(plan)
    if not 0 <= index < len(tasks):raise ValueError("Unknown baseline study index")
    task = tasks[index]
    table,split,_,preparation = load_inner(root,task["study"])
    ids_sha = {k:object_sha256(split[k]) for k in ("train","val")}
    if ids_sha != task["inner_ids_sha256"] or len(split["train"]) != task["train_n"]:
        raise ValueError("Training IDs/order/count changed")
    training = targets(table.loc[split["train"]],plan["families"])
    return task,training,split,source_sha,preparation


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--project-root",type=Path,required=True)
    parser.add_argument("--task",type=int,required=True)
    parser.add_argument("--audit-local",action="store_true")
    args=parser.parse_args();root=args.project_root.resolve()
    if not args.audit_local and root != Path("/scratch/ismael/V3_After_Rev"):
        raise ValueError("Fitting belongs in the reviewed native Slurm job")
    task,training,split,source_sha,preparation=context(root,args.task)
    out=root/OUTPUT/task["study"]
    if args.audit_local:
        record=json.loads((out/"native_audit.json").read_text())
        expected={"status":"passed_training_only_baseline_constants","study":task["study"],
                  "protocol_sha256":PLAN_SHA,"source_manifest_sha256":source_sha,
                  "inner_ids_sha256":task["inner_ids_sha256"],"train_n":task["train_n"],
                  "outer_targets_read":False,"validation_targets_used_for_fitting":False,"new_model_inference":False}
        if any(record.get(k)!=v for k,v in expected.items()) or record["runtime"]["git_dirty"]:
            raise ValueError("Native baseline identity/source/scope changed")
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(out/"fitted_constants.json") != record["fitted_constants_sha256"]:
            raise ValueError("Baseline constants changed")
        fitted=json.loads((out/"fitted_constants.json").read_text())
        checked=independent_constants(training,fitted)
        write(out/"local_audit.json",{"status":"passed_independent_local_baseline_constants","study":task["study"],
              "native_audit_sha256":sha256_file(out/"native_audit.json"),"fitted_constants_sha256":record["fitted_constants_sha256"],
              "checks":checked,"source_manifest_sha256":source_sha,"runtime":runtime_manifest(C.REPO_ROOT),
              "outer_targets_read":False,"new_model_inference":False})
    else:
        out.mkdir(parents=True,exist_ok=False)
        write(out/"started.json",{"study":task["study"],"task":args.task,"runtime":runtime_manifest(C.REPO_ROOT)})
        started=time.monotonic()
        try:
            fitted=fit(training)
            checked=independent_constants(training,fitted)
            write(out/"fitted_constants.json",finite_json(fitted))
            incomplete={solvent:[split["train"][i] for i in np.flatnonzero(~(training["energy"][1][:,s] & training["raw_f"][1][:,s]).all(-1))]
                        for s,solvent in enumerate(C.SOLVENTS)}
            write(out/"native_audit.json",{"status":"passed_training_only_baseline_constants","study":task["study"],
                  "protocol_sha256":PLAN_SHA,"source_manifest_sha256":source_sha,"runtime":runtime_manifest(C.REPO_ROOT),
                  "inner_ids_sha256":task["inner_ids_sha256"],"train_n":len(split["train"]),
                  "preparation_files_sha256":preparation["files_sha256"],"checks":checked,
                  "incomplete_training_spectrum_ids":incomplete,"elapsed_seconds":time.monotonic()-started,
                  "fitted_constants_sha256":sha256_file(out/"fitted_constants.json"),
                  "outer_targets_read":False,"validation_targets_used_for_fitting":False,"new_model_inference":False,
                  "limits":"Training constants only; no validation/test scoring, tuning, calibration or surrogate refitting."})
        except Exception:
            write(out/"failure.json",{"traceback":traceback.format_exc(),"runtime":runtime_manifest(C.REPO_ROOT)})
            raise
    print(task["study"],"passed",flush=True)


if __name__ == "__main__":
    main()
