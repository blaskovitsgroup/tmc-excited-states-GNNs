"""Final frozen evaluation entry point; requires saved human approval/readiness."""

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import torch

from revision.descriptor_baselines import target_arrays
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_baseline_scoring import baseline_comparisons, load_constants
from revision.generalization_descriptor_adapter_smoke import PLAN, PLAN_SHA, write
from revision.generalization_descriptor_predict import predict_member as tree_predict
from revision.generalization_evaluation_gate import require_authorization, scoped_file
from revision.generalization_neural_adapter_smoke import source_gate
from revision.generalization_neural_predict import member_records, predict_ensemble
from revision.generalization_outer_descriptors import load_outer_descriptors
from revision.generalization_outer_graphs import load_outer_graphs
from revision.generalization_prediction_arrays import bundle, support_from_counts
from revision.generalization_regression_metrics import cohort_groups, regression_metrics
from revision.generalization_secondary_metrics import classification_metrics, energy_uncertainty, raw_f_metrics
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, runtime_manifest, sha256_file
from tmqmg_es.train.trainer import TrainConfig, set_reproducible_seed


# Determine which outputs had examples during training. A numerical prediction for an unsupported
# target cannot automatically be interpreted as learned performance.
def training_support(fitted, shared):
    counts = {k:np.asarray(v["counts"]) for k,v in fitted["continuous"].items() if k != "raw_f"}
    counts["ct"] = np.asarray([[sum(fitted["classification"][s]["ct_counts"])] for s in C.SOLVENTS])
    counts["band"] = np.asarray([np.asarray(fitted["classification"][s]["band_counts"]).sum(-1) for s in C.SOLVENTS])
    return support_from_counts(counts, shared_solvents=shared)


# Send the same aligned outputs to the appropriate scoring routines for continuous values, classes,
# simple baselines and energy uncertainty.
def score_predictions(targets, masks, families, support, ids, fitted, groups, bootstrap, calibration):
    # Score the ensemble mean for each continuous prediction target.
    return {"continuous":{k:regression_metrics(targets[k],masks[k],families[k]["mean"],support[k])
                          for k in ("energy","logf","peak_energy","peak_logf","peak_logwidth","nto")},
            "classification":classification_metrics(targets,masks,families),
            "raw_f":raw_f_metrics(targets["logf"],masks["logf"],families["logf"]["mean"],support["logf"]),
            "baselines":baseline_comparisons(targets,masks,families,fitted,groups,bootstrap),
            "energy_uncertainty":energy_uncertainty(targets["energy"],masks["energy"],families["energy"]["members"],
                support["energy"],ids,calibration)}


# Verify the code snapshot, evaluation plan and approval before opening the requested task.
def evaluate(root, task_id, authorization_file, device):
    source = sha256_file(C.REPO_ROOT/"source_manifest.json")
    if git_is_dirty(C.REPO_ROOT): raise ValueError("Final evaluation requires clean frozen execution")
    verify_snapshot(root,C.REPO_ROOT.name,source)
    task,cohort = require_authorization(root,task_id,authorization_file,source)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root/PLAN) != PLAN_SHA: raise ValueError("Changed evaluation plan")
    plan=json.loads((root/PLAN).read_text())
    auth=json.loads(scoped_file(root,authorization_file).read_text())
    ready=json.loads(scoped_file(root,auth["readiness_file"]).read_text())
    input_file=ready["task_input_manifests"][str(task_id)]
    if input_file not in ready["evidence_sha256"]:
        raise ValueError("Task input manifest is not in approved evidence")
    out=root/f"revision/results/generalization_evaluation/task_{task_id:03d}"
    out.mkdir(parents=True,exist_ok=False)
    # Load the inputs for the chosen model type. Neural and descriptor models need different
    # representations of the same cohort.
    write(out/"started.json",dict(task_id=task_id,source_manifest_sha256=source,
        authorization_sha256=sha256_file(root/authorization_file),runtime=runtime_manifest(C.REPO_ROOT)))
    try:
        fitted=load_constants(root,task)
        support=training_support(fitted,task["kind"]=="descriptor")
        ids=cohort["ids"]
        if task["kind"]=="descriptor":
            features,available,table,_,_,input_receipt=load_outer_descriptors(root,task_id,authorization_file,source,input_file)
            predictions={}; member_records_out={}
            for family in plan["families"]:
                # Collect the frozen members' predictions, keeping their identities and seed order
                # available for the ensemble check.
                members=[]
                for index,seed in enumerate(plan["seeds"]):
                    if task["selection"]["family_members"][family][index]["seed"] != seed:
                        raise ValueError("Selected tree seed order changed")
                    value,available_output=tree_predict(root,task,family,index,features,ids)
                    np.testing.assert_array_equal(available_output,support[family])
                    members.append(value)
                predictions[family]=dict(ids=ids,seeds=plan["seeds"],prediction=np.stack(members))
            result=bundle(predictions,ids,plan["seeds"],support,"descriptor")
            available.to_parquet(out/"input_availability.parquet")
        else:
            source_gate(root,task)
            _,report,_,_=member_records(root,task,0)
            cfg=TrainConfig(**report["config"])
            graphs,table,_,_,input_receipt=load_outer_graphs(root,task_id,authorization_file,source,cfg,input_file)
            set_reproducible_seed(plan["seeds"][0])
            result,member_records_out=predict_ensemble(root,task,graphs,ids,support,torch.device(device))
        targets={};masks={}
        for family in plan["families"]:targets[family],masks[family]=target_arrays(table,family)
        families=result["families"]
        # Store prediction arrays by target family so the reported metrics can be independently
        # reconstructed.
        arrays={"molecule_ids":np.asarray(ids)}
        for family in plan["families"]:
            arrays.update({family+"_prediction":families[family]["members"],family+"_target":targets[family],
                           family+"_mask":masks[family],family+"_support":support[family]})
        np.savez_compressed(out/"predictions.npz",**arrays)
        groups=cohort_groups(root,plan,cohort)
        metrics=score_predictions(targets,masks,families,support,ids,fitted,groups,plan["bootstrap"],
                                  task["energy_uncertainty_calibration"]["epistemic_variance_scale"])
        write(out/"metrics.json",metrics)
        write(out/"input_receipt.json",input_receipt)
        hashes={p.name:sha256_file(p) for p in out.iterdir() if p.is_file()}
        # Save the result record with the input and output fingerprints. Preserve failure information
        # if the authorized evaluation does not finish.
        record=dict(status="complete_pending_independent_audit",task_id=task_id,study=task["study"],condition=task["condition"],
            cohort=task["cohort"],n=len(ids),ids_sha256=cohort["ids_sha256"],seeds=plan["seeds"],protocol_sha256=PLAN_SHA,
            source_manifest_sha256=source,authorization_sha256=sha256_file(root/authorization_file),
            readiness_sha256=auth["readiness_sha256"],input_manifest_sha256=sha256_file(root/input_file),
            output_sha256=hashes,members=member_records_out,runtime=runtime_manifest(C.REPO_ROOT),
            new_fitting=False,new_calibration=False,historical_exposure="Not a fresh confirmatory holdout")
        write(out/"run.json",record)
    except Exception:
        write(out/"failure.json",dict(traceback=traceback.format_exc(),task_id=task_id,runtime=runtime_manifest(C.REPO_ROOT)))
        raise


# Parse the task ID and execution options, then pass them to the evaluation worker.
def main():
    p=argparse.ArgumentParser();p.add_argument("--project-root",type=Path,required=True)
    p.add_argument("--task",type=int,required=True);p.add_argument("--authorization",required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=p.parse_args();root=args.project_root.resolve()
    if root != Path("/scratch/ismael/V3_After_Rev"):raise ValueError("Final evaluation runs on isolated Vulcan project only")
    evaluate(root,args.task,args.authorization,args.device)


if __name__=="__main__":main()
