"""Recover measured epoch-loop costs without claiming end-to-end speedups."""

import json
import math
from pathlib import Path
from statistics import median

from tmqmg_es.provenance import sha256_file


def timing(report):
    history = report["history"]
    if not history or [r["epoch"] for r in history] != list(range(len(history))):
        raise ValueError("Missing, duplicated or resumed epoch history")
    # Use the recorded duration of each epoch, including epochs trained after the best checkpoint.
    times = [r["seconds"] for r in history]
    if any(type(t) not in (int,float) or not math.isfinite(t) or t <= 0 for t in times):
        raise ValueError("Invalid recorded duration")
    best = report["best_epoch"]
    if type(best) is not int or not 0 <= best < len(history):
        raise ValueError("Best epoch outside recorded history")
    return dict(epochs_completed=len(history),best_epoch=best,
                recorded_epoch_seconds=sum(times),recorded_seconds_through_best=sum(times[:best+1]),
                median_epoch_seconds=median(times),recorded_hours=sum(times)/3600,
                rounding_error_bound_seconds=len(times)*0.05)


def run(root):
    rows=[];evidence={}
    comparison=json.loads((root/'revision/protocol_xtb_training_comparison.json').read_text())
    # Account for fitting from scratch and fine-tuning separately because the two procedures can stop at different epochs.
    for condition in ("scratch","fine_tune"):
        path=f"revision/protocol_xtb_ensemble_{condition}.json"
        digest=sha256_file(root/path)
        if comparison["input_sha256"][path]!=digest:raise ValueError("Changed frozen ensemble")
        evidence[path]=digest
        ensemble=json.loads((root/path).read_text())
        if len(ensemble["members"])!=5 or [m["seed"] for m in ensemble["members"]]!=ensemble["fixed_seeds"]:
            raise ValueError("Missing fixed seeds")
        for member in ensemble["members"]:
            report_path=member["run_directory"]+"/report.json"
            digest=sha256_file(root/report_path)
            if digest!=member["artifact_sha256"]["report.json"]:raise ValueError("Changed report")
            evidence[report_path]=digest
            report=json.loads((root/report_path).read_text())
            measured=timing(report)
            if measured["epochs_completed"]!=member["epochs_completed"] or not math.isclose(measured["recorded_epoch_seconds"],member["training_epoch_seconds"],abs_tol=1e-6):
                raise ValueError("Independent timing disagrees with frozen receipt")
            rows.append(dict(condition=condition,seed=member["seed"],**measured,
                             gpu=member["runtime"]["torch"]["gpu"],
                             report=report_path,pretraining_required=condition=="fine_tune"))
    totals={c:dict(ensemble_recorded_hours=sum(r["recorded_hours"] for r in rows if r["condition"]==c),
                   member_hours=[r["recorded_hours"] for r in rows if r["condition"]==c]) for c in ("scratch","fine_tune")}
    return dict(status="passed_independent_training_timing_audit",rows=rows,totals=totals,evidence_sha256=evidence,
                definition="Sum of rounded report.history.seconds: training epoch plus validation before checkpoint I/O; not total job or GPU utilization time.",
                omitted_costs=["Geometry optimization and source generation", "Input/cache preprocessing", "Checkpoint I/O and final evaluation outside epoch timer", "Queue time", "Original DFT-input pretraining for fine-tuned members"],
                inference_speedup_demonstrated=False,end_to_end_screening_speedup_demonstrated=False,
                cautions="Different learning rates and stopping epochs confound comparisons. A prefix ending at the selected checkpoint is retrospective, not a prospective stopping cost. Failure/attempt overhead is not included in these ten successful-run totals.")


if __name__=="__main__":
    from tmqmg_es import config as C
    result=run(C.REPO_ROOT)
    with (C.REPO_ROOT/"revision/results/xtb_training_cost_audit.json").open("x") as handle:
        json.dump(result,handle,indent=2,allow_nan=False)
