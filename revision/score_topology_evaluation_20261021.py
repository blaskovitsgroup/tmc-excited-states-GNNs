"""Score audited topology predictions on unchanged reference masks and cohort."""
import json
from pathlib import Path
import numpy as np
from revision.generalization_prediction_arrays import validate_family
from revision.generalization_regression_metrics import regression_metrics, cohort_groups, primary_contrasts
from revision.generalization_secondary_metrics import (classification_metrics, raw_f_metrics,
    solvent_shift_metrics, energy_uncertainty, spectrum_metrics)
from tmqmg_es.provenance import sha256_file, object_sha256


# Load the ordered evaluation IDs and verify the plan, scoring code and reference prediction file.
def main():
    root=Path(__file__).resolve().parents[1]
    pp=root/'revision/protocol_topology_inference_20261021.json'
    # Read the fixed molecule IDs before scoring.
    plan=json.loads(pp.read_text()); ids=plan['ids']
    readiness=json.loads((root/'revision/topology_evaluation_readiness_20261021.json').read_text())
    for rel,h in readiness['scoring_sha256'].items(): assert sha256_file(root/rel)==h,rel
    assert readiness['protocol_sha256']==sha256_file(pp)
    anchor=root/'revision/results/generalization_evaluation/task_066'
    run=json.loads((anchor/'run.json').read_text())
    assert sha256_file(anchor/'predictions.npz')==run['output_sha256']['predictions.npz']
    targets={}; masks={}
    with np.load(anchor/'predictions.npz',allow_pickle=False) as raw:
        # Look up the row for each requested molecule, then take both its reference values and its
        # label masks in the same order.
        index={m:i for i,m in enumerate(raw['molecule_ids'].tolist())}
        positions=[index[m] for m in ids]
        for family in plan['support']:
            targets[family]=raw[family+'_target'][positions]
            masks[family]=raw[family+'_mask'][positions]
    models={}; metrics={}
    for condition in plan['conditions']:
        # For each graph condition, check the saved evaluation and independent audit, and identify
        # the prescribed ensemble seeds.
        folder=root/f'revision/results/topology_outer_evaluation_20261021/{condition}'
        record=json.loads((folder/'run.json').read_text())
        independent=json.loads((folder/'independent_audit.json').read_text())
        assert independent['status']=='passed_all_member_prediction_audit'
        assert independent['run_sha256']==sha256_file(folder/'run.json')
        assert record['protocol_sha256']==sha256_file(pp) and record['ids']==ids
        ensemble=json.loads((root/plan['ensembles'][condition]['path']).read_text())
        assert [m['seed'] for m in record['members']]==ensemble['fixed_seeds']
        values={k:[] for k in plan['support']}
        # Read the member arrays and verify their fingerprints and molecule order before stacking
        # them into an ensemble.
        for member in record['members']:
            file=folder/f'seed{member["seed"]}.npz'
            assert sha256_file(file)==member['prediction_sha256']
            with np.load(file,allow_pickle=False) as raw:
                assert raw['molecule_ids'].tolist()==ids
                for family in values: values[family].append(raw[family])
        families={}
        for family,parts in values.items():
            support=np.asarray(plan['support'][family],bool)
            # Calculate the target-specific errors, simple controls and uncertainty measures from the
            # matched predictions and references.
            array=validate_family(np.stack(parts),family,support,len(ids))
            families[family]=dict(members=array,mean=array.mean(0),support=support)
        models[condition]=dict(ids=ids,seeds=ensemble['fixed_seeds'],families=families)
        metrics[condition]=dict(
            regression={f:regression_metrics(targets[f],masks[f],v['mean'],v['support']) for f,v in families.items() if f not in ('ct','band')},
            classification=classification_metrics(targets,masks,families),
            raw_f=raw_f_metrics(targets['logf'],masks['logf'],families['logf']['mean'],families['logf']['support']),
            shift=solvent_shift_metrics(targets['energy'],masks['energy'],families['energy']['mean'],families['energy']['support']),
            uncertainty=energy_uncertainty(targets['energy'],masks['energy'],families['energy']['members'],families['energy']['support'],ids,ensemble['energy_uncertainty_calibration']['epistemic_variance_scale']),
            spectra=spectrum_metrics(targets,masks,families))
    original=json.loads((root/'revision/protocol_generalization_evaluation.json').read_text())
    cohort=dict(ids=ids,n=len(ids),ids_sha256=object_sha256(ids))
    # Compare conditions on the shared cohort and save the results with the records needed to trace
    # them back to their inputs.
    groups=cohort_groups(root,original,cohort)
    contrasts=primary_contrasts(targets,masks,models[plan['conditions'][0]],models[plan['conditions'][1]],groups,original['bootstrap'])
    out=root/'revision/results/topology_outer_scores_20261021.json'
    with out.open('x') as f:
        json.dump(dict(status='scored_pending_independent_metric_audits',metrics=metrics,
            paired_smiles_minus_nbo=contrasts,n=7136,eligible_denominator=7424,excluded=288,
            protocol_sha256=sha256_file(pp),new_fitting=False,new_calibration=False,
            historical_test_not_fresh_holdout=True),f,indent=2,allow_nan=False)


if __name__=='__main__': main()
