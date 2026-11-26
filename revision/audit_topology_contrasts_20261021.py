"""Independent paired resampling and uncertainty-ranking checks."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from revision.audit_final_bootstrap import interval
from revision.generalization_regression_metrics import cohort_groups
from tmqmg_es.provenance import sha256_file, object_sha256


def main():
    root=Path(__file__).resolve().parents[1]
    plan=json.loads((root/'revision/protocol_topology_inference_20261021.json').read_text())
    ids=plan['ids']; resultfile=root/'revision/results/topology_outer_scores_20261021.json'
    result=json.loads(resultfile.read_text())
    audit=json.loads((root/'revision/results/topology_metric_audit_20261021.json').read_text())
    assert audit['results_sha256']==sha256_file(resultfile)
    original=json.loads((root/'revision/protocol_generalization_evaluation.json').read_text())
    groups=cohort_groups(root,original,dict(ids=ids,n=len(ids),ids_sha256=object_sha256(ids)))
    anchor=root/'revision/results/generalization_evaluation/task_066'
    old=json.loads((anchor/'run.json').read_text())
    assert sha256_file(anchor/'predictions.npz')==old['output_sha256']['predictions.npz']
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(anchor/'predictions.npz',allow_pickle=False) as raw:
        lookup={m:i for i,m in enumerate(raw['molecule_ids'].tolist())}; ix=[lookup[m] for m in ids]
        targets={f:raw[f+'_target'][ix] for f in ('energy','peak_energy')}
        masks={f:raw[f+'_mask'][ix]&np.asarray(plan['support'][f],bool)[None] for f in targets}
    means={}
    for condition in plan['conditions']:
        folder=root/f'revision/results/topology_outer_evaluation_20261021/{condition}'
        run=json.loads((folder/'run.json').read_text()); arrays={f:[] for f in targets}
        for m in run['members']:
            file=folder/f'seed{m["seed"]}.npz'; assert sha256_file(file)==m['prediction_sha256']
            with np.load(file,allow_pickle=False) as raw:
                assert raw['molecule_ids'].tolist()==ids
                for f in arrays: arrays[f].append(raw[f].astype(float))
        means[condition]={f:sum(a)/5 for f,a in arrays.items()}
        mean=means[condition]['energy']; spread=np.sqrt(sum((a-mean)**2 for a in arrays['energy'])/5)
        error=abs(mean-targets['energy'])
        for s,solvent in enumerate(('gasphase','acetone')):
            for name,cols in [('molecule_mean30',slice(None)),('s1',slice(0,1))]:
                valid=masks['energy'][:,s,cols]; count=valid.sum(1); keep=count>0
                e=np.where(valid,error[:,s,cols],0).sum(1)[keep]/count[keep]
                v=np.where(valid,spread[:,s,cols],0).sum(1)[keep]/count[keep]
                row=result['metrics'][condition]['uncertainty']['solvents'][solvent][name]
                assert row['n']==len(e)
                corr=spearmanr(v,e).statistic
                # Compare the recomputed numbers with their reference values, allowing the stated
                # numerical tolerance.
                np.testing.assert_allclose(row['spearman_error_spread'],corr,atol=1e-10)
                names=np.asarray(ids)[keep]
                order=sorted(range(len(e)),key=lambda i:(v[i],names[i]))
                # Walk the inputs together. Strict pairing catches different lengths instead of
                # silently dropping trailing entries.
                for block,positions in zip(row['equal_count_spread_bins'],np.array_split(order,10),strict=True):
                    assert block['n']==len(positions)
                    np.testing.assert_allclose(block['mae_eV'],e[positions].mean(),atol=1e-12)
                    np.testing.assert_allclose(block['mean_raw_std_eV'],v[positions].mean(),atol=1e-12)
    left,right=[means[c] for c in plan['conditions']]
    for name,family,cols in [('S1_MAE_eV','energy',slice(0,1)),('E30_molecule_MAE_eV','energy',slice(None)),('visible_peak_energy_MAE_eV','peak_energy',slice(1,2))]:
        for s,solvent in enumerate(('gasphase','acetone')):
            valid=masks[family][:,s,cols]; counts=valid.sum(1); keep=counts>0
            error=abs(left[family][:,s,cols]-targets[family][:,s,cols])-abs(right[family][:,s,cols]-targets[family][:,s,cols])
            delta=np.where(valid,error,0).sum(1)[keep]/counts[keep]
            row=result['paired_smiles_minus_nbo'][name]['solvents'][solvent]
            assert row['n_molecules']==len(delta) and row['n_identity_geometry_groups']==len(set(groups[keep]))
            ci=interval(delta,groups[keep],original['bootstrap']['seed'],original['bootstrap']['resamples'])
            np.testing.assert_allclose(row['delta_mae'],delta.mean(),atol=1e-12)
            np.testing.assert_allclose(row['ci95'],ci,atol=1e-12,rtol=1e-10)
    with (root/'revision/results/topology_contrasts_audit_20261021.json').open('x') as f:
        json.dump(dict(status='passed_independent_paired_bootstrap_and_uncertainty_rank_replay',
            results_sha256=sha256_file(resultfile),script_sha256=sha256_file(Path(__file__)),
            paired_contrasts=6,conditions=2,grouping='Hash-checked original transitive closure reused; bootstrap independently implemented',
            new_inference=False,new_calibration=False),f,indent=2)
    print('Six paired intervals and both conditions uncertainty ranking/bin checks passed')


if __name__=='__main__': main()
