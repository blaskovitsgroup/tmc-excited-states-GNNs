# Load the released evaluation record and the common list of 7,424 eligible test molecules.
from pathlib import Path
import hashlib,json
import numpy as np
r=Path(__file__).resolve().parents[2];o=r/'revision/build/matched_all_models_20261030';o.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
release=json.loads((r/'manifests/locked_evaluation_release.json').read_text());ledger_path=r/'outputs/results_v2/locked_evaluation_ledger.json';assert sha(ledger_path)==release['result_artifact_sha256']['locked_evaluation_ledger.json'];ledger=json.loads(ledger_path.read_text())
guard=r/'revision/protocol_test_eligibility.json';ids=json.loads(guard.read_text())['eligible_test_ids'];assert len(ids)==len(set(ids))==7424 and 'KADCOI' not in ids
# Prepare the shared reference values and iterate over the saved model predictions.
anchor=np.load(r/'revision/results/generalization_evaluation/task_065/predictions.npz',allow_pickle=False);idx={str(v):i for i,v in enumerate(anchor['molecule_ids'])};target=anchor['energy_target'][[idx[v] for v in ids]];assert np.all(anchor['energy_mask'])
keys=['xgboost_descriptors','schnet_3d','painn_3d','graph_baseline','graph_unatq','graph_dnatq','painn_baseline_fusion','painn_unatq_fusion','painn_dnatq_fusion'];rows={}
for key in keys:
    p=r/f'outputs/locked_predictions/{key}.npz';assert sha(p)==ledger['prediction_sha256'][key]
    mp=p.with_suffix('.metadata.json');assert sha(mp)==ledger['prediction_metadata_sha256'][key]
    # Build a lookup from each saved molecule ID to its row. Reorder all members identically before
    # any averaging or subtraction.
    z=np.load(p,allow_pickle=False);old=[str(v) for v in z['molecule_ids']];assert len(old)==len(set(old))==7425 and set(old)-set(ids)=={'KADCOI'}
    # Reorder the predictions to match the common molecule list.
    lookup={v:i for i,v in enumerate(old)};take=[lookup[v] for v in ids]
    # Legacy targets were stored as float32; revision targets retain float64.
    legacy_target=z['energy_target'][take];assert np.array_equal(legacy_target,target.astype(legacy_target.dtype))
    seeds=z['member_seeds'];assert len(seeds)==len(set(seeds.tolist()))==5
    # Average the five predictions in high precision. Compare with the reference and summarize errors
    # separately for each solvent and state.
    pred=z['energy_prediction'][:,take];assert pred.shape==(5,7424,2,30) and np.all(np.isfinite(pred));mean=pred.mean(axis=0,dtype=np.float64);assert np.all((mean>0)&(mean<=15))
    # Calculate absolute errors after averaging the ensemble members.
    err=np.abs(mean-target);s={env:{'all30_mae_eV':float(err[:,j].mean()),'S1_mae_eV':float(err[:,j,0].mean()),'per_state_mae_eV':err[:,j].mean(axis=0).tolist()} for j,env in enumerate(['gas','acetone'])}
    rows[key]={'source_sha256':sha(p),'metadata_sha256':sha(mp),'seeds':seeds.tolist(),'target_storage_max_abs_difference':float(np.max(np.abs(legacy_target-target))),'targets_verified_after_legacy_storage_cast':True,'solvents':s}
# Save the scores and the evidence identifying the matched cohort. This calculation uses the already
# stored predictions.
receipt={'scope':'New author-authorized matched energy rescoring only; no inference, fitting or model selection','eligible_count':7424,'eligible_ids':ids,'eligibility_sha256':sha(guard),'excluded_ids':['KADCOI'],'original_files_modified':False,'models':rows}
(o/'scores.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('Matched energy scores written for nine original configurations, with five members retained and identical targets in both environments.')
