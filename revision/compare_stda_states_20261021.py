"""Fixed-60 gas-phase state-index comparison from audited saved outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from revision.audit_stda_case import digest


# Require a complete matrix of 30 ranked states per molecule. Subtract reference from prediction and
# summarize absolute, squared and signed errors.
def scores(prediction,target):
    prediction=np.asarray(prediction,dtype=float); target=np.asarray(target,dtype=float)
    if prediction.shape!=target.shape or prediction.ndim!=2 or prediction.shape[1]!=30:
        raise ValueError('Aligned thirty-state arrays required')
    if not np.isfinite(prediction).all(): raise ValueError('Nonfinite predictions')
    mask=np.isfinite(target)
    if not mask.all(): raise ValueError('This fixed60 comparison requires complete state labels; do not silently drop cases')
    residual=prediction-target
    return dict(n_molecules=len(target),n_labels=int(mask.sum()),
        all30_mae=float(abs(residual).mean()),S1_mae=float(abs(residual[:,0]).mean()),
        rmse=float(np.sqrt((residual**2).mean())),mean_signed_error=float(residual.mean()),
        per_state_mae=abs(residual).mean(0).tolist(),per_molecule_mae=abs(residual).mean(1).tolist())


# Collect file fingerprints as evidence is loaded. A changed source would change the meaning of the
# comparison.
def main():
    root=Path(__file__).resolve().parents[1]; hashes={}
    def bind(path,expected=None):
        value=digest(path)
        if expected is not None: assert value==expected,str(path)
        hashes[str(path.relative_to(root))]=value
        return value
    def read(path,expected=None):
        bind(path,expected); return json.loads(path.read_text())
    protocol=read(root/'revision/protocol_stda_subset_20261020.json')
    closeout=read(root/'revision/results/computational_audit_closeout_20261021.json')
    assert closeout['status']=='completed_topology_member_and_stda_raw_audits'
    # Verify the cohort definition and align reference rows by molecule ID before reading the
    # calculated transitions.
    assert closeout['fixed_stda_denominator']==60
    for name,h in closeout['input_sha256'].items(): bind(root/name,h)
    split=read(root/'outputs/phase1/splits/development.json',protocol['input_sha256']['outputs/phase1/splits/development.json'])
    fingerprint=read(root/'outputs/phase1/data_fingerprint.json')
    table_path=root/'outputs/phase1/development_cleaned.parquet'
    bind(table_path,fingerprint['development_table_sha256'])
    ids=[r['id'] for r in protocol['records']]
    assert len(ids)==len(set(ids))==60 and set(ids)<=set(split['val'])
    table=pd.read_parquet(table_path).set_index('id',verify_integrity=True).loc[ids]
    target_E=table[[f'E_{i}_gasphase_eV' for i in range(1,31)]].to_numpy(float)
    target_logf=table[[f'logf_{i}_gasphase' for i in range(1,31)]].to_numpy(float)
    # Recover the first 30 states from each checked case, including the separately documented parsing
    # recovery, and collect calculation times.
    energies=[]; strengths=[]; runtime=[]; inventories=[]
    for index,molecule in enumerate(ids):
        folder=root/f'revision/results/stda_validation_20261020/case_{index:03d}_{molecule}'
        receipt=read(folder/'receipt.json')
        assert receipt['index']==index and receipt['molecule']['id']==molecule
        if index==25:
            local=read(folder/'local_fixed_width_recovery.json')
            native=read(folder/'native_fixed_width_recovery.json')
            assert local['states']==native['states'] and local['original_receipt_sha256']==digest(folder/'receipt.json')
            states=np.asarray(local['states'],float)
        else:
            states=np.asarray([[v['state'],v['energy_eV'],v['f_length']] for v in receipt['states']],float)
        assert len(states)>=30 and np.array_equal(states[:,0],np.arange(1,len(states)+1))
        assert np.isfinite(states).all() and (states[:,1]>0).all() and (states[:,2]>=0).all()
        energies.append(states[:30,1]); strengths.append(states[:30,2])
        runtime.append(sum(c['seconds'] for c in receipt['commands']))
        inventories.append(dict(id=molecule,metal=protocol['records'][index]['metal'],n_states=len(states),
                                first_energy_eV=float(states[0,1]),seconds=runtime[-1],original_status=receipt['status']))
    E=np.asarray(energies); f=np.asarray(strengths)
    # Align PaiNN member predictions to those same 60 molecules and average across the members.
    plan=read(root/'revision/protocol_generalization_evaluation.json')
    task=next(t for t in plan['tasks'] if t['task_id']==65)
    bind(root/task['manifest'],task['manifest_sha256'])
    members=task['selection']['members']; assert len(members)==5 and [m['seed'] for m in members]==plan['seeds']
    predictions=[]
    for member in members:
        path=root/member['validation_predictions']; bind(path,member['validation_predictions_sha256'])
        with np.load(path,allow_pickle=False) as arrays:
            val_ids=arrays['molecule_ids'].tolist(); assert len(val_ids)==len(set(val_ids)) and set(val_ids)==set(split['val'])
            positions=[val_ids.index(m) for m in ids]
            # Compare the recomputed numbers with their reference values, allowing the stated
            # numerical tolerance.
            np.testing.assert_allclose(arrays['gasphase_target'][positions],target_E,rtol=1e-6,atol=1e-6)
            predictions.append(arrays['gasphase_prediction'][positions].astype(float))
    painn=np.mean(predictions,axis=0)
    # Score energies and oscillator strengths and record the state-index convention, cohort and
    # sources used for the comparison.
    result=dict(status='state_energy_intensity_comparison_pending_independent_audit',ids=ids,
        inventories=inventories,fixed_denominator=60,all30_molecules=60,
        stda_energy=scores(E,target_E),stda_log1pf=scores(np.log1p(f),target_logf),
        stda_raw_f=scores(f,np.expm1(target_logf)),painn_energy=scores(painn,target_E),
        stda_energy_eV=E.tolist(),stda_f_length=f.tolist(),painn_energy_eV=painn.tolist(),
        reference_energy_eV=target_E.tolist(),reference_log1pf=target_logf.tolist(),
        runtimes=dict(sum_seconds=sum(runtime),median_seconds=float(np.median(runtime)),min_seconds=min(runtime),max_seconds=max(runtime),
                      definition='Recorded xtb4stda plus std2 process wall times; excludes queue, build, geometry generation and ML training'),
        input_sha256=hashes,script_sha256=digest(Path(__file__)),new_inference=False,new_selection=False,
        limits='Target-blind two-per-metal validation subset, not population-weighted or fresh holdout; PaiNN checkpoints were selected on validation. State-index errors do not track electronic character. DFT disagreement is not experimental error. Gas phase and fixed DFT geometry only. No CT/NTO or acetone equivalence. SALTMO low state and original parser failure retained. Spectral comparison and independent numerical audit remain open.')
    out=root/'revision/results/stda_state_comparison_20261021.json'
    with out.open('x') as stream: json.dump(result,stream,indent=2,allow_nan=False)
    print(json.dumps({k:{n:v for n,v in result[k].items() if not isinstance(v,list)} for k in ('stda_energy','stda_log1pf','stda_raw_f','painn_energy')},indent=2))


if __name__=='__main__': main()
