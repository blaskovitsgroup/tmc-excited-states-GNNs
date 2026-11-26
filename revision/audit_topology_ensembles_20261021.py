"""Independent reconstruction of frozen validation-only topology ensembles."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'revision/executions/cheap_topology_multigraph_20261020'
sys.path.insert(0,str(SNAPSHOT))
import numpy as np
import pandas as pd
from revision.audit_generalization_training import check_inner_arrays
from revision.descriptor_baselines import target_arrays
from revision.predict_geometry import PREDICTION_HEADS
from tmqmg_es.provenance import sha256_file, object_sha256


def compare(a,b):
    if isinstance(a,dict):
        assert set(a)==set(b)
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    # Compare the recomputed numbers with their reference values, allowing the stated numerical
    # tolerance.
    elif isinstance(a,float): np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-12)
    else: assert a==b


def verify_members(members,seeds):
    if len(members)!=5 or [m['seed'] for m in members]!=seeds or len(set(seeds))!=5:
        raise ValueError('All five fixed seeds in order required')


def main():
    protocol=json.loads((ROOT/'revision/protocol_cheap_topology_design.json').read_text())
    cache=ROOT/'revision/data/cheap_topology_training'
    split=json.loads((cache/'split.json').read_text())
    table=pd.read_parquet(cache/'development.parquet').set_index('id',drop=False,verify_integrity=True)
    target,mask=target_arrays(table.loc[split['val']],'energy')
    for condition in protocol['conditions']:
        path=ROOT/f'revision/protocol_topology_ensemble_{condition}_20261021.json'
        frozen=json.loads(path.read_text()); unhashed=dict(frozen); unhashed.pop('content_sha256')
        assert object_sha256(unhashed)==frozen['content_sha256']
        assert frozen['status']=='frozen_validation_only_topology_ensemble'
        assert frozen['condition']==condition and frozen['fixed_seeds']==protocol['seeds']
        verify_members(frozen['members'],protocol['seeds'])
        assert not frozen['test_data_used'] and not frozen['outer_inference_authorized'] and not frozen['new_model_inference']
        for name,digest in frozen['verified_files_sha256'].items(): assert sha256_file(ROOT/name)==digest,name
        assert sha256_file(ROOT/'revision/freeze_topology_ensembles_20261021.py')==frozen['script_sha256']
        manifest=SNAPSHOT/'source_manifest.json'
        assert sha256_file(manifest)==frozen['source_manifest_sha256']
        for item in json.loads(manifest.read_text())['files']: assert sha256_file(SNAPSHOT/item['path'])==item['sha256']
        assert len(split['val'])==frozen['validation_molecules']==7125
        assert len(split['train'])==frozen['training_molecules']==56953
        for partition in ('train','val'): assert object_sha256(split[partition])==frozen['ids_sha256'][partition]
        arrays=[]
        for member in frozen['members']:
            folder=ROOT/f"revision/results/topology_validation_20261021/task_{member['index']:03d}"
            audit=json.loads((folder/'audit.json').read_text())
            local=json.loads((folder/'local_independent_audit.json').read_text())
            assert local['status']=='passed_independent_local_all_head_audit'
            assert local['native_receipt_sha256']==sha256_file(folder/'audit.json')
            assert audit['best_epoch']==member['selected_epoch']
            assert audit['seed']==local['seed']==member['seed'] and audit['condition']==condition
            assert audit['artifact_sha256']==member['artifact_sha256']
            assert sha256_file(folder/'predictions.npz')==member['prediction_sha256']==local['prediction_sha256']
            # Read the saved predictions for this calculation. The model need not be trained again to
            # check its scores.
            with np.load(folder/'predictions.npz',allow_pickle=False) as raw: arrays.append({k:raw[k].copy() for k in raw.files})
        aggregate={}
        for key,values in arrays[0].items():
            if key in PREDICTION_HEADS:
                aggregate[key]=np.add.reduce([a[key].astype(np.float64) for a in arrays])/5
            else:
                for a in arrays: np.testing.assert_array_equal(a[key],values)
                aggregate[key]=values.copy()
        assert aggregate['molecule_ids'].tolist()==split['val']
        families=check_inner_arrays(aggregate,table,split)
        compare(families,frozen['family_metrics'])
        # Join the pieces in their existing order. The resulting row or column positions follow that
        # order.
        energies=np.concatenate([a['energy_prediction'].astype(np.float64) for a in arrays],axis=0)
        mean=np.average(energies,axis=0)
        variance=np.average((energies-mean)**2,axis=0)
        scale=float(np.average(((mean-target)**2/np.maximum(variance,1e-8))[mask]))
        calibration=frozen['energy_uncertainty_calibration']
        assert calibration['member_variance_ddof']==0 and calibration['variance_denominator_floor_eV2']==1e-8
        assert calibration['labels']==int(mask.sum()) and calibration['n_validation_molecules']==len(target)
        assert calibration['variance_below_floor_count']==int((variance[mask]<1e-8).sum())
        compare(scale,calibration['epistemic_variance_scale']); compare(scale,frozen['independent_variance_scale'])
        output=ROOT/f'revision/results/topology_ensemble_{condition}_independent_audit_20261021.json'
        result=dict(status='passed_independent_validation_ensemble_audit',condition=condition,
                    ensemble_sha256=sha256_file(path),fixed_seeds=protocol['seeds'],validation_molecules=7125,
                    family_metrics=families,variance_scale=scale,script_sha256=sha256_file(Path(__file__)),
                    new_inference=False,test_data_used=False,outer_inference_authorized=False)
        with output.open('x') as stream: json.dump(result,stream,indent=2,allow_nan=False)
        print(json.dumps(dict(condition=condition,status=result['status'],scale=scale)),flush=True)


if __name__=='__main__': main()
