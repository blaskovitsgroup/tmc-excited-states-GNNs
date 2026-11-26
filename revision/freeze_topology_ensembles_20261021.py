"""Freeze audited topology validation ensembles; never open outer targets."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'revision/executions/cheap_topology_multigraph_20261020'
sys.path.insert(0,str(SNAPSHOT))
import numpy as np
import pandas as pd
from revision.freeze_xtb_ensemble import combine_members
from revision.freeze_descriptor_ensembles import energy_calibration, verify_snapshot
from revision.descriptor_baselines import target_arrays
from revision.audit_generalization_training import check_inner_arrays
from revision.predict_geometry import PREDICTION_HEADS
from tmqmg_es.provenance import sha256_file, object_sha256


def main():
    source_hash='06a7e2b5a730e18065e3884cf3c19d9dd9760cea24f24280310ea3ce1024fc05'
    verify_snapshot(ROOT,SNAPSHOT.name,source_hash)
    protocol_path=ROOT/'revision/protocol_cheap_topology_design.json'
    assert sha256_file(protocol_path)=='3fc06eef6bbaeb6a8cf7977b965a26fa97d1388841bfd7e42d0f6fe312b980ee'
    protocol=json.loads(protocol_path.read_text())
    cache=ROOT/'revision/data/cheap_topology_training'
    prep=json.loads((cache/'preparation.json').read_text())
    for name,digest in prep['metadata_sha256'].items(): assert sha256_file(cache/name)==digest
    table=pd.read_parquet(cache/'development.parquet').set_index('id',drop=False,verify_integrity=True)
    split=json.loads((cache/'split.json').read_text())
    assert len(split['train'])==56953 and len(split['val'])==7125
    assert set(table.index)==set(split['train'])|set(split['val'])
    for p in ('train','val'): assert object_sha256(split[p])==protocol['partition_ids_sha256'][p]
    target,mask=target_arrays(table.loc[split['val']], 'energy')
    for group,condition in enumerate(protocol['conditions']):
        destination=ROOT/f'revision/protocol_topology_ensemble_{condition}_20261021.json'
        assert not destination.exists(), 'Refusing to replace frozen ensemble'
        bound={str(protocol_path.relative_to(ROOT)):sha256_file(protocol_path)}
        def bind(path):
            digest=sha256_file(path); bound[str(path.relative_to(ROOT))]=digest
            return digest
        for name in ('preparation.json','development.parquet','split.json','fingerprint.json'): bind(cache/name)
        members=[]; records=[]
        for offset,seed in enumerate(protocol['seeds']):
            index=group*5+offset
            folder=ROOT/f'revision/results/topology_validation_20261021/task_{index:03d}'
            native=json.loads((folder/'audit.json').read_text())
            local=json.loads((folder/'local_independent_audit.json').read_text())
            assert local['status']=='passed_independent_local_all_head_audit'
            assert local['seed']==native['seed']==seed and local['condition']==native['condition']==condition
            assert not local['test_data_used'] and not native['test_data_used']
            assert bind(folder/'audit.json')==local['native_receipt_sha256']
            assert bind(folder/'predictions.npz')==local['prediction_sha256']==native['prediction_sha256']
            bind(folder/'local_independent_audit.json')
            run=ROOT/f'revision/results/cheap_topology_training/{condition}_seed{seed}'
            for name,digest in native['artifact_sha256'].items(): assert bind(run/name)==digest
            # Read the saved predictions for this calculation. The model need not be trained again to
            # check its scores.
            with np.load(folder/'predictions.npz',allow_pickle=False) as raw:
                arrays={k:raw[k].copy() for k in raw.files}
            members.append(dict(seed=seed,arrays=arrays))
            records.append(dict(seed=seed,index=index,selected_epoch=native['best_epoch'],
                                prediction_sha256=native['prediction_sha256'],artifact_sha256=native['artifact_sha256']))
        arrays=combine_members(members,protocol['seeds'],split['val'])
        aggregate={k:v.mean(0,keepdims=True,dtype=np.float64) if k in PREDICTION_HEADS else v.copy() for k,v in arrays.items()}
        calibration=energy_calibration(arrays['energy_prediction'],target,mask)
        # Independent sum-of-squares identity checks the population variance and fitted scalar.
        e=arrays['energy_prediction']; mean=sum(e)/5
        variance=sum((member-mean)**2 for member in e)/5
        independent_scale=float(((mean-target)[mask]**2/np.maximum(variance[mask],1e-8)).mean())
        # Compare the recomputed numbers with their reference values, allowing the stated numerical
        # tolerance.
        np.testing.assert_allclose(independent_scale,calibration['epistemic_variance_scale'],rtol=1e-12,atol=1e-12)
        for key in PREDICTION_HEADS:
            np.testing.assert_allclose(aggregate[key][0],sum(m['arrays'][key][0].astype(np.float64) for m in members)/5,rtol=1e-12,atol=1e-12)
        families=check_inner_arrays(aggregate,table,split)
        result=dict(status='frozen_validation_only_topology_ensemble',condition=condition,
            fixed_seeds=protocol['seeds'],members=records,validation_molecules=7125,training_molecules=56953,
            ids_sha256=protocol['partition_ids_sha256'],family_metrics=families,
            energy_uncertainty_calibration=calibration,independent_variance_scale=independent_scale,
            source_manifest_sha256=source_hash,script_sha256=sha256_file(Path(__file__)),verified_files_sha256=bound,
            new_model_inference=False,test_data_used=False,outer_inference_authorized=False,
            aggregation='All five fixed seeds, float64 arithmetic prediction/probability means; population variance ddof0. Fixed validation scalar only.',
            limits='Validation used for selection/calibration, not unbiased performance. Geometry-derived SMILES are not DFT-free inputs. Different node/edge semantics make this a bundled representation comparison. Separate outer readiness/authorization required.')
        result['content_sha256']=object_sha256(result)
        with destination.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
        print(json.dumps(dict(condition=condition,variance_scale=independent_scale,status=result['status'])),flush=True)


if __name__=='__main__': main()
