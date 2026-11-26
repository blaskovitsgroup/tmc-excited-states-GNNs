"""Hash-gated topology inference with validation-only runner replay first."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'revision/executions/cheap_topology_multigraph_20261020'
sys.path.insert(0,str(SNAPSHOT))
import numpy as np
import pandas as pd
import torch
from revision.cheap_topology_adapter import topology_data
from revision.cheap_topology_nbo_adapter import nbo_data
from revision.generalization_neural_predict import predict_member
from revision.generalization_prediction_arrays import neural_families
from tmqmg_es.provenance import sha256_file
from tmqmg_es.train.trainer import TrainConfig, build_model


def authorization_gate(auth,plan_hash,ids_hash):
    if (auth.get('status')!='authorized' or auth.get('protocol_sha256')!=plan_hash
            or auth.get('ids_sha256')!=ids_hash or not auth.get('human_message')
            or auth.get('scope')!='two_topology_ensembles_original_test_7136'
            or auth.get('not_fresh_holdout_acknowledged') is not True):
        raise ValueError('Separate hash-bound topology authorization required')


def main(condition,smoke,authorization):
    path=ROOT/'revision/protocol_topology_inference_20261021.json'
    plan=json.loads(path.read_text())
    for rel,h in plan['input_sha256'].items(): assert sha256_file(ROOT/rel)==h,rel
    manifest=SNAPSHOT/'source_manifest.json'
    assert sha256_file(manifest)==plan['source_sha256']
    for item in json.loads(manifest.read_text())['files']:
        assert sha256_file(SNAPSHOT/item['path'])==item['sha256']
    assert condition in plan['conditions']
    if not smoke:
        if authorization is None: raise ValueError('Missing topology authorization')
        authpath=(ROOT/authorization).resolve()
        assert authpath.is_relative_to(ROOT)
        authorization_gate(json.loads(authpath.read_text()),sha256_file(path),plan['ids_sha256'])
        for c in plan['conditions']:
            receipt=ROOT/f'revision/results/topology_runner_smoke_20261021/{c}/run.json'
            record=json.loads(receipt.read_text())
            assert record['status']=='passed_validation_runner_replay'
            assert record['protocol_sha256']==sha256_file(path)
    out=ROOT/'revision/results'/('topology_runner_smoke_20261021' if smoke else 'topology_outer_evaluation_20261021')/condition
    out.mkdir(parents=True,exist_ok=False)
    try:
        assert torch.cuda.is_available()
        device=torch.device('cuda')
        ensemble=json.loads((ROOT/plan['ensembles'][condition]['path']).read_text())
        assert len(ensemble['members'])==5 and [m['seed'] for m in ensemble['members']]==ensemble['fixed_seeds']
        ids=plan['validation_smoke_ids'] if smoke else plan['ids']
        if smoke:
            cache=ROOT/'revision/data/cheap_topology_training'
            prep=json.loads((cache/'preparation.json').read_text())
            cp=cache/(condition+'.pt')
            assert sha256_file(cp)==prep['cache_sha256'][condition]
            data=torch.load(cp,map_location='cpu',weights_only=False)['val'][:32]
            assert [g.mol_id for g in data]==ids
        else:
            parent=pd.read_csv(ROOT/'revision/data/tmQMg_properties_and_targets.csv',usecols=['id','smiles','charge','n_atoms']).set_index('id',verify_integrity=True)
            native=json.loads((ROOT/'revision/results/topology_outer_native_inputs_20261021/audit.json').read_text())
            data=[]
            for name in ids:
                row=parent.loc[name]
                if condition=='supplied_smiles_binary_mean': graph=topology_data(name,row['smiles'],row['charge'])
                else: graph=nbo_data(ROOT/f'revision/data/generalization_evaluation_sources/baseline_graphs/{name}.gml',name,row['charge'],int(row['n_atoms']),native['gml_sha256'][name])
                assert graph.num_nodes==row['n_atoms']
                data.append(graph)
        support={k:np.asarray(v,bool) for k,v in plan['support'].items()}
        records=[]
        for member in ensemble['members']:
            folder=ROOT/f'revision/results/cheap_topology_training/{condition}_seed{member["seed"]}'
            for name,h in member['artifact_sha256'].items(): assert sha256_file(folder/name)==h
            checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
            report=json.loads((folder/'report.json').read_text())
            assert checkpoint['cfg']==report['config'] and checkpoint['best_epoch']==member['selected_epoch']
            cfg=TrainConfig(**checkpoint['cfg']); assert cfg.seed==member['seed']
            model=build_model(cfg); model.load_state_dict(checkpoint['model'],strict=True)
            model.requires_grad_(False).to(device).eval()
            values=predict_member(model,cfg,data,ids,support,device)
            np.savez_compressed(out/f'seed{member["seed"]}.npz',molecule_ids=np.asarray(ids),**values)
            differences={}
            if smoke:
                saved=ROOT/f'revision/results/topology_validation_20261021/task_{member["index"]:03d}/predictions.npz'
                assert sha256_file(saved)==member['prediction_sha256']
                with np.load(saved,allow_pickle=False) as raw:
                    assert raw['molecule_ids'][:32].tolist()==ids
                    expected=neural_families(raw)
                    for family,value in values.items():
                        # Compare the recomputed numbers with their reference values, allowing the
                        # stated numerical tolerance.
                        np.testing.assert_allclose(value,expected[family][0,:32],rtol=1e-5,atol=1e-5)
                        differences[family]=float(np.max(abs(value-expected[family][0,:32])))
            records.append(dict(seed=member['seed'],selected_epoch=member['selected_epoch'],
                prediction_sha256=sha256_file(out/f'seed{member["seed"]}.npz'),replay_max_difference=differences))
            del model
        with (out/'run.json').open('x') as f:
            json.dump(dict(status='passed_validation_runner_replay' if smoke else 'predictions_complete_pending_independent_audit',
                condition=condition,protocol_sha256=sha256_file(path),ids=ids,members=records,
                validation_only=smoke,outer_targets_read=False,slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                authorization_sha256=None if smoke else sha256_file(authpath)),f,indent=2,allow_nan=False)
        print(condition,'passed',len(ids))
    except BaseException as exc:
        with (out/'failure.json').open('x') as f: json.dump(dict(status='failed_preserved',error_type=type(exc).__name__,error=str(exc)),f,indent=2)
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--condition',required=True)
    p.add_argument('--smoke',action='store_true'); p.add_argument('--authorization')
    a=p.parse_args(); main(a.condition,a.smoke,a.authorization)
