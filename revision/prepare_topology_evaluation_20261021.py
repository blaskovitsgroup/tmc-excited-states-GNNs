"""Freeze paired cohort/support and audit native input receipt; no outer inference."""
import json
from pathlib import Path
import pandas as pd
from revision.descriptor_baselines import target_arrays
from tmqmg_es.provenance import sha256_file, object_sha256


def main():
    root=Path(__file__).resolve().parents[1]; hashes={}
    def read(rel):
        hashes[rel]=sha256_file(root/rel)
        return json.loads((root/rel).read_text())
    native=read('revision/results/topology_outer_native_inputs_20261021/audit.json')
    coverage=read('revision/results/topology_outer_coverage_20261021/audit.json')
    sources=read('revision/data/generalization_evaluation_sources/task_066_outer.json')
    eligibility=read('revision/protocol_test_eligibility.json')
    # Check that preparing the molecular inputs did not run a model or inspect the reference excitations.
    assert native['status']=='passed_native_target_free_paired_topology_inputs'
    assert not native['model_inference'] and not native['excited_state_targets_read']
    assert native['inventory_sha256']==hashes['revision/results/topology_outer_coverage_20261021/audit.json']
    assert native['source_manifest_sha256']==hashes['revision/data/generalization_evaluation_sources/task_066_outer.json']
    # Account for the eligible test molecules in two groups: structures available for paired evaluation and structures missing from it.
    ids=coverage['available_ids']
    assert len(ids)==len(set(ids))==native['checked_count']==7136
    assert set(native['gml_sha256'])==set(ids)
    assert native['unavailable_count']==len(coverage['unavailable'])==288
    assert set(ids)|{r['id'] for r in coverage['unavailable']}==set(eligibility['eligible_test_ids'])
    assert 'KADCOI' not in ids
    for name,h in native['gml_sha256'].items(): assert sources['molecules'][name]['gml_sha256']==h
    for rel,h in coverage['input_sha256'].items(): assert sha256_file(root/rel)==h
    cache=root/'revision/data/cheap_topology_training'
    prep=read('revision/data/cheap_topology_training/preparation.json')
    for name,h in prep['metadata_sha256'].items():
        assert sha256_file(cache/name)==h
        hashes[str((cache/name).relative_to(root))]=h
    split=json.loads((cache/'split.json').read_text())
    assert not set(ids)&set(split['train']+split['val'])
    table=pd.read_parquet(cache/'development.parquet').set_index('id',verify_integrity=True)
    support={}
    for family in ['energy','logf','band','ct','nto','peak_energy','peak_logf','peak_logwidth']:
        _,mask=target_arrays(table.loc[split['train']],family)
        support[family]=mask.any(0).tolist()
    conditions=['supplied_smiles_binary_mean','nbo_connectivity_matched_subset_mean']
    ensembles={}
    for condition in conditions:
        rel=f'revision/protocol_topology_ensemble_{condition}_20261021.json'
        frozen=read(rel)
        audit=read(f'revision/results/topology_ensemble_{condition}_independent_audit_20261021.json')
        assert audit['status']=='passed_independent_validation_ensemble_audit'
        assert audit['ensemble_sha256']==hashes[rel]
        assert len(frozen['members'])==5
        ensembles[condition]=dict(path=rel,sha256=hashes[rel])
    for rel in ['revision/run_topology_evaluation_20261021.py',
                'revision/vulcan_topology_evaluation_smoke_20261021.sbatch',
                'revision/prepare_topology_evaluation_20261021.py']:
        hashes[rel]=sha256_file(root/rel)
    plan=dict(status='frozen_topology_inference_plan_pending_validation_smoke_and_outer_authorization',
        ids=ids,ids_sha256=object_sha256(ids),eligible_denominator=7424,unavailable=coverage['unavailable'],
        conditions=conditions,ensembles=ensembles,support=support,
        validation_smoke_ids=split['val'][:32],input_sha256=hashes,
        outer_inference_authorized=False,source_snapshot='revision/executions/cheap_topology_multigraph_20261020',
        source_sha256='06a7e2b5a730e18065e3884cf3c19d9dd9760cea24f24280310ea3ce1024fc05',
        scoring='After raw prediction audit: unchanged all30 energy/f and auxiliary masks, fixed validation calibration, paired common-cohort contrasts. No model selection from outer results.',
        limits='Separate topology comparison, not existing71 authorization. Historically examined original-test data, not fresh holdout. Bundled graph representations, not isolated bond-source effect. No additional held-domain inference. Preserve all failed members and mark affected full ensemble unavailable.')
    with (root/'revision/protocol_topology_inference_20261021.json').open('x') as f:
        json.dump(plan,f,indent=2,allow_nan=False)
    with (root/'revision/results/topology_outer_input_local_audit_20261021.json').open('x') as f:
        json.dump(dict(status='passed_receipt_cohort_source_binding_audit',native_sha256=hashes['revision/results/topology_outer_native_inputs_20261021/audit.json'],
            checked_count=7136,unavailable_count=288,graph_byte_replay='Native dual-parser audit; local audit checks bindings, not a second full GML replay',
            new_inference=False,script_sha256=sha256_file(Path(__file__))),f,indent=2)
    print('Frozen7136 paired inputs; native receipt bindings checked; smoke and separate authorization still required')


if __name__=='__main__': main()
