"""Measured epoch-loop time, not geometry cost or end-to-end acceleration."""
import json
import math
from pathlib import Path
from tmqmg_es.provenance import sha256_file


def timing(history, selected):
    # A gap in epoch numbering would leave some training time unaccounted for.
    if [r['epoch'] for r in history] != list(range(len(history))):
        raise ValueError('Nonconsecutive epoch history')
    seconds = [r['seconds'] for r in history]
    if not seconds or not all(math.isfinite(x) and x > 0 for x in seconds):
        raise ValueError('Invalid timing')
    # The selected epoch marks the checkpoint used for prediction. Later epochs still contribute to the full cost of training.
    if selected not in range(len(history)):
        raise ValueError('Selected epoch absent')
    return dict(epochs=len(seconds), selected_epoch=selected,
                total_epoch_seconds=math.fsum(seconds),
                seconds_through_selected_epoch=math.fsum(seconds[:selected+1]),
                mean_epoch_seconds=math.fsum(seconds)/len(seconds))


def main():
    root=Path(__file__).resolve().parents[1]
    hashes={}; rows=[]
    def read(relative, expected=None):
        path=root/relative; value=sha256_file(path)
        if expected is not None: assert value==expected, relative
        hashes[relative]=value
        return json.loads(path.read_text())
    conditions=['supplied_smiles_binary_mean','nbo_connectivity_matched_subset_mean']
    for condition in conditions:
        manifest=f'revision/protocol_topology_ensemble_{condition}_20261021.json'
        audit=read(f'revision/results/topology_ensemble_{condition}_independent_audit_20261021.json')
        assert audit['status']=='passed_independent_validation_ensemble_audit'
        frozen=read(manifest,audit['ensemble_sha256'])
        assert len(frozen['members'])==5
        assert [m['seed'] for m in frozen['members']]==frozen['fixed_seeds']
        for member in frozen['members']:
            prefix=f'revision/results/cheap_topology_training/{condition}_seed{member["seed"]}/'
            report=read(prefix+'report.json',member['artifact_sha256']['report.json'])
            run=read(prefix+'run_manifest.json',member['artifact_sha256']['run_manifest.json'])
            assert report['best_epoch']==member['selected_epoch']
            rows.append(dict(condition=condition, seed=member['seed'],
                **timing(report['history'],report['best_epoch']),
                completed_runtime=run['completed_runtime'],
                training_molecules=frozen['training_molecules'],
                validation_molecules=frozen['validation_molecules']))
    result=dict(status='completed_hash_bound_recorded_epoch_cost_summary',members=rows,
        conditions={c:dict(total_epoch_seconds=math.fsum(r['total_epoch_seconds'] for r in rows if r['condition']==c),
                           n_members=sum(r['condition']==c for r in rows)) for c in conditions},
        input_sha256=hashes,script_sha256=sha256_file(Path(__file__)),
        limits='Sum of recorded rounded epoch-loop wall times, including validation within each epoch. Not scheduler elapsed time, device utilization or end-to-end cost. Excludes preprocessing, geometry/NBO generation, queueing, startup, post-training exports and other work outside the epoch timer. Time through selected epoch is descriptive, not an available stopping rule: selection required the subsequent history. No speedup or DFT-free-input claim.',
        new_training=False,new_inference=False)
    with (root/'revision/results/topology_recorded_cost_20261021.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result['conditions']))


if __name__=='__main__': main()
