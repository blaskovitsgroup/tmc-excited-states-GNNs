"""Audit selected topology checkpoints using the unchanged training snapshot."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path('/scratch/ismael/V3_After_Rev')
SNAPSHOT = ROOT / 'revision/executions/cheap_topology_multigraph_20261020'
sys.path.insert(0, str(SNAPSHOT))

import numpy as np
import pandas as pd
import torch
from revision.audit_architecture_training import check_replay, check_saved_predictions
from revision.audit_generalization_training import check_inner_arrays
from revision.audit_model_capacity import capacity
from revision.audit_xtb_training import selected_epoch
from revision.predict_geometry import predict
from revision.train_cheap_topology import configuration
from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, runtime_manifest, sha256_file
from tmqmg_es.train.trainer import build_model, set_reproducible_seed


def check_records(report, run, initialization, checkpoint, cfg, fingerprint, gate, condition, commit):
    expected = asdict(cfg)
    assert report['status'] == run['status'] == 'valid'
    assert report['scope'] == 'training_and_validation_only'
    assert report['study_status'] == run['study_status'] == 'revision_r1_architecture'
    assert checkpoint['cfg'] == expected
    assert initialization['condition'] == condition and initialization['gate'] == gate
    assert initialization['initialization'] == 'scratch' and initialization['test_inference_authorized'] is False
    assert not cfg.resume and cfg.initial_checkpoint is None
    assert all(r['config'] == expected for r in (report, run, initialization))
    for record in (report, run, checkpoint):
        assert record['config_sha256'] == object_sha256(expected)
        assert record['data_fingerprint_sha256'] == object_sha256(fingerprint)
    for runtime in (run['runtime'], run['completed_runtime']):
        assert runtime['git_dirty'] is False and runtime['git_commit'] == commit
        assert runtime['slurm_job_id'] and runtime['torch']['cuda_available']
    epoch, score = selected_epoch(report['history'], cfg.min_delta, cfg.patience, cfg.epochs)
    assert all(r['best_epoch'] == epoch for r in (report, run, checkpoint))
    assert checkpoint['best_validation_score'] == score
    return epoch


def main(index, native=False):
    assert C.REPO_ROOT.resolve() == SNAPSHOT
    manifest = SNAPSHOT / 'source_manifest.json'
    assert sha256_file(manifest) == '06a7e2b5a730e18065e3884cf3c19d9dd9760cea24f24280310ea3ce1024fc05'
    for item in json.loads(manifest.read_text())['files']:
        assert sha256_file(SNAPSHOT / item['path']) == item['sha256'], item['path']
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=SNAPSHOT, text=True).strip()
    protocol_path = ROOT / 'revision/protocol_cheap_topology_design.json'
    assert sha256_file(protocol_path) == '3fc06eef6bbaeb6a8cf7977b965a26fa97d1388841bfd7e42d0f6fe312b980ee'
    protocol = json.loads(protocol_path.read_text())
    condition, seed = protocol['conditions'][index // 5], protocol['seeds'][index % 5]
    cfg = configuration(REMOTE, protocol, condition, seed)
    cache = ROOT / 'revision/data/cheap_topology_training'
    prep, reload = [json.loads((cache / f).read_text()) for f in ('preparation.json', 'reload_audit.json')]
    assert prep['status'] == 'passed_full_matched_dataset_preparation'
    assert reload['status'] == 'passed_full_serialized_cache_replay'
    assert reload['preparation_sha256'] == sha256_file(cache / 'preparation.json')
    assert not prep['test_data_used'] and not reload['test_data_used']
    assert prep['protocol_sha256'] == reload['protocol_sha256'] == sha256_file(protocol_path)
    assert prep['execution_source_manifest_sha256'] == sha256_file(manifest)
    for name, digest in prep['metadata_sha256'].items():
        assert sha256_file(cache / name) == digest, name
    split = json.loads((cache / 'split.json').read_text())
    assert split == protocol['partition_ids'] and set(split) == {'train', 'val'}
    assert not set(split['train']) & set(split['val'])
    assert {k: object_sha256(v) for k, v in split.items()} == prep['ids_sha256']
    fingerprint = json.loads((cache / 'fingerprint.json').read_text())
    table = pd.read_parquet(cache / 'development.parquet').set_index('id', drop=False, verify_integrity=True)
    assert set(table.index) == set(split['train'] + split['val'])
    folder = ROOT / 'revision/results/cheap_topology_training' / f'{condition}_seed{seed}'
    names = ['report.json', 'run_manifest.json', 'topology_initialization.json', 'best.pt', 'last.pt', 'validation_energy_predictions.npz']
    hashes = {name: sha256_file(folder / name) for name in names}
    report, run, initialization = [json.loads((folder / f).read_text()) for f in names[:3]]
    assert hashes['best.pt'] == report['checkpoint_sha256'] == run['checkpoint_sha256']
    assert hashes['validation_energy_predictions.npz'] == report['validation_predictions_sha256']
    checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=False)
    gate = dict(protocol_sha256=sha256_file(protocol_path), replay_sha256=sha256_file(cache / 'reload_audit.json'), source_sha256=sha256_file(manifest))
    epoch = check_records(report, run, initialization, checkpoint, cfg, fingerprint, gate, condition, commit)
    model = build_model(cfg)
    model.load_state_dict(checkpoint['model'], strict=True)
    assert all(not torch.is_floating_point(v) or torch.isfinite(v).all() for v in checkpoint['model'].values())
    counts = capacity(model)
    assert counts['trainable_parameters'] == 957720
    smoke = json.loads((ROOT / f'revision/results/cheap_topology_optimizer_smoke/{condition}.json').read_text())
    assert smoke['status'] == 'passed' and smoke['gate'] == gate and smoke['capacity'] == counts
    # Read the saved predictions for this calculation. The model need not be trained again to check
    # its scores.
    with np.load(folder / 'validation_energy_predictions.npz', allow_pickle=False) as saved:
        metrics, predictions = check_saved_predictions(saved, table, split['val'], report)
        for solvent in C.SOLVENTS:
            assert (np.diff(saved[solvent + '_prediction'], axis=-1) >= 0).all()
    record = dict(status='passed_selected_checkpoint_energy_logf', index=index, condition=condition,
                  seed=seed, best_epoch=epoch, epochs_completed=len(report['history']),
                  gate=gate, artifact_sha256=hashes, capacity=counts, metrics=metrics,
                  ids_sha256=prep['ids_sha256'], validation_molecules=len(split['val']),
                  training_epoch_seconds=sum(r['seconds'] for r in report['history']),
                  all_head_inference_complete=False, test_data_used=False,
                  test_inference_authorized=False, runtime=run['completed_runtime'],
                  audit_script_sha256=sha256_file(Path(__file__)))
    directory = 'topology_validation_20261021' if native else 'topology_preflight_20261021'
    out = ROOT / 'revision/results' / directory / f'task_{index:03d}'
    out.mkdir(parents=True, exist_ok=False)
    if native:
        assert ROOT == REMOTE and torch.cuda.is_available()
        cachefile = cache / (condition + '.pt')
        assert sha256_file(cachefile) == prep['cache_sha256'][condition]
        datasets = torch.load(cachefile, map_location='cpu', weights_only=False)
        for part in ('train', 'val'):
            assert [g.mol_id for g in datasets[part]] == split[part]
        set_reproducible_seed(seed)
        arrays = predict([model.cuda().eval()], datasets['val'], cfg.batch_size, torch.device('cuda'))
        families = check_inner_arrays(arrays, table, split)
        differences = check_replay(arrays, predictions)
        np.savez_compressed(out / 'predictions.npz', **arrays)
        record.update(status='passed_native_all_heads_pending_independent_audit',
                      all_head_inference_complete=True, families=families,
                      replay_max_difference=differences,
                      prediction_sha256=sha256_file(out / 'predictions.npz'),
                      cache_sha256=sha256_file(cachefile), audit_runtime=runtime_manifest(SNAPSHOT))
    with (out / 'audit.json').open('x') as f:
        json.dump(record, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({'index': index, 'status': record['status'], 'best_epoch': epoch}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=int, choices=range(10), required=True)
    p.add_argument('--native', action='store_true')
    args = p.parse_args()
    main(args.index, args.native)
