"""Bind audited inner descriptor members and freeze validation-only ensembles."""

import argparse
import json
from pathlib import Path

import numpy as np

from revision.audit_generalization_descriptors import check_targets, independent_metrics
from revision.audit_xtb_ensemble import close
from revision.descriptor_baselines import target_arrays
from revision.evaluation import finite_json
from revision.freeze_descriptor_ensembles import energy_calibration, verify_snapshot
from revision.generalization_descriptor_runs import check_selection, task_map
from revision.generalization_inputs import PROTOCOL_HASH, load_inner, load_protocol, write_json
from revision.train_generalization import training_gate
from tmqmg_es import config as C
from tmqmg_es.provenance import git_commit, git_is_dirty, object_sha256, runtime_manifest, sha256_file

OUTPUT = 'revision/protocol_generalization_descriptor_ensembles.json'
SELECTION = 'revision/protocol_generalization_descriptor_selection.json'
SOURCES = {
    'search': ('generalization_descriptor_search_20261014', '7302f8aee61bb20e600207906adef108b9e17679831d2a4140bdf0d3b27f0e03'),
    'final': ('generalization_descriptor_final_20261014', '7037dd723db82f5e959b7ee645a75afdcaa160d67815f827c4d15b1e8e415263'),
}


def member_average(predictions, seeds, fixed_seeds, support):
    if len(fixed_seeds) != 5 or len(set(fixed_seeds)) != 5 or seeds != fixed_seeds:
        raise ValueError('All five ordered fixed seeds required')
    values = np.stack(predictions).astype(np.float64)
    # Reuse the same values across the requested dimensions so they line up with the entries being
    # compared.
    supported = np.broadcast_to(np.asarray(support, bool), values.shape[1:])
    if not np.isfinite(values[:, supported]).all() or not np.isnan(values[:, ~supported]).all():
        raise ValueError('Finite supported outputs and NaN unsupported outputs required')
    return values, values.mean(0)


def check_audits(root, folder, stage, index, study, tier, seed, selection_hash, bind):
    execution, source = SOURCES[stage]
    snapshot = root / 'revision/executions' / execution
    native_path, local_path = folder / 'native_audit.json', folder / 'local_audit.json'
    native, local = [json.loads(p.read_text()) for p in (native_path, local_path)]
    expected = dict(status='passed', study=study, tier=tier, smoke=False, stage=stage,
                    task=index, seed=seed, protocol_sha256=PROTOCOL_HASH,
                    source_manifest_sha256=source, execution_commit=git_commit(snapshot),
                    auditor_source_manifest_sha256=source, auditor_execution_commit=git_commit(snapshot),
                    script_sha256=sha256_file(snapshot / 'revision/audit_generalization_descriptors.py'),
                    selection_sha256=selection_hash if stage == 'final' else None,
                    readiness_sha256=sha256_file(root / 'revision/results/generalization_training_readiness.json'),
                    test_data_used=False, held_domain_targets_used=False)
    for receipt in (native, local):
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise ValueError('Wrong member audit identity/source: ' + str(folder))
    native_hash = bind(native_path)
    bind(local_path)
    if (not native['native_model_replay'] or local['native_model_replay']
            or local['native_audit_sha256'] != native_hash or local['families'] != native['families']
            or local['task_sha256'] != bind(folder / 'task.json')
            or native['task_sha256'] != local['task_sha256']):
        raise ValueError('Member replay/independent audit bindings changed')
    return local


def compute(root):
    readiness = training_gate(root, require_current_execution=False)
    protocol, _, _ = load_protocol(root)
    selected = json.loads((root / SELECTION).read_text())
    check_selection(selected, protocol)
    bound = {}

    def bind(path, expected=None):
        path = path.resolve()
        # Check where the resolved path points before using it. A relative path can still lead
        # outside the expected directory.
        if not path.is_relative_to(root):
            raise ValueError('Evidence outside V3')
        value = sha256_file(path)
        if expected is not None and value != expected:
            raise ValueError('Changed bound evidence: ' + str(path))
        bound[str(path.relative_to(root))] = value
        return value

    selection_hash = bind(root / SELECTION)
    bind(root / 'revision/protocol_generalization.json', PROTOCOL_HASH)
    bind(root / 'revision/results/generalization_training_readiness.json', selected['readiness_sha256'])
    for name, value in readiness['verified_files_sha256'].items():
        bind(root / name, value)
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root / 'revision/executions' / SOURCES['final'][0] / SELECTION) != selection_hash:
        raise ValueError('Selection differs from final training snapshot')
    for name, value in selected['verified_files_sha256'].items():
        bind(root / name, value)
    for execution, value in SOURCES.values():
        verify_snapshot(root, execution, value)
        if git_is_dirty(root / 'revision/executions' / execution):
            raise ValueError('Dirty member execution')
    task_indices = {stage: {identity: i for i, identity in enumerate(task_map(protocol, stage))} for stage in SOURCES}
    models, receipts = {}, {}
    for study, spec in protocol['studies'].items():
        if not spec['new_training_required']:
            continue
        table, split, fingerprint, _ = load_inner(root, study)
        for name in ('development.parquet', 'split.json', 'data_fingerprint.json', 'preparation.json', 'audit.json', 'label_support.json'):
            bind(root / 'revision/data/generalization' / study / name)
        for tier_row in protocol['descriptor_training']['tiers']:
            tier = tier_row['name']
            families, calibration = {}, None
            for family in protocol['families']:
                choice = next(c for c in selected['selected'] if (c['study'], c['tier'], c['family']) == (study, tier, family))
                y, mask = target_arrays(table.loc[split['val']], family)
                _, train_mask = target_arrays(table.loc[split['train']], family)
                support = train_mask.any((0, 1))
                members, arrays = [], []
                for seed in protocol['seeds']:
                    stage = 'search' if seed == protocol['descriptor_training']['tuning_seed'] else 'final'
                    suffix = choice['setting'] if stage == 'search' else seed
                    index = task_indices[stage][(study, tier, suffix)]
                    folder = root / choice['candidate_path'] if stage == 'search' else root / 'revision/results/generalization_descriptor_final' / study / tier / f'seed{seed}'
                    key = str(folder)
                    if key not in receipts:
                        receipts[key] = check_audits(root, folder, stage, index, study, tier, seed, selection_hash, bind)
                    audit = receipts[key]
                    report_path = folder / family / 'report.json'
                    prediction_path = folder / family / 'validation_predictions.npz'
                    report_hash = bind(report_path, audit['families'][family]['report_sha256'])
                    prediction_hash = bind(prediction_path, audit['families'][family]['prediction_sha256'])
                    report = json.loads(report_path.read_text())
                    if (report['seed'] != seed or report['family'] != family or report['setting'] != choice['parameters']
                            or report['train_ids_sha256'] != object_sha256(split['train'])
                            or report['validation_ids_sha256'] != object_sha256(split['val'])
                            or report['prediction_sha256'] != prediction_hash):
                        raise ValueError('Member selection/identity changed')
                    with np.load(prediction_path, allow_pickle=False) as saved:
                        if saved['molecule_ids'].tolist() != split['val']:
                            raise ValueError('Changed validation IDs/order')
                        raw = None
                        if family in ('peak_logf', 'peak_logwidth'):
                            prefix = 'f_max' if family == 'peak_logf' else 'sigma'
                            raw = np.stack([table.loc[split['val'], [f'{prefix}_{region}_{solvent}' for region in C.REGIONS]].to_numpy(float) for solvent in C.SOLVENTS], axis=1)
                        check_targets(saved['target'], y, family, raw)
                        np.testing.assert_array_equal(saved['mask'], mask)
                        np.testing.assert_array_equal(saved['available'], support)
                        prediction = saved['prediction'].astype(np.float64)
                        nclasses = 4 if family == 'ct' else 2 if family == 'band' else 0
                        if prediction.shape != ((*y.shape, nclasses) if nclasses else y.shape):
                            raise ValueError('Wrong target axes')
                        close(independent_metrics(y, mask, prediction, family, support)[0], report['selection_score'])
                        arrays.append(prediction)
                    members.append(dict(seed=seed, stage=stage, task=index, folder=str((folder / family).relative_to(root)),
                                        report_sha256=report_hash, prediction_sha256=prediction_hash,
                                        model_sha256={fit['model_file']: fit['model_sha256'] for fit in report['fits'] if fit.get('model_file')}))
                supported = support[:, None] if family in ('ct', 'band') else support
                stack, mean = member_average(arrays, [m['seed'] for m in members], protocol['seeds'], supported)
                score, outputs, count = independent_metrics(y, mask, mean, family, support)
                families[family] = dict(setting=choice['setting'], parameters=choice['parameters'], members=members,
                    available_outputs=support.tolist(), training_valid_labels_by_solvent_output=train_mask.sum(0).tolist(),
                    valid_labels_by_solvent_output=mask.sum(0).tolist(), scored_labels=count,
                    validation_score=score, per_output_metric=outputs)
                if family == 'energy':
                    calibration = energy_calibration(stack, y, mask & support[None, None, :])
            models[f'{study}/{tier}'] = dict(study=study, tier=tier, families=families,
                ids_sha256={k: object_sha256(v) for k, v in split.items()}, fingerprint_sha256=object_sha256(fingerprint),
                energy_uncertainty_calibration=calibration)
            print('FROZEN', study, tier, flush=True)
    return finite_json(dict(status='frozen_inner_descriptor_ensembles', models=models, fixed_seeds=protocol['seeds'],
        protocol_sha256=PROTOCOL_HASH, selection_sha256=selection_hash, verified_files_sha256=bound,
        states=30, solvents=list(C.SOLVENTS), scope='inner_validation_only', new_model_inference=False,
        test_data_used=False, held_domain_targets_used=False, test_inference_authorized=False, held_domain_inference_authorized=False,
        aggregation='Five fixed seeds; arithmetic means of regression outputs/class probabilities. Tuning-seed models reused. Unsupported outputs remain unavailable.',
        limits='Inner validation selected settings/stopping and variance scales; not held-domain performance. CT/NTO refer only to qualifying visible transition. Tree energy outliers retained without clipping or member exclusion.'))


def main(args):
    root = args.project_root.resolve()
    out = root / OUTPUT
    source = sha256_file(C.REPO_ROOT / 'source_manifest.json')
    verify_snapshot(root, C.REPO_ROOT.name, source)
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != 'V3_After_Rev' or out.exists() or git_is_dirty(C.REPO_ROOT):
        raise ValueError('New output and clean isolated execution required')
    result = compute(root)
    result.update(execution=C.REPO_ROOT.name, source_manifest_sha256=source, runtime=runtime_manifest(C.REPO_ROOT))
    result['content_sha256'] = object_sha256(result)
    write_json(out, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, required=True)
    main(parser.parse_args())
