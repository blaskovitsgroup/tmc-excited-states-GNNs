"""Observe a preserved failed evaluation using unchanged frozen inference code.

No training, scoring, clipping, member replacement or original-output writes.
Submit only after reconciling scheduler/receipts and reviewing this observer.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def main(task_id):
    root = Path(__file__).resolve().parents[1]
    if root != Path('/scratch/ismael/V3_After_Rev') or task_id not in (15, 30):
        raise ValueError('Diagnostic restricted to the two preserved Vulcan failures')
    snapshot = root / 'revision/executions/generalization_final_evaluation_20261020'
    sys.path.insert(0, str(snapshot))
    import torch
    from revision import generalization_neural_predict as predictor
    from revision.freeze_descriptor_ensembles import verify_snapshot
    from revision.generalization_evaluation_gate import require_authorization
    from revision.generalization_neural_adapter_smoke import source_gate
    from revision.generalization_outer_graphs import load_outer_graphs
    from revision.run_generalization_evaluation import training_support, load_constants
    from tmqmg_es import config as C
    from tmqmg_es.provenance import git_is_dirty, runtime_manifest, sha256_file
    from tmqmg_es.train.trainer import TrainConfig, set_reproducible_seed

    # Load the failure observer separately so the replay can inspect outputs from the frozen training code.
    spec = importlib.util.spec_from_file_location('failure_observer', root / 'revision/neural_failure_diagnostics.py')
    observer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(observer)
    if C.REPO_ROOT.resolve() != snapshot or git_is_dirty(snapshot):
        raise ValueError('Not the clean authorized frozen implementation')
    source = sha256_file(snapshot / 'source_manifest.json')
    verify_snapshot(root, snapshot.name, source)
    authorization = 'revision/generalization_evaluation_authorization_20261020.json'
    task, cohort = require_authorization(root, task_id, authorization, source)
    source_gate(root, task)
    if task['kind'] != 'generalization_neural':
        raise ValueError('Unexpected task kind')
    original = root / f'revision/results/generalization_evaluation/task_{task_id:03d}/failure.json'
    failure = json.loads(original.read_text())
    # Check which constraint failed in the recorded run before diagnosing this task.
    expected = {15: 'Neural energy validity/order bound violated', 30: 'Neural output constraint violated'}[task_id]
    if failure['task_id'] != task_id or expected not in failure['traceback']:
        raise ValueError('Original failure evidence differs')
    original_hash = sha256_file(original)
    auth = json.loads((root / authorization).read_text())
    ready = json.loads((root / auth['readiness_file']).read_text())
    input_file = ready['task_input_manifests'][str(task_id)]
    if input_file not in ready['evidence_sha256']:
        raise ValueError('Unbound input manifest')
    plan = predictor.frozen_task(root, task)
    out = root / f'revision/results/final_failure_diagnostics_20261020/task_{task_id:03d}'
    out.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        with (out / name).open('x') as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')

    record = dict(task_id=task_id, status='started', source_manifest_sha256=source,
        authorization_sha256=sha256_file(root / authorization), original_failure_sha256=original_hash,
        observer_sha256={str(p.relative_to(root)): sha256_file(p) for p in
                         [Path(__file__).resolve(), root / 'revision/neural_failure_diagnostics.py']},
        runtime=runtime_manifest(snapshot), new_fitting=False, new_scoring=False,
        original_evaluation_replaced=False, member_records=[], violating_batches=[])
    save('started.json', record)
    original_loader = predictor.load_member

    def load_observed(*args, **kwargs):
        model, cfg, member = original_loader(*args, **kwargs)
        record['member_records'].append(member)
        observer.attach_observer(model, member['seed'], len(record['member_records']) - 1,
                                 out, save, record['violating_batches'])
        return model, cfg, member

    try:
        fitted = load_constants(root, task)
        support = training_support(fitted, False)
        _, report, _, _ = predictor.member_records(root, task, 0)
        cfg = TrainConfig(**report['config'])
        graphs, table, _, _, inputs = load_outer_graphs(root, task_id, authorization, source, cfg, input_file)
        del table
        save('input_receipt.json', inputs)
        set_reproducible_seed(plan['seeds'][0])
        predictor.load_member = load_observed
        predictor.predict_ensemble(root, task, graphs, cohort['ids'], support, torch.device('cuda'))
        record['status'] = 'original_failure_not_reproduced_requires_review'
    except Exception as exc:
        record.update(exception_type=type(exc).__name__, exception=str(exc), traceback=traceback.format_exc())
        record['status'] = ('original_failure_reproduced_pending_independent_audit'
                            if str(exc) == expected and record['violating_batches']
                            else 'diagnostic_failed_or_different_failure_preserved')
    finally:
        predictor.load_member = original_loader
        record['original_failure_unchanged'] = sha256_file(original) == original_hash
        record['output_sha256'] = {p.name: sha256_file(p) for p in out.iterdir() if p.is_file()}
        save('receipt.json', record)
    if record['status'] != 'original_failure_reproduced_pending_independent_audit' or not record['original_failure_unchanged']:
        raise RuntimeError(record['status'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=int, required=True, choices=(15, 30))
    main(parser.parse_args().task)
