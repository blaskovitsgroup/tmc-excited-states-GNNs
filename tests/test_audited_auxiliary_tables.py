import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'revision'))
spec = importlib.util.spec_from_file_location('aux_tables', ROOT / 'revision/build_audited_auxiliary_tables.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


@pytest.fixture
def metrics():
    return json.loads((ROOT / 'revision/results/generalization_evaluation/task_070/metrics.json').read_text())


def test_preserves_saved_values(metrics):
    result = mod.extract(metrics, 'acetone')
    assert result['nto_occupied_mae'] == metrics['continuous']['nto']['solvents']['acetone']['by_output'][0]['mae']
    assert result['classification']['ct_model_gated']['n'] == 7424
    assert result['classification']['ct_conditional']['n'] == 3046


@pytest.mark.parametrize('mutation', ['mask', 'nonfinite', 'classes', 'gating'])
def test_rejects_changed_semantics(metrics, mutation):
    if mutation == 'mask':
        metrics['continuous']['nto']['solvents']['acetone']['by_output'][0]['n'] = 7424
    elif mutation == 'nonfinite':
        metrics['continuous']['logf']['solvents']['acetone']['by_output'][0]['mae'] = float('nan')
    elif mutation == 'classes':
        metrics['classification']['ct_classes'].reverse()
    else:
        metrics['classification']['solvents']['acetone']['ct_model_gated']['n'] = 3046
    with pytest.raises(ValueError):
        mod.extract(metrics, 'acetone')


def test_source_hash_guard(tmp_path):
    (tmp_path / 'metrics.json').write_text('{}')
    with pytest.raises(ValueError, match='Changed bound source'):
        mod.checked_read(tmp_path, 'metrics.json', 'wrong')
