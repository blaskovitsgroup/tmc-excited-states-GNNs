import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'revision'))
spec = importlib.util.spec_from_file_location('metric_context', ROOT / 'revision/build_audited_metric_context.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


@pytest.fixture
def metrics():
    return json.loads((ROOT / 'revision/results/generalization_evaluation/task_065/metrics.json').read_text())


def test_saved_controls_valid(metrics):
    mod.validate_spectra(metrics['baselines']['spectra'])
    mod.validate_energy(metrics['continuous']['energy']['solvents']['acetone'])
    mod.validate_energy(metrics['baselines']['continuous']['energy']['training_mean']['solvents']['acetone'])


@pytest.mark.parametrize('change', ['sigma', 'support', 'oracle', 'finite'])
def test_changed_spectrum_rejected(metrics, change):
    r = metrics['baselines']['spectra']
    block = r['solvents']['acetone']
    if change == 'sigma':
        r['sigma_eV'] = .235
    elif change == 'support':
        block['scored_n'] = 7423
    elif change == 'oracle':
        del block['curves'][mod.CURVES[2]]
    else:
        block['curves'][mod.CURVES[0]]['iae'] = float('nan')
    with pytest.raises(ValueError):
        mod.validate_spectra(r)


def test_incomplete_states_rejected(metrics):
    r = metrics['continuous']['energy']['solvents']['acetone']
    r['by_output'].pop()
    with pytest.raises(ValueError):
        mod.validate_energy(r)
