import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'revision'))
import build_audited_peak_tables as mod


@pytest.fixture
def metrics():
    return json.loads((ROOT / 'revision/results/generalization_evaluation/task_065/metrics.json').read_text())


def test_saved_values_and_negative_r2_preserved(metrics):
    result = mod.extract(metrics, 'acetone')
    assert result[2]['peak_energy']['r2'] < 0
    assert result[2]['n'] == 52
    for j in range(3):
        for family in mod.FAMILIES:
            assert result[j][family] == metrics['continuous'][family]['solvents']['acetone']['by_output'][j]


@pytest.mark.parametrize('mutation', ['count', 'support', 'order', 'finite', 'negative'])
def test_rejects_bad_summary(metrics, mutation):
    r = metrics['continuous']['peak_logwidth']
    if mutation == 'count':
        r['scored_counts'][1][2] -= 1
    elif mutation == 'support':
        r['training_support'][1][2] = False
    elif mutation == 'order':
        r['solvents']['acetone']['by_output'].reverse()
    elif mutation == 'finite':
        r['solvents']['acetone']['by_output'][0]['mae'] = float('nan')
    else:
        r['solvents']['acetone']['by_output'][0]['mae'] = -1
    with pytest.raises(ValueError):
        mod.extract(metrics, 'acetone')
