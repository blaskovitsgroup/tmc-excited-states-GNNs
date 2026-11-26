import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('model', ['dft', 'xtb'])
def test_cli_selected_model_and_no_overwrite(tmp_path, model):
    output = tmp_path / f'{model}.json'
    command = [sys.executable, str(ROOT / 'tools/predict_xyz.py'),
               str(ROOT / 'predictor_webapp/example.xyz'), '--charge', '0',
               '--model', model, '--output', str(output)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    contents = output.read_bytes()
    result = json.loads(contents)
    assert result['model']['key'] == model
    assert result['molecule']['charge'] == 0
    assert len(result['acetone']['E_eV']) == len(result['gasphase']['E_eV']) == 30
    assert len(result['acetone']['f']) == len(result['gasphase']['f']) == 30
    repeated = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert repeated.returncode != 0
    assert 'Output exists' in repeated.stderr
    assert output.read_bytes() == contents


def test_cli_help():
    completed = subprocess.run([sys.executable, str(ROOT / 'tools/predict_xyz.py'), '--help'],
                               cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0
    assert '--model {dft,xtb}' in completed.stdout
