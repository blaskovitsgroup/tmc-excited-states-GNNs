import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('topaudit', ROOT / 'revision/audit_topology_training_20261021.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


@pytest.fixture
def records():
    p = ROOT / 'revision/results/cheap_topology_training/supplied_smiles_binary_mean_seed2737188456'
    report, run, init = [json.loads((p / n).read_text()) for n in ('report.json', 'run_manifest.json', 'topology_initialization.json')]
    ckpt = torch.load(p / 'best.pt', map_location='cpu', weights_only=False)
    protocol = json.loads((ROOT / 'revision/protocol_cheap_topology_design.json').read_text())
    cfg = mod.configuration(mod.REMOTE, protocol, init['condition'], report['config']['seed'])
    fingerprint = json.loads((ROOT / 'revision/data/cheap_topology_training/fingerprint.json').read_text())
    return [report, run, init, ckpt, cfg, fingerprint, copy.deepcopy(init['gate']), init['condition'], run['runtime']['git_commit']]


def test_real_selected_record(records):
    assert mod.check_records(*records) == 257


@pytest.mark.parametrize('mutation', ['seed', 'epoch', 'dirty', 'gate', 'test'])
def test_rejects_changed_training_evidence(records, mutation):
    if mutation == 'seed':
        records[0]['config']['seed'] += 1
    elif mutation == 'epoch':
        records[3]['best_epoch'] -= 1
    elif mutation == 'dirty':
        records[1]['runtime']['git_dirty'] = True
    elif mutation == 'gate':
        records[2]['gate']['source_sha256'] = 'wrong'
    else:
        records[2]['test_inference_authorized'] = True
    with pytest.raises((AssertionError, ValueError)):
        mod.check_records(*records)
