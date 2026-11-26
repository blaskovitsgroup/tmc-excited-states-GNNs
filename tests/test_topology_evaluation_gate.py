import runpy
from pathlib import Path
import pytest

gate=runpy.run_path(str(Path(__file__).resolve().parents[1]/'revision/run_topology_evaluation_20261021.py'))['authorization_gate']


def valid():
    return dict(status='authorized',protocol_sha256='abc',ids_sha256='def',
        human_message='Explicit scoped approval',scope='two_topology_ensembles_original_test_7136',
        not_fresh_holdout_acknowledged=True)


def test_scoped_authorization(): gate(valid(),'abc','def')


@pytest.mark.parametrize('field', ['status','protocol_sha256','ids_sha256','human_message','scope','not_fresh_holdout_acknowledged'])
def test_incomplete_authorization_rejected(field):
    auth=valid(); del auth[field]
    with pytest.raises(ValueError): gate(auth,'abc','def')
