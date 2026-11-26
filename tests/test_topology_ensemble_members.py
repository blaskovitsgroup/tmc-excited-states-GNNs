import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('topology_ensemble_audit',Path(__file__).resolve().parents[1]/'revision/audit_topology_ensembles_20261021.py')
module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

def test_complete_members():
    module.verify_members([dict(seed=i) for i in range(5)],list(range(5)))

@pytest.mark.parametrize('members',[[0,1,2],[0,1,2,3,3],[4,3,2,1,0],[0,1,2,3,99]])
def test_incomplete_or_changed_members(members):
    with pytest.raises(ValueError): module.verify_members([dict(seed=i) for i in members],list(range(5)))
