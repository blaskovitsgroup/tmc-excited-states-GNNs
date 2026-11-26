import pandas as pd
import pytest

from revision import prepare_cheap_topology_training as preparation
from revision.cheap_topology_adapter import topology_data


def test_dataset_order_guard():
    graph = topology_data("A", "N->[Cu+2]<-N", 2)
    with pytest.raises(ValueError, match="order"):
        preparation.validate_dataset({"train": [graph]}, pd.DataFrame(), {"train": ["B"]})


@pytest.mark.parametrize("bad", [False, True])
def test_tensor_validation_independent_of_label_auditor(monkeypatch, bad):
    graph = topology_data("A", "N->[Cu+2]<-N", 2)
    if bad:
        graph.nq_edge_index[0, 0] = graph.num_nodes
    calls = []
    monkeypatch.setattr(preparation, "target_arrays", lambda table, family: None)
    monkeypatch.setattr(preparation, "audit_targets", lambda *args: calls.append(1))
    datasets = {"train": [graph], "val": [graph.clone()]}
    parts = {"train": ["A"], "val": ["A"]}
    table = pd.DataFrame(index=["A"])
    if bad:
        with pytest.raises(ValueError, match="Invalid graph"):
            preparation.validate_dataset(datasets, table, parts)
    else:
        preparation.validate_dataset(datasets, table, parts)
        assert len(calls) == 2
