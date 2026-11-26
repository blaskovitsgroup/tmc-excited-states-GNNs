import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.data import Batch

from revision.cheap_topology_adapter import topology_data
from revision.readout_models import build_controlled_model


def model():
    root = Path(__file__).resolve().parents[1]
    protocol = json.loads((root / "revision/protocol_cheap_topology_design.json").read_text())
    torch.manual_seed(protocol["seeds"][0])
    return build_controlled_model(SimpleNamespace(**protocol["configuration_template"])).eval()


def test_coordinate_free_batch_and_all_heads():
    data = topology_data("synthetic", "N->[Cu+2]<-N", 2)
    assert set(data.keys()) == {"num_nodes", "nq_x", "nq_edge_index",
                                "nq_edge_attr", "charge", "mol_id"}
    batch = Batch.from_data_list([data, data.clone()])
    assert torch.equal(batch.nq_edge_index[:, 16:], data.nq_edge_index + 9)
    with torch.no_grad():
        output = model()(batch)
    for solvent in ("gasphase", "acetone"):
        assert {"band_logits", "ct_logits", "mfrac"} <= set(output[solvent])
        for tensor in output[solvent].values():
            assert tensor.shape[0] == 2
            assert torch.isfinite(tensor).all()
            torch.testing.assert_close(tensor[0], tensor[1])


def test_graph_atom_permutation_preserves_predictions():
    data = topology_data("synthetic", "N->[Cu+2]<-N", 2)
    order = torch.arange(data.num_nodes - 1, -1, -1)
    inverse = torch.argsort(order)
    permuted = data.clone()
    permuted.nq_x = data.nq_x[order]
    permuted.nq_edge_index = inverse[data.nq_edge_index]
    net = model()
    with torch.no_grad():
        a = net(Batch.from_data_list([data]))
        b = net(Batch.from_data_list([permuted]))
    for solvent in ("gasphase", "acetone"):
        for key in a[solvent]:
            torch.testing.assert_close(a[solvent][key], b[solvent][key],
                                       rtol=1e-5, atol=1e-6)
