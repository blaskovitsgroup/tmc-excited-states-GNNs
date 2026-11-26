"""Attach unchanged development supervision without constructing geometry."""

import torch

from tmqmg_es.data.dataset import _solvent_targets


def attach_targets(data, row):
    if data.mol_id != row["id"] or float(data.charge.item()) != float(row["charge"]):
        raise ValueError("Graph/target identity or charge mismatch")
    if data.num_nodes != int(row["n_atoms"]):
        raise ValueError("Graph/target atom count mismatch")
    # Reject a graph that already carries targets so a second attachment cannot silently replace its labels.
    if any(key in data for key in ("E", "logf", "ct", "peak_mask", "nto_mask")):
        raise ValueError("Supervision already attached")
    gas, ace = (_solvent_targets(row, solvent) for solvent in ("gasphase", "acetone"))
    result = data.clone()
    for key in ("E", "logf", "peak_E", "peak_f", "band", "sigma", "mfrac"):
        result[key] = torch.tensor([[gas[key], ace[key]]], dtype=torch.float32)
    # Keep validity masks as booleans so a missing reference stays distinguishable from a measured zero.
    for key in ("peak_mask", "ct_mask", "nto_mask"):
        result[key] = torch.tensor([[gas[key], ace[key]]], dtype=torch.bool)
    result.ct = torch.tensor([[gas["ct"], ace["ct"]]], dtype=torch.long)
    result.n_atoms = torch.tensor([data.num_nodes], dtype=torch.long)
    return result
