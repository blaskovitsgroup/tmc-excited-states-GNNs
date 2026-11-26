"""Isolated readout controls using the original encoders and prediction heads."""

import torch
from torch import nn
from torch_geometric.utils import scatter, softmax

from tmqmg_es import config as C
from tmqmg_es.data.geometry import symbol_to_z
from tmqmg_es.data.natqg import feature_dims
from tmqmg_es.models.excitonnet import TMCExcitonNet


def metal_indices(atomic_numbers, batch, n_graphs):
    # Locate the metal atom in each molecule. Batching puts all atoms in one array, so each molecule needs its own index.
    metals = atomic_numbers.new_tensor([symbol_to_z(m) for m in C.TRANSITION_METALS])
    selected = torch.isin(atomic_numbers, metals)
    counts = scatter(selected.long(), batch, dim=0, dim_size=n_graphs, reduce="sum")
    if not bool((counts == 1).all()):
        raise ValueError("Metal-centered readout requires exactly one transition metal per graph")
    indices = torch.arange(len(batch), device=batch.device)[selected]
    result = torch.empty(n_graphs, dtype=torch.long, device=batch.device)
    result[batch[selected]] = indices
    return result


class MolecularReadout(nn.Module):
    """Identical pooling for attributed and geometric atomic representations."""

    def __init__(self, hidden, kind):
        super().__init__()
        if kind not in ("mean", "mean_sum", "metal_attention"):
            raise ValueError("Unknown controlled readout")
        self.kind = kind
        self.out_dim = hidden * {"mean": 1, "mean_sum": 2, "metal_attention": 3}[kind]
        if kind == "metal_attention":
            self.q = nn.Linear(hidden, hidden)
            self.k = nn.Linear(hidden, hidden)
            self.v = nn.Linear(hidden, hidden)

    def forward(self, h, batch, n_graphs, metal_global=None):
        counts = torch.bincount(batch, minlength=n_graphs).to(h.dtype)[:, None]
        if bool((counts == 0).any()):
            raise ValueError("Empty molecular graph")
        summed = h.new_zeros((n_graphs, h.shape[1]))
        # Sum the atom vectors within each molecule, then divide by its atom count to obtain the molecular mean.
        summed.index_add_(0, batch, h)
        mean = summed / counts
        if self.kind == "mean":
            return mean
        if self.kind == "mean_sum":
            return torch.cat([mean, summed], dim=-1)
        if metal_global is None or metal_global.shape != (n_graphs,):
            raise ValueError("Missing metal indices")
        metal = h[metal_global]
        # Use the metal vector to weight the atoms in its own complex. The readout retains the mean, the metal, and this weighted summary.
        query = self.q(metal)[batch]
        alpha = softmax((query * self.k(h)).sum(-1) / h.shape[1]**0.5, batch)
        pooled = h.new_zeros((n_graphs, h.shape[1]))
        pooled.index_add_(0, batch, self.v(h) * alpha[:, None])
        return torch.cat([mean, metal, pooled], dim=-1)


def encode_attributed_nodes(encoder, batch):
    # Same normalization, messages, directions and dropout as the original branch.
    h = encoder.node_in(encoder.node_bn(batch.nq_x))
    edge = encoder.edge_in(encoder.edge_bn(batch.nq_edge_attr)) if batch.nq_edge_attr.numel() else h.new_zeros((batch.nq_edge_index.shape[1], h.shape[1]))
    for layer in encoder.layers:
        h = layer(h, batch.nq_edge_index, edge)
    return encoder.drop(h)


class ReadoutControlledModel(TMCExcitonNet):
    def __init__(self, *, readout_kind, **kwargs):
        if kwargs["backbone"] not in ("schnet", "painn"):
            raise ValueError("Readout controls are restricted to the manuscript architectures")
        super().__init__(**kwargs)
        hidden, cond_dim, dropout = kwargs["hidden"], kwargs["cond_dim"], kwargs["dropout"]
        self.readout_kind = readout_kind
        self.natqg_readout = None
        pooled_dimension = 0
        if self.regime != "G":
            self.readout = MolecularReadout(hidden, readout_kind)
            pooled_dimension += self.readout.out_dim
        if self.natqg is not None:
            self.natqg_readout = MolecularReadout(hidden, readout_kind)
            pooled_dimension += self.natqg_readout.out_dim
        self.cond = nn.Sequential(nn.Linear(pooled_dimension + hidden + 1, cond_dim), nn.SiLU(),
                                  nn.Dropout(dropout), nn.Linear(cond_dim, cond_dim), nn.SiLU())

    def embed(self, batch):
        n_graphs = batch.ptr.numel() - 1
        embeddings = []
        if self.regime != "G":
            h = self.backbone(batch.z, batch.pos, batch.edge_index, batch.batch)
            metal = metal_indices(batch.z, batch.batch, n_graphs) if self.readout_kind == "metal_attention" else None
            embeddings.append(self.readout(h, batch.batch, n_graphs, metal))
        if self.natqg is not None:
            h = encode_attributed_nodes(self.natqg, batch)
            # Identify the graph's own metal; never assume its atom order equals XYZ.
            atomic_numbers = batch.nq_x[:, 0]
            if not torch.equal(atomic_numbers, atomic_numbers.round()):
                raise ValueError("Nonintegral attributed-graph atomic number")
            metal = metal_indices(atomic_numbers.long(), batch.batch, n_graphs) if self.readout_kind == "metal_attention" else None
            embeddings.append(self.natqg_readout(h, batch.batch, n_graphs, metal))
        return torch.cat(embeddings, dim=-1) if len(embeddings) > 1 else embeddings[0]


def build_controlled_model(cfg):
    if (cfg.confirmatory or cfg.study_status not in ("revision_r1_architecture", "revision_r1_generalization")
            or cfg.initial_checkpoint):
        raise ValueError("Controlled architecture requires a new nonconfirmatory revision run")
    node_dim, edge_dim = feature_dims(cfg.natqg_type) if cfg.regime in ("G", "C") else (21, 16)
    return ReadoutControlledModel(readout_kind=cfg.revision_readout, hidden=cfg.hidden,
                                 n_interactions=cfg.n_interactions, cutoff=cfg.cutoff, n_rbf=50,
                                 cond_dim=cfg.cond_dim, n_states=30, dropout=cfg.dropout,
                                 backbone=cfg.backbone, regime=cfg.regime,
                                 natqg_node_dim=node_dim, natqg_edge_dim=edge_dim,
                                 natqg_layers=cfg.natqg_layers, use_ct=cfg.use_ct, use_nto=cfg.use_nto,
                                 use_peak=cfg.use_peak, use_band=cfg.use_band)
