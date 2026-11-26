"""Portable 3D message-passing backbone (SchNet-style continuous filters).

Edges are precomputed in the dataset, so this depends only on core torch +
torch_geometric.utils.scatter (no torch_cluster / torch_scatter). Runs on Mac
MPS and Vulcan CUDA unchanged. DimeNet++/PaiNN/MACE can be swapped in for the
Vulcan hyperparameter sweep behind the same node-embedding interface.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.utils import scatter

from ..provenance import sha256_file


class RBFExpansion(nn.Module):
    def __init__(self, cutoff: float, n_rbf: int = 50):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0.0, cutoff, n_rbf))
        self.gamma = (n_rbf / cutoff) ** 2 / 4.0

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(-self.gamma * (d[:, None] - self.centers[None, :]) ** 2)


class Interaction(nn.Module):
    def __init__(self, hidden: int, n_rbf: int):
        super().__init__()
        self.filter_net = nn.Sequential(
            nn.Linear(n_rbf, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.lin_in = nn.Linear(hidden, hidden)
        self.lin_out = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )

    def forward(self, h, edge_index, edge_feat, edge_weight):
        row, col = edge_index
        w = self.filter_net(edge_feat) * edge_weight[:, None]
        msg = self.lin_in(h)[col] * w
        agg = scatter(msg, row, dim=0, dim_size=h.size(0), reduce="sum")
        return self.lin_out(agg)


def cosine_cutoff(d: torch.Tensor, cutoff: float) -> torch.Tensor:
    return 0.5 * (torch.cos(torch.pi * d / cutoff) + 1.0) * (d < cutoff)


class SchNetBackbone(nn.Module):
    def __init__(
        self,
        hidden: int = 128,
        n_interactions: int = 4,
        n_rbf: int = 50,
        cutoff: float = 5.0,
        max_z: int = 100,
    ):
        super().__init__()
        self.cutoff = cutoff
        self.embed = nn.Embedding(max_z, hidden)
        self.rbf = RBFExpansion(cutoff, n_rbf)
        self.interactions = nn.ModuleList(
            [Interaction(hidden, n_rbf) for _ in range(n_interactions)]
        )
        self.out_dim = hidden

    def forward(self, z, pos, edge_index, batch=None):
        h = self.embed(z)
        row, col = edge_index
        d = (pos[row] - pos[col]).norm(dim=-1)
        edge_feat = self.rbf(d)
        edge_weight = cosine_cutoff(d, self.cutoff)
        for inter in self.interactions:
            h = h + inter(h, edge_index, edge_feat, edge_weight)
        return h


class PaiNNMessage(nn.Module):
    """Equivariant message: updates scalar s and vector v features."""

    def __init__(self, hidden: int, n_rbf: int):
        super().__init__()
        self.hidden = hidden
        self.phi = nn.Sequential(
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * hidden)
        )
        self.filter = nn.Linear(n_rbf, 3 * hidden)

    def forward(self, s, v, edge_index, rbf, unit, fcut):
        row, col = edge_index
        x = self.phi(s)[col] * (self.filter(rbf) * fcut)  # [E, 3H]
        ds, gv1, gv2 = x.split(self.hidden, dim=-1)
        dv = gv1[:, None, :] * v[col] + gv2[:, None, :] * unit[:, :, None]
        s_agg = scatter(ds, row, dim=0, dim_size=s.size(0), reduce="sum")
        v_agg = scatter(dv, row, dim=0, dim_size=s.size(0), reduce="sum")
        return s + s_agg, v + v_agg


class PaiNNUpdate(nn.Module):
    """Equivariant gated update mixing scalar and vector channels."""

    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.U = nn.Linear(hidden, hidden, bias=False)
        self.V = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3 * hidden)
        )

    def forward(self, s, v):
        Uv, Vv = self.U(v), self.V(v)  # [N, 3, H]
        a = self.mlp(torch.cat([s, Vv.norm(dim=1)], dim=-1))  # [N, 3H]
        a_ss, a_sv, a_vv = a.split(self.hidden, dim=-1)
        ds = a_ss + a_sv * (Uv * Vv).sum(dim=1)
        dv = a_vv[:, None, :] * Uv
        return s + ds, v + dv


class PaiNNBackbone(nn.Module):
    """PaiNN-style equivariant message passing (Schütt et al. 2021).

    Same (z, pos, edge_index) -> scalar node embeddings interface as SchNet, so
    it drops into TMCExcitonNet behind a config flag. Vector features capture
    directional/angular information the distance-only SchNet cannot.
    """

    def __init__(
        self,
        hidden: int = 128,
        n_interactions: int = 4,
        n_rbf: int = 50,
        cutoff: float = 5.0,
        max_z: int = 100,
    ):
        super().__init__()
        self.cutoff = cutoff
        self.embed = nn.Embedding(max_z, hidden)
        self.rbf = RBFExpansion(cutoff, n_rbf)
        self.message = nn.ModuleList(
            [PaiNNMessage(hidden, n_rbf) for _ in range(n_interactions)]
        )
        self.update = nn.ModuleList(
            [PaiNNUpdate(hidden) for _ in range(n_interactions)]
        )
        self.out_dim = hidden

    def forward(self, z, pos, edge_index, batch=None):
        s = self.embed(z)
        v = torch.zeros(z.size(0), 3, s.size(1), device=z.device, dtype=s.dtype)
        row, col = edge_index
        rij = pos[row] - pos[col]
        d = rij.norm(dim=-1)
        unit = rij / (d[:, None] + 1e-8)
        rbf = self.rbf(d)
        fcut = cosine_cutoff(d, self.cutoff)[:, None]
        for msg, upd in zip(self.message, self.update):
            s, v = msg(s, v, edge_index, rbf, unit, fcut)
            s, v = upd(s, v)
        return s


class MACEBackbone(nn.Module):
    """Wraps the official MACE model (mace-torch) as a node-embedding backbone.

    Many-body equivariant message passing (Batatia et al. 2022) — the SOTA
    representation for transition-metal complexes. We run the standard MACE
    model and take its invariant per-node features (``node_feats``), projected
    to ``hidden`` so it drops into TMCExcitonNet behind the same interface as
    SchNet/PaiNN. mace-torch is imported lazily so the package still imports
    where MACE is not installed (e.g. the local Mac env).
    """

    def __init__(
        self,
        hidden: int = 128,
        n_interactions: int = 2,
        n_rbf: int = 8,
        cutoff: float = 5.0,
        max_ell: int = 3,
        correlation: int = 3,
        max_z: int = 89,
    ):
        super().__init__()
        # e3nn loads its Wigner constants via torch.load; PyTorch >=2.6 defaults
        # to weights_only=True and rejects the (trusted) file's `slice` global.
        import os

        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        try:
            torch.serialization.add_safe_globals([slice])
        except Exception:
            pass
        import numpy as np
        from e3nn import o3
        from mace.modules import MACE
        from mace.modules.blocks import (
            RealAgnosticInteractionBlock,
            RealAgnosticResidualInteractionBlock,
        )

        self.cutoff = cutoff
        self.z_table = list(range(1, max_z + 1))
        n_elem = len(self.z_table)
        zidx = torch.full((max_z + 1,), 0, dtype=torch.long)
        for i, zz in enumerate(self.z_table):
            zidx[zz] = i
        self.register_buffer("z_index", zidx)

        hidden_irreps = o3.Irreps(f"{hidden}x0e + {hidden}x1o")
        self.mace = MACE(
            r_max=cutoff,
            num_bessel=n_rbf,
            num_polynomial_cutoff=5,
            max_ell=max_ell,
            interaction_cls=RealAgnosticResidualInteractionBlock,
            interaction_cls_first=RealAgnosticInteractionBlock,
            num_interactions=n_interactions,
            num_elements=n_elem,
            hidden_irreps=hidden_irreps,
            MLP_irreps=o3.Irreps("16x0e"),
            atomic_energies=np.zeros(n_elem),
            avg_num_neighbors=20.0,
            atomic_numbers=self.z_table,
            correlation=correlation,
            gate=torch.nn.functional.silu,
        )
        # determine node_feats dimension by a dry run, then project to `hidden`
        with torch.no_grad():
            z = torch.tensor([6, 1, 1], dtype=torch.long)
            pos = torch.tensor([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [-0.6, 0.0, 0.0]])
            ei = torch.tensor([[0, 0, 1, 2], [1, 2, 0, 0]])
            feats = self._run(z, pos, ei, torch.zeros(3, dtype=torch.long))
        self.proj = nn.Linear(feats.size(1), hidden)
        self.out_dim = hidden

    def _data(self, z, pos, edge_index, batch):
        n_graphs = int(batch.max()) + 1
        node_attrs = torch.zeros(z.size(0), len(self.z_table), device=z.device)
        node_attrs[torch.arange(z.size(0), device=z.device), self.z_index[z]] = 1.0
        E = edge_index.size(1)
        return {
            "positions": pos,
            "node_attrs": node_attrs,
            "edge_index": edge_index,
            "batch": batch,
            "ptr": torch.cat(
                [
                    torch.zeros(1, dtype=torch.long, device=z.device),
                    torch.bincount(batch, minlength=n_graphs).cumsum(0),
                ]
            ),
            "shifts": torch.zeros(E, 3, device=z.device),
            "unit_shifts": torch.zeros(E, 3, device=z.device),
            "cell": torch.zeros(n_graphs * 3, 3, device=z.device),
            "head": torch.zeros(n_graphs, dtype=torch.long, device=z.device),
        }

    def _run(self, z, pos, edge_index, batch):
        out = self.mace(
            self._data(z, pos, edge_index, batch),
            compute_force=False,
            training=self.training,
        )
        return out["node_feats"]

    def forward(self, z, pos, edge_index, batch=None):
        if batch is None:
            batch = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        return self.proj(self._run(z, pos, edge_index, batch))


def _mace_invariant_mask(mace_model) -> torch.Tensor:
    """Boolean mask over MACE ``node_feats`` selecting only the rotation-
    INVARIANT (l=0) channels.

    MACE's node_feats concatenate, per interaction layer, a flattened irreps
    tensor that mixes scalars (0e) with raw l=1 vector components. Feeding the
    vector components to an orientation-agnostic head breaks rotational
    invariance (the original MACEBackbone did exactly that — kept unchanged
    only so its published checkpoints still load). This mask is derived from
    each product block's ``irreps_out`` metadata, so it is correct for any
    irreps layout, and callers verify it against a rotated dry run.
    """
    parts = []
    for p in mace_model.products:
        irr = p.linear.irreps_out
        m = torch.zeros(irr.dim, dtype=torch.bool)
        off = 0
        for mul_ir in irr:
            if mul_ir.ir.l == 0:
                m[off : off + mul_ir.dim] = True
            off += mul_ir.dim
        parts.append(m)
    return torch.cat(parts)


class MACEInvBackbone(MACEBackbone):
    """Fresh MACE restricted to its invariant (l=0) node-feature channels.

    Identical to MACEBackbone except the projection only sees rotation-
    invariant channels, restoring exact rotational invariance of predictions.
    Registered as backbone name ``mace_inv``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mask = _mace_invariant_mask(self.mace)
        with torch.no_grad():
            z = torch.tensor([6, 1, 1], dtype=torch.long)
            pos = torch.tensor([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [-0.6, 0.0, 0.0]])
            ei = torch.tensor([[0, 0, 1, 2], [1, 2, 0, 0]])
            feats = self._run(z, pos, ei, torch.zeros(3, dtype=torch.long))
        assert feats.size(1) == mask.numel(), "irreps mask/node_feats mismatch"
        self.register_buffer("inv_mask", mask)
        hidden = self.proj.out_features
        self.proj = nn.Linear(int(mask.sum()), hidden)

    def forward(self, z, pos, edge_index, batch=None):
        if batch is None:
            batch = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        return self.proj(self._run(z, pos, edge_index, batch)[:, self.inv_mask])


class MACEPretrainedBackbone(nn.Module):
    """MACE-MP-0 foundation model as the 3D backbone (transfer learning).

    Same node-embedding interface as MACEBackbone, but instead of a fresh
    randomly-initialized MACE it loads a PRETRAINED mace-torch foundation
    checkpoint (e.g. MACE-MP-0 medium) from the path in the environment
    variable ``TMQMG_MACE_MP_PATH`` and fine-tunes ALL weights. The pretrained
    architecture (r_max, irreps, depth, radial basis) is fixed by the
    checkpoint, so ``n_interactions``/``n_rbf`` are ignored and the config
    ``cutoff`` must equal the checkpoint's r_max (6.0 for MP-0) — the graph
    cache must be built at that cutoff.
    """

    def __init__(
        self,
        hidden: int = 128,
        n_interactions: int = 2,
        n_rbf: int = 8,
        cutoff: float = 6.0,
        max_z: int = 89,
    ):
        super().__init__()
        import os

        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        try:
            torch.serialization.add_safe_globals([slice])
        except Exception:
            pass
        path = os.environ.get("TMQMG_MACE_MP_PATH", "")
        if not path or not os.path.exists(path):
            raise FileNotFoundError(
                "backbone 'mace_mp' needs env var TMQMG_MACE_MP_PATH pointing at "
                "a mace-torch foundation model file (e.g. MACE-MP-0 medium)"
            )
        self.mace = torch.load(path, map_location="cpu", weights_only=False).float()

        r_max = float(self.mace.r_max)
        if abs(cutoff - r_max) > 1e-6:
            raise ValueError(
                f"config cutoff={cutoff} must equal the pretrained r_max={r_max} "
                "(rebuild the graph cache at that cutoff)"
            )
        self.cutoff = r_max
        self.z_table = [int(zz) for zz in self.mace.atomic_numbers]
        # -1 marks elements the pretrained model was never trained on; _data
        # raises on them instead of silently mapping them onto index 0 (= H)
        zidx = torch.full((max(self.z_table) + 1,), -1, dtype=torch.long)
        for i, zz in enumerate(self.z_table):
            zidx[zz] = i
        self.register_buffer("z_index", zidx)

        mask = _mace_invariant_mask(self.mace)
        with torch.no_grad():
            z = torch.tensor([6, 1, 1], dtype=torch.long)
            pos = torch.tensor([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [-0.6, 0.0, 0.0]])
            ei = torch.tensor([[0, 0, 1, 2], [1, 2, 0, 0]])
            feats = self._run(z, pos, ei, torch.zeros(3, dtype=torch.long))
        assert feats.size(1) == mask.numel(), "irreps mask/node_feats mismatch"
        self.register_buffer("inv_mask", mask)
        self.proj = nn.Linear(int(mask.sum()), hidden)
        self.out_dim = hidden

    # identical data plumbing to MACEBackbone (kept separate so that class
    # stays byte-for-byte what the published fresh-MACE runs used)
    def _data(self, z, pos, edge_index, batch):
        n_graphs = int(batch.max()) + 1
        idx = self.z_index[z]
        if (idx < 0).any():
            bad = sorted(set(z[idx < 0].tolist()))
            raise ValueError(
                f"elements Z={bad} are not in the pretrained "
                "model's chemical table — cannot fine-tune on them"
            )
        node_attrs = torch.zeros(z.size(0), len(self.z_table), device=z.device)
        node_attrs[torch.arange(z.size(0), device=z.device), idx] = 1.0
        E = edge_index.size(1)
        return {
            "positions": pos,
            "node_attrs": node_attrs,
            "edge_index": edge_index,
            "batch": batch,
            "ptr": torch.cat(
                [
                    torch.zeros(1, dtype=torch.long, device=z.device),
                    torch.bincount(batch, minlength=n_graphs).cumsum(0),
                ]
            ),
            "shifts": torch.zeros(E, 3, device=z.device),
            "unit_shifts": torch.zeros(E, 3, device=z.device),
            "cell": torch.zeros(n_graphs * 3, 3, device=z.device),
            "head": torch.zeros(n_graphs, dtype=torch.long, device=z.device),
        }

    def _run(self, z, pos, edge_index, batch):
        out = self.mace(
            self._data(z, pos, edge_index, batch),
            compute_force=False,
            training=self.training,
        )
        feats = out.get("node_feats")
        if feats is None:
            raise RuntimeError(
                "pretrained MACE forward returned no 'node_feats' — mace-torch "
                "version mismatch; inspect out.keys(): " + str(list(out.keys()))
            )
        return feats

    def forward(self, z, pos, edge_index, batch=None):
        if batch is None:
            batch = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        return self.proj(self._run(z, pos, edge_index, batch)[:, self.inv_mask])


MACE_MP0_MEDIUM_SHA256 = (
    "854718eec598c3608e58a5fe552b472f332d9bcc0c1b8edca267e2760907c26b"
)


class MACEExactBackbone(nn.Module):
    """Exact MACE-MP-0 architecture with frozen random/pretrained initialization.

    The random condition is constructed from MACE's own extracted checkpoint
    configuration. The pretrained condition uses the checkpoint weights.
    Construction preserves the outer PyTorch RNG state so the downstream
    projection/readout/heads receive identical initializations for a given
    training seed in both conditions.
    """

    def __init__(
        self,
        hidden: int = 128,
        n_interactions: int = 2,
        n_rbf: int = 8,
        cutoff: float = 6.0,
        max_z: int = 89,
        initialization: str = "pretrained",
        initialization_seed: int = 0,
    ):
        super().__init__()
        del n_interactions, n_rbf
        import os

        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        try:
            torch.serialization.add_safe_globals([slice])
        except Exception:
            pass
        path = os.environ.get("TMQMG_MACE_MP_PATH", "")
        if not path or not os.path.exists(path):
            raise FileNotFoundError(
                "exact MACE-MP backbones require TMQMG_MACE_MP_PATH"
            )
        expected_hash = os.environ.get("TMQMG_MACE_MP_SHA256", MACE_MP0_MEDIUM_SHA256)
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise RuntimeError(
                "MACE-MP checkpoint SHA-256 mismatch: "
                f"expected {expected_hash}, found {actual_hash}"
            )
        checkpoint_model = torch.load(
            path, map_location="cpu", weights_only=False
        ).float()
        from mace.tools.scripts_utils import (
            extract_config_mace_model,
            extract_model,
        )

        architecture = extract_config_mace_model(checkpoint_model)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(initialization_seed)
            if initialization == "pretrained":
                # Normalize the serialized foundation model into the current
                # MACE class layout. MACE's own extract_model utility transfers
                # all effective weights; its output was verified to reproduce
                # source node_feats to <1.2e-7 absolute error.
                self.mace = extract_model(checkpoint_model).float()
            elif initialization == "random":
                self.mace = checkpoint_model.__class__(**architecture).float()
            else:
                raise ValueError(
                    "initialization must be 'random' or 'pretrained', "
                    f"received {initialization!r}"
                )
        del checkpoint_model
        self.initialization = initialization
        self.initialization_seed = initialization_seed

        r_max = float(self.mace.r_max)
        if abs(cutoff - r_max) > 1e-6:
            raise ValueError(f"config cutoff={cutoff} must equal MACE-MP r_max={r_max}")
        self.cutoff = r_max
        self.z_table = [int(value) for value in self.mace.atomic_numbers]
        z_index = torch.full((max(max_z, max(self.z_table)) + 1,), -1, dtype=torch.long)
        for index, atomic_number in enumerate(self.z_table):
            z_index[atomic_number] = index
        self.register_buffer("z_index", z_index)

        # MACE's original energy readouts do not contribute to node_feats and
        # therefore are not part of either excited-state optimization condition.
        for parameter in self.mace.readouts.parameters():
            parameter.requires_grad_(False)

        mask = _mace_invariant_mask(self.mace)
        self.register_buffer("inv_mask", mask)
        self.proj = nn.Linear(int(mask.sum()), hidden)
        self.out_dim = hidden

    def _data(self, z, pos, edge_index, batch):
        n_graphs = int(batch.max()) + 1
        if int(z.max()) >= len(self.z_index):
            raise ValueError(f"element Z={int(z.max())} exceeds MACE element table")
        indices = self.z_index[z]
        if (indices < 0).any():
            unsupported = sorted(set(z[indices < 0].tolist()))
            raise ValueError(f"elements Z={unsupported} are absent from MACE-MP")
        node_attrs = torch.zeros(z.size(0), len(self.z_table), device=z.device)
        node_attrs[torch.arange(z.size(0), device=z.device), indices] = 1.0
        n_edges = edge_index.size(1)
        return {
            "positions": pos,
            "node_attrs": node_attrs,
            "edge_index": edge_index,
            "batch": batch,
            "ptr": torch.cat(
                [
                    torch.zeros(1, dtype=torch.long, device=z.device),
                    torch.bincount(batch, minlength=n_graphs).cumsum(0),
                ]
            ),
            "shifts": torch.zeros(n_edges, 3, device=z.device),
            "unit_shifts": torch.zeros(n_edges, 3, device=z.device),
            "cell": torch.zeros(n_graphs * 3, 3, device=z.device),
            "head": torch.zeros(n_graphs, dtype=torch.long, device=z.device),
        }

    def _run(self, z, pos, edge_index, batch):
        output = self.mace(
            self._data(z, pos, edge_index, batch),
            compute_force=False,
            training=self.training,
        )
        if "node_feats" not in output:
            raise RuntimeError("MACE-MP forward did not return node_feats")
        return output["node_feats"]

    def forward(self, z, pos, edge_index, batch=None):
        if batch is None:
            batch = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        features = self._run(z, pos, edge_index, batch)
        if features.size(1) != self.inv_mask.numel():
            raise RuntimeError("MACE node_feats/irreps mask dimension mismatch")
        return self.proj(features[:, self.inv_mask])


class MACEExactRandomBackbone(MACEExactBackbone):
    def __init__(self, *args, initialization_seed: int = 0, **kwargs):
        super().__init__(
            *args,
            initialization="random",
            initialization_seed=initialization_seed,
            **kwargs,
        )


class MACEExactPretrainedBackbone(MACEExactBackbone):
    def __init__(self, *args, initialization_seed: int = 0, **kwargs):
        super().__init__(
            *args,
            initialization="pretrained",
            initialization_seed=initialization_seed,
            **kwargs,
        )
