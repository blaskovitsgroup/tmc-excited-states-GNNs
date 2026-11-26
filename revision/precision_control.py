"""Diagnose float32 invariance drift without changing trained parameters."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import softmax

from revision.predict_geometry import load_development, condition_data
from revision.geometry_inputs import revision_output
from tmqmg_es import config as C
from tmqmg_es.models.excitonnet import MetalAttentionReadout
from tmqmg_es.train.trainer import TrainConfig, build_model
from tmqmg_es.provenance import sha256_file


class PrecisionReadout(MetalAttentionReadout):
    """Same readout, using h's dtype rather than implicit float32 accumulators."""

    def forward(self, h, batch, ptr, metal_idx):
        metal = h[ptr[:-1] + metal_idx]
        n = ptr.numel() - 1
        counts = (ptr[1:] - ptr[:-1]).clamp(min=1).float()[:, None]
        mean = h.new_zeros(n, h.size(1))
        mean.index_add_(0, batch, h)
        mean = mean / counts
        score = (self.q(metal)[batch] * self.k(h)).sum(-1) / h.size(1) ** 0.5
        weighted = self.v(h) * softmax(score, batch)[:, None]
        attention = h.new_zeros(n, h.size(1))
        attention.index_add_(0, batch, weighted)
        return torch.cat([mean, metal, attention], dim=-1)


@torch.inference_mode()
def main(args):
    table, split = load_development(C.REPO_ROOT)
    # Draw the diagnostic molecules from validation. The final test molecules play no part in this numerical check.
    ids = args.ids or split["val"][:32]
    if not set(ids) <= set(split["val"]):
        raise ValueError("Precision controls must use validation IDs")
    device = torch.device(args.device)
    torch.set_num_threads(2)
    data, _ = condition_data(table, ids, C.XYZ_DIR, C.XYZ_DIR, "dft", 0)
    batch = next(iter(DataLoader(data, batch_size=len(ids)))).to(device)
    ensemble = json.loads((C.REPO_ROOT / "manifests/final_ensemble_manifest.json").read_text())
    report = {"inputs": {"ids": ids, "device": str(device), "script_sha256": sha256_file(Path(__file__))}}
    angle = .731
    # Rotate the same coordinates around the z axis to test how stable the model outputs are under a change of orientation.
    rotation = torch.tensor([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]], dtype=torch.float64, device=device)
    for name in ("schnet_3d", "painn_3d"):
        members = []
        for member in ensemble["models"][name]["members"]:
            path = C.REPO_ROOT / member["artifact"]
            assert sha256_file(path) == member["artifact_sha256"]
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            cfg = TrainConfig(**ckpt["cfg"])
            model = build_model(cfg).eval().to(device)
            model.load_state_dict(ckpt["model"], strict=True)
            original = model(batch)
            repeated = model(batch)
            repeat_differences = {f"{s}_{h}": float((original[s][h] - repeated[s][h]).abs().max()) for s in C.SOLVENTS for h in original[s]}
            readout = PrecisionReadout(cfg.hidden).to(device).eval()
            readout.load_state_dict(model.readout.state_dict(), strict=True)
            h = model.backbone(batch.z, batch.pos, batch.edge_index, batch.batch).cpu()
            cpu_batch = batch.clone().cpu()
            old_cpu, new_cpu = copy.deepcopy(model.readout).cpu(), copy.deepcopy(readout).cpu()
            readout_args = (h, cpu_batch.batch, cpu_batch.ptr, cpu_batch.metal_idx)
            torch.testing.assert_close(old_cpu(*readout_args), new_cpu(*readout_args), atol=0, rtol=0)
            model.readout = readout
            model = model.double()
            double_batch = batch.clone().apply(lambda t: t.double() if t.is_floating_point() else t)
            moved = double_batch.clone()
            moved.pos = double_batch.pos @ rotation + torch.tensor([2.3, -1.7, .9], device=device, dtype=torch.float64)
            direct, rotated = model(double_batch), model(moved)
            differences = {}
            for solvent in C.SOLVENTS:
                for head in direct[solvent]:
                    a, b = direct[solvent][head], rotated[solvent][head]
                    torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
                    differences[f"{solvent}_{head}"] = float((a - b).abs().max())
            members.append({"seed": member["seed"], "maximum_double_precision_differences": differences,
                            "same_input_float32_repeat_differences": repeat_differences,
                            "dtype_safe_readout_cpu_bitwise_equal": True})
        report[name] = members
    path = revision_output(args.out)
    if path.exists():
        raise RuntimeError("Refusing overwrite")
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=C.REPO_ROOT / "revision/results/precision_control.json")
    main(parser.parse_args())
