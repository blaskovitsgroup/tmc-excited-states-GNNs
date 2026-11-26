"""All completed architecture controls on saved validation predictions only."""

import argparse
from pathlib import Path

from revision.readout_comparison import main as compare

PROTOCOL = "revision/protocol_architecture_comparison.json"
OUTPUT = "revision/results/architecture_comparison_validation"
CONDITIONS = [
    "graph_baseline_mean", "graph_baseline_metal_attention",
    "graph_unatq_mean", "graph_unatq_metal_attention",
    "graph_dnatq_mean", "graph_dnatq_metal_attention",
    "schnet_3d_mean", "painn_3d_mean",
    "graph_baseline_matched_capacity", "graph_unatq_matched_capacity",
    "graph_dnatq_matched_capacity", "schnet_3d_matched_capacity",
    "painn_baseline_fusion_metal_attention", "painn_unatq_fusion_metal_attention",
    "painn_dnatq_fusion_metal_attention",
]
# List the pairs of conditions to compare. Each pair fixes the order of the two models when the
# difference is reported.
CONTRAST_GROUPS = {
    "readout_with_capacity_change": [
        [f"graph_{g}_metal_attention", f"graph_{g}_mean"]
        for g in ("baseline", "unatq", "dnatq")],
    "graph_depth_width_capacity_change": [
        [f"graph_{g}_matched_capacity", f"graph_{g}_metal_attention"]
        for g in ("baseline", "unatq", "dnatq")],
    "graph_attributes_within_readout": [
        [f"graph_{g}_{readout}", f"graph_baseline_{readout}"]
        for readout in ("mean", "metal_attention", "matched_capacity")
        for g in ("unatq", "dnatq")],
    "mean_readout_cross_encoder": [
        [f"{encoder}_3d_mean", f"graph_{g}_mean"]
        for encoder in ("schnet", "painn") for g in ("baseline", "unatq", "dnatq")],
    "coordinate_mean_readout": [["painn_3d_mean", "schnet_3d_mean"]],
    "capacity_matched_cross_encoder": [
        ["schnet_3d_matched_capacity", f"graph_{g}_matched_capacity"]
        for g in ("baseline", "unatq", "dnatq")],
    "hybrid_graph_attributes": [
        [f"painn_{g}_fusion_metal_attention", "painn_baseline_fusion_metal_attention"]
        for g in ("unatq", "dnatq")],
}
# Pass the pairs to the comparison routine in the order defined above.
CONTRASTS = [pair for pairs in CONTRAST_GROUPS.values() for pair in pairs]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    compare(parser.parse_args(), protocol_path=PROTOCOL, output=OUTPUT,
            conditions=CONDITIONS, contrast_pairs=CONTRASTS)
