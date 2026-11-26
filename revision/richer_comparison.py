"""Descriptive richer-descriptor versus neural saved-validation comparison."""

import argparse
from pathlib import Path

from revision.original_anchor_comparison import load_condition as load_neural
from revision.readout_comparison import main as compare
from revision.richer_comparison_inputs import load_condition as load_descriptor, member_summary

PROTOCOL = "revision/protocol_richer_comparison.json"
OUTPUT = "revision/results/richer_comparison_validation"
TIERS = ["geometry", "geometry_smiles", "structure", "structure_nbo", "structure_nbo_gs"]
MODES = ["separate", "shared_flag"]
DESCRIPTORS = [f"{tier}_{mode}" for tier in TIERS for mode in MODES]
NEURAL = ["original_painn_3d", "original_schnet_3d", "graph_unatq_matched_capacity"]
CONDITIONS = DESCRIPTORS + NEURAL
# List the pairs of conditions to compare. Each pair fixes the order of the two models when the
# difference is reported.
CONTRAST_GROUPS = {
    "descriptor_minus_neural": [[d, n] for d in DESCRIPTORS for n in NEURAL],
    "shared_minus_separate": [[f"{t}_shared_flag", f"{t}_separate"] for t in TIERS],
    "successive_feature_tiers": [[f"{b}_{m}", f"{a}_{m}"]
                                 for a, b in zip(TIERS, TIERS[1:]) for m in MODES],
}
# Pass the pairs to the comparison routine in the order defined above.
CONTRASTS = [pair for group in CONTRAST_GROUPS.values() for pair in group]


def load_condition(root, name, parent, table, split):
    # Tree models and neural models save their results differently. Choose the loader that
    # understands this condition.
    if name in DESCRIPTORS:
        return load_descriptor(root, name, parent, table, split)
    if name in NEURAL:
        return load_neural(root, name, parent, table, split)
    raise ValueError("Unspecified richer comparison condition")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    compare(parser.parse_args(), protocol_path=PROTOCOL, output=OUTPUT,
            conditions=CONDITIONS, contrast_pairs=CONTRASTS,
            condition_loader=load_condition, member_summary=member_summary)
