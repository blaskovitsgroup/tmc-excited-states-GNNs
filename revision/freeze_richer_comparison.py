"""Bind all inputs and contrasts before descriptive paired analysis."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from revision.richer_comparison import CONDITIONS, CONTRASTS, CONTRAST_GROUPS, PROTOCOL
from tmqmg_es.provenance import sha256_file


def main(root):
    root = root.resolve()
    out = root / PROTOCOL
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or out.exists():
        raise ValueError("Isolated project and new protocol required")
    parent_path = root / "revision/protocol_original_anchor_comparison.json"
    parent = json.loads(parent_path.read_text())
    bound = dict(parent["input_sha256"])
    bound[str(parent_path.relative_to(root))] = sha256_file(parent_path)
    for name in ["revision/protocol_richer_ensembles.json",
                 "revision/results/richer_ensembles_local_audit.json",
                 "revision/results/richer_ensembles_native_audit.json"]:
        bound[name] = sha256_file(root / name)
    for name, digest in bound.items():
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if sha256_file(root / name) != digest:
            raise ValueError("Changed inherited evidence: " + name)
    result = {"status": "frozen_before_richer_paired_analysis",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Saved validation only; descriptive previously inspected validation, not fresh confirmatory data. No new fitting, selection, calibration or inference.",
        "test_inference_authorized": False, "held_domain_inference_authorized": False,
        "states": 30, "solvents": ["gasphase", "acetone"],
        "parent_protocol_sha256": parent["parent_protocol_sha256"],
        "input_sha256": bound, "conditions": CONDITIONS, "contrasts": CONTRASTS,
        "contrast_groups": CONTRAST_GROUPS, "bootstrap": parent["bootstrap"],
        "limits": "All five fixed members retained. All ten descriptor configurations retained; neural anchors fixed before paired analysis. Feature tiers have different input costs and are not equal-cost controls. Hyperparameters and checkpoint selection used validation. Contrasts are descriptive, not isolated causal feature/readout effects. Bootstrap intervals are conditional on fixed fits and unadjusted for multiple comparisons. CT/NTO refer only to the qualifying visible transition. Canonical masks retained; unavailable labels are not zeros.",
        "metadata": "Tree fit settings, rounds, elapsed times and hashes are distinct from neural epochs. Times are not an end-to-end geometry/input cost benchmark."}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sha256_file(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, required=True)
    main(p.parse_args().project_root)
