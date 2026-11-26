"""Freeze outcome-independent model budgets for audited transfer/learning splits."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from tmqmg_es import config as C
from tmqmg_es.provenance import object_sha256, sha256_file
from tmqmg_es.train.trainer import FROZEN_SEEDS

DESIGNS = {
    "covariate": ("revision/results/development_domain_split_design.json",
                  "revision/results/development_domain_split_audit.json"),
    "ligand": ("revision/results/development_ligand_split_design.json",
               "revision/results/development_ligand_split_audit.json"),
}
NEURAL = ("painn_3d", "graph_baseline_matched_capacity",
          "graph_unatq_matched_capacity", "graph_dnatq_matched_capacity")
TIERS = ("geometry", "structure_nbo_gs")


def study_records(covariate, ligand, split):
    pool = set(split["train"]) | set(split["val"])
    studies = {}
    for design_kind, design in (("covariate", covariate), ("ligand", ligand)):
        for name, record in design["domains"].items():
            parts = record["partitions"]
            selected = {p: parts[p] for p in ("train", "val", "held_out_domain")}
            if any(not v or len(v) != len(set(v)) or not set(v) <= pool for v in selected.values()):
                raise ValueError("Invalid domain IDs")
            if any(set(a) & set(b) for i, a in enumerate(selected.values()) for b in list(selected.values())[i+1:]):
                raise ValueError("Inner and held-domain IDs overlap")
            if any(not set(parts[p]) <= set(split[p]) for p in ("train", "val")):
                raise ValueError("Original inner partition role changed")
            if any(object_sha256(parts[p]) != record["ids_sha256"][p] or len(parts[p]) != record["counts"][p]
                   for p in selected):
                raise ValueError("Domain ID digest/count mismatch")
            studies[name] = {"kind": "held_domain", "design": design_kind, "design_key": name,
                             "counts": record["counts"], "ids_sha256": record["ids_sha256"],
                             "new_training_required": True}
    previous = set()
    for fraction, subset in covariate["learning_subsets"].items():
        ids = subset["train"]
        # Check the requested molecule IDs against the recorded IDs before using positions to match
        # the rows.
        if (len(ids) != len(set(ids)) or not previous <= set(ids) <= set(split["train"])
                or object_sha256(ids) != subset["ids_sha256"] or len(ids) != subset["molecules"]):
            raise ValueError("Invalid nested learning subset")
        previous = set(ids)
        full = fraction == "1.0"
        if full and ids != split["train"]:
            raise ValueError("Full learning anchor differs from original training")
        studies[f"learning_{fraction}"] = {
            "kind": "learning_curve", "design": "covariate", "design_key": fraction,
            "counts": {"train": len(ids), "val": len(split["val"])},
            "ids_sha256": {"train": object_sha256(ids), "val": object_sha256(split["val"])},
            "actual_molecule_fraction": len(ids) / len(split["train"]),
            "new_training_required": not full,
        }
    if covariate["learning_validation_ids_sha256"] != object_sha256(split["val"]):
        raise ValueError("Learning validation cohort changed")
    return studies


def compute_budget(studies):
    count = sum(r["new_training_required"] for r in studies.values())
    return {"new_studies": count, "neural_conditions": len(NEURAL), "descriptor_tiers": len(TIERS),
            "neural_optimizer_smokes": count * len(NEURAL), "steps_per_neural_smoke": 2,
            "new_neural_fits": count * len(NEURAL) * 5,
            "descriptor_three_round_smokes": count * len(TIERS),
            "descriptor_search_tasks": count * len(TIERS) * 4,
            "descriptor_remaining_seed_tasks": count * len(TIERS) * 4,
            "families_per_descriptor_task": 8,
            "task_definition": "A descriptor task fits one estimator per available output for all eight families; it is not a single tree model. The selected tuning-seed fits are reused, never refitted. Full-data learning anchors reuse already scheduled/audited source studies and incur no additional fit here.",
            "concurrency_limits": {"neural_training": 4, "descriptor_training": 4, "native_validation_audits": 2}}


def freeze(root):
    output = root / "revision/protocol_generalization.json"
    # This entry point expects the historical study directory name, even when the same files are
    # available elsewhere.
    if root.name != "V3_After_Rev" or output.exists():
        raise ValueError("Wrong root or existing frozen generalization protocol")
    inputs, designs = {}, {}
    for kind, (design_file, audit_file) in DESIGNS.items():
        design = json.loads((root / design_file).read_text())
        audit = json.loads((root / audit_file).read_text())
        # Compare the file contents with the recorded fingerprint before relying on this input.
        if (audit["status"] != "passed" or audit["design_sha256"] != sha256_file(root / design_file)
                or design["original_test_ids_included"] or design["excited_state_target_columns_read"]
                or design["models_trained"] or design["domain_predictions_performed"]
                or audit["test_inference_authorized"]):
            raise ValueError("Unverified/outcome-informed split design")
        # Verify that the inputs are the same files used to define this calculation.
        for relative, digest in design["input_sha256"].items():
            if sha256_file(root / relative) != digest:
                raise ValueError(f"Split source changed: {relative}")
            inputs[relative] = digest
        for relative in (design_file, audit_file):
            inputs[relative] = sha256_file(root / relative)
        designs[kind] = design
    protocol_files = ("revision/protocol_architecture.json", "revision/protocol_descriptors.json",
                      "revision/protocol_richer_descriptors.json", "revision/protocol_structural_features.json",
                      "revision/protocol_test_eligibility.json", "revision/results/original_model_capacity.json")
    for relative in protocol_files:
        inputs[relative] = sha256_file(root / relative)
    split = json.loads((root / "outputs/phase1/splits/development.json").read_text())
    studies = study_records(designs["covariate"], designs["ligand"], split)
    if len(studies) != 12 or sum(r["new_training_required"] for r in studies.values()) != 11:
        raise ValueError("Expected eight domains and four learning sizes, with one reused full-data anchor")
    architecture = json.loads((root / protocol_files[0]).read_text())
    scalar = json.loads((root / protocol_files[1]).read_text())
    richer = json.loads((root / protocol_files[2]).read_text())
    original = json.loads((root / protocol_files[5]).read_text())
    if architecture["seeds"] != list(FROZEN_SEEDS) or scalar["final_seeds"] != list(FROZEN_SEEDS):
        raise ValueError("Unexpected seed set in source protocols")
    if original["models"]["painn_3d"]["trainable_parameters"] != 2922446:
        raise ValueError("Original PaiNN capacity anchor changed")
    models = {}
    for name in NEURAL:
        if name == "painn_3d":
            models[name] = {"model_id": name, "readout": "metal_attention", "hidden": 192,
                            "layers": 5, "parameters": 2922446,
                            "full_data_anchor": "Original five-seed PaiNN ensemble, verified artifact/config hashes; reused only as 100% learning anchor, never as domain initialization."}
        else:
            entry = next(c for c in architecture["conditions"] if c["condition"]["name"] == name)
            models[name] = {"model_id": entry["condition"]["model"], "readout": "metal_attention",
                            "hidden": entry["condition"]["hidden"], "layers": 5,
                            "parameters": entry["capacity"]["trainable_parameters"],
                            "architecture_condition": name,
                            "full_data_anchor": "Same named architecture-control condition, all five scheduled fixed seeds; audit/freeze before reuse. No new 100% refit."}
    record = {
        "status": "frozen_before_generalization_training", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Inner training/validation only until separate saved evaluation authorization",
        "test_inference_authorized": False, "held_domain_inference_authorized": False,
        "states": 30, "solvents": scalar["solvents"], "families": scalar["families"],
        "seeds": list(FROZEN_SEEDS), "studies": studies, "neural_models": models,
        "model_selection_rationale": "Fix PaiNN and all three attributed-graph controls with five layers, common mean+metal+attention readout and approximately 2.92 million parameters. Compare geometry-only and fully enriched descriptor tiers. These choices follow input information and matched capacity, not partial architecture, richer-search or held-domain results. No model family is dropped for poor transfer.",
        "neural_training": {"maximum_epochs": 300, "early_stopping_patience": 40, "min_delta": 0.0001,
                            "scheduler_patience": 10, "warmup_epochs": 5, "batch_size": 256,
                            "optimizer": "AdamW", "learning_rate": 0.0002, "weight_decay": 0.00001,
                            "gradient_clip": 5.0, "dropout": 0.1, "conditioning_dimension": 256,
                            "coordinate_cutoff_A": 5.0, "radial_basis_functions": 50,
                            "checkpoint_selection": "joint_molecule_energy_MAE_inner_validation_only",
                            "loss_weights": architecture["effective_loss_weights"],
                            "initialization": "scratch_only_every_new_study_and_seed"},
        "descriptor_training": {"tiers": [t for t in richer["tiers"] if t["name"] in TIERS],
                                "solvent_mode": "shared_flag", "tuning_seed": scalar["tuning_seed"],
                                "candidate_settings": scalar["settings"], "class_weighting": "none",
                                "selection": scalar["selection"], "tie_break": "within 1e-6: fewer fitted trees, shallower depth, then protocol candidate order",
                                "postprocessing": scalar["postprocessing"],
                                "selection_scope": "Select independently within each study/tier/family on its inner validation only. No full-data-selected setting reused for a reduced or held-domain study.",
                                "full_data_anchor": "Reuse geometry and structure_nbo_gs shared_flag ensembles from the frozen richer-descriptor study after its independent audit/selection/final fits; no 100% refit."},
        "rare_label_policy": "Never import held-domain labels, resample outer molecules, replace seeds or expand a subset to obtain a class. Record inner training/validation valid-label and class counts for every output. Trees: a single observed training class gives a constant probability-one predictor for that class; two/three observed CT classes are mapped to contiguous fit indices and probabilities returned to the fixed four-class order with zero for unobserved classes. A regression output with no training label remains unavailable, not zero; report coverage. If an output has training labels but no validation labels, use that candidate's full fixed round budget without early stopping and omit that undefined output score from family selection. If an entire family has no validation labels, use original_fixed without selection and label it untuned. Neural outputs receiving no training labels remain computed but must be marked unsupported, not presented as learned target performance.",
        "input_isolation": "Create per-study inner-only tables, train/val split files and fingerprints. Original test and held-domain rows never enter trainer input tables, caches, class weights, BatchNorm updates, fitted preprocessing or checkpoint/setting/calibration selection. Reuse only raw audited graph/descriptor features, with parent and per-study hashes and explicit selected-ID/label/mask checks; subset graph caches physically contain inner IDs only. Do not relabel full caches or warm-start from a model exposed to held IDs. Do not change original partitions or identity/geometry closures.",
        "label_scope": "S1-S30 energies and f in both environments, all available regional/band/visible-CT/NTO outputs with original masks. CT and NTO remain labels for the most intense qualifying visible transition, not all 30 states.",
        "input_cost_and_identity_limits": "Original DFT geometries are used. Connectivity still uses DFT Wiberg edges; NatQ features and enriched descriptors require their ground-state sources. Only the geometry descriptor tier/PaiNN use XYZ and charge alone. Exact-ligand holdouts are not scaffold/family-disjoint; source SMILES may remain chemically imperfect. Unknown ligand identities are excluded only from the two ligand studies, as already audited.",
        "metal_transfer_limit": "Entirely withheld element embedding rows receive no data-gradient updates; weight decay may still act on them. An absent metal one-hot column yields no learned tree split. Report these limitations rather than claiming trained cross-element embeddings.",
        "freeze_before_evaluation": "All fixed seeds must terminate and all selected inner-validation outputs must audit. Preserve failed seeds and require at least four technically valid neural members without replacement. Tree energy outliers remain unclipped; no error-based member exclusion. Freeze membership and energy variance calibration per study on inner validation only. Population member variance ddof=0, scale=mean(squared residual/max(variance,1e-8)). Calibration does not guarantee OOD coverage.",
        "evaluation_gate": "Separate saved authorization is mandatory for every held-domain inference and for new original-test learning-curve evaluation. The original-test guard remains 7424 IDs, excluding KADCOI, and does not itself authorize evaluation. Preserve original published outputs. Previously examined development/test pools are not fresh confirmatory holdouts. No tuning or model choice from outer results.",
        "budget": compute_budget(studies),
        "pretraining_release_gate": "Protocol freeze is not a passed implementation or a submitted job. Audit isolated inputs and all masks, test rare-class handling, run two discarded optimizer steps for all study/neural combinations and three-round all-family descriptor smokes per study/tier in the native runtime, independently audit their receipts, then freeze clean execution snapshots before production submission.",
        "input_sha256": inputs, "script_sha256": sha256_file(Path(__file__)),
    }
    output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"path": str(output), "sha256": sha256_file(output), "budget": record["budget"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true", required=True)
    parser.parse_args()
    freeze(C.REPO_ROOT)
