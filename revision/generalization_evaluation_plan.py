"""Freeze outer-evaluation metadata without loading outer targets or predictors."""

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from revision.generalization_inputs import load_protocol
from revision.generalization_protocol import NEURAL, TIERS
from tmqmg_es.provenance import object_sha256, sha256_file

PLAN = "revision/protocol_generalization_evaluation.json"
ELIGIBILITY = "revision/protocol_test_eligibility.json"
FAILED = ("learning_0.1", "painn_3d")


def check_eligibility(guard, original):
    ids = guard["eligible_test_ids"]
    if (guard["status"] != "frozen" or guard["original_test_count"] != 7425
            or guard["eligible_test_count"] != 7424 or len(ids) != 7424
            or len(set(ids)) != len(ids) or set(guard["excluded_test_ids"]) != {"KADCOI"}
            or ids != [m for m in original["test"] if m != "KADCOI"]
            or guard["training_and_validation_ids_changed"] or guard["test_targets_read"]
            or guard["test_predictions_used"]):
        raise ValueError("Changed original-test eligibility")
    return ids


def cohort_records(protocol, designs, original, guard):
    test = check_eligibility(guard, original)
    cohorts = {"eligible_original_test": {"kind": "original_test", "ids": test}}
    assignments = {}
    for study, record in protocol["studies"].items():
        if record["kind"] == "learning_curve":
            assignments[study] = "eligible_original_test"
            continue
        parts = designs[record["design"]]["domains"][record["design_key"]]["partitions"]
        ids = parts["held_out_domain"]
        forbidden = set(parts["train"]) | set(parts["val"]) | set(parts["group_companions_excluded"])
        # Check the requested molecule IDs against the recorded IDs before using positions to match
        # the rows.
        if (not ids or len(ids) != len(set(ids)) or set(ids) & forbidden
                or set(ids) & set(original["test"])
                or not set(ids) <= set(original["train"] + original["val"])
                or len(ids) != record["counts"]["held_out_domain"]
                or object_sha256(ids) != record["ids_sha256"]["held_out_domain"]):
            raise ValueError("Held cohort overlaps inner data or differs from design")
        cohorts[study] = {"kind": "held_domain", "ids": ids}
        assignments[study] = study
    for record in cohorts.values():
        record.update(n=len(record["ids"]), ids_sha256=object_sha256(record["ids"]))
    return cohorts, assignments


def validate_members(members, seeds):
    if [m["seed"] for m in members] != seeds or len(members) != 5:
        raise ValueError("Exactly five fixed, ordered members required")


def calibration(record):
    value = record.get("energy_uncertainty_calibration", record.get("validation_calibration"))
    if not value or not math.isfinite(value["epistemic_variance_scale"]) or value["epistemic_variance_scale"] <= 0:
        raise ValueError("Missing or invalid validation-only calibration")
    return value


def declared_contrasts(tasks):
    available = {(t["study"], t["condition"]): t["task_id"] for t in tasks}
    conditions = [*NEURAL, *("descriptor_" + t for t in TIERS)]
    pairs = [(c, "painn_3d") for c in conditions[1:]]
    pairs += [("graph_unatq_matched_capacity", "graph_baseline_matched_capacity"),
              ("graph_dnatq_matched_capacity", "graph_baseline_matched_capacity"),
              ("descriptor_structure_nbo_gs", "descriptor_geometry")]
    contrasts, unavailable = [], []

    def add(kind, left, right):
        row = {"kind": kind, "left": "/".join(left), "right": "/".join(right)}
        if left in available and right in available:
            row.update(left_task=available[left], right_task=available[right])
            contrasts.append(row)
        else:
            row["reason"] = "Frozen learning_0.1 PaiNN training failure; no replacement/imputation"
            unavailable.append(row)

    for study in dict.fromkeys(t["study"] for t in tasks):
        for left, right in pairs:
            add("within_study", (study, left), (study, right))
    sizes = ["learning_0.01", "learning_0.1", "learning_0.5", "learning_1.0"]
    for smaller, larger in zip(sizes, sizes[1:]):
        for condition in conditions:
            add("larger_minus_smaller_learning_size", (larger, condition), (smaller, condition))
    return contrasts, unavailable


class Evidence:
    def __init__(self, root):
        self.root, self.hashes = root, {}

    def read(self, relative):
        path = self.root / relative
        self.hashes[relative] = sha256_file(path)
        return json.loads(path.read_text())

    def ensemble(self, path, audit_prefix):
        record = self.read(path)
        if object_sha256({k: v for k, v in record.items() if k != "content_sha256"}) != record["content_sha256"]:
            raise ValueError("Changed ensemble content")
        receipts = []
        for suffix in ("native", "local"):
            receipt = self.read(f"{audit_prefix}_{suffix}_audit.json")
            if receipt["status"] != "passed" or receipt["manifest_sha256"] != self.hashes[path]:
                raise ValueError("Missing or mismatched ensemble audit")
            if "transformed_target_roundoff_check" in receipt:
                precision = receipt["transformed_target_roundoff_check"]
                if not 0 <= precision["max_float32_ulp_error_against_scalar_float64_expm1"] <= 1:
                    raise ValueError("Pinned raw-f reference exceeds existing one-ULP bound")
                # Native NumPy diagnostics differ; pinned-reference checks must not.
                receipt["transformed_target_roundoff_check"] = {
                    k: v for k, v in precision.items() if k not in (
                        "native_max_float32_ulp_error_against_scalar_float64_expm1",
                        "native_count_above_one_ulp_not_used_for_replay",
                        "max_absolute_difference_from_this_runtime_numpy",
                        "n_differences_from_this_runtime_numpy")}
            receipts.append({k: v for k, v in receipt.items() if k not in ("runtime", "created_utc")})
        # Existing independent audits have already established numeric equality.
        if receipts[0] != receipts[1]:
            raise ValueError("Native/local ensemble receipts differ")
        if record.get("test_data_used") or record.get("held_domain_targets_used"):
            raise ValueError("Outer information used by ensemble freeze")
        return record


def build(root):
    protocol, designs, original = load_protocol(root)
    evidence = Evidence(root)
    for path in ("revision/protocol_generalization.json", ELIGIBILITY,
                 "outputs/phase1/splits/development.json",
                 "revision/results/development_domain_split_design.json",
                 "revision/results/development_ligand_split_design.json"):
        evidence.read(path)
    guard = evidence.read(ELIGIBILITY)
    identities_path = "outputs/phase1/splits/identity_groups.csv"
    evidence.hashes[identities_path] = sha256_file(root / identities_path)
    if evidence.hashes[identities_path] != guard["original_partition_sha256"]:
        raise ValueError("Original identity partitions changed")
    with (root / identities_path).open(newline="") as stream:
        identities = list(csv.DictReader(stream))
    original = {**original, "test": sorted(r["id"] for r in identities if r["partition"] == "test")}
    cohorts, assignments = cohort_records(protocol, designs, original, guard)
    seeds = protocol["seeds"]
    descriptor_path = "revision/protocol_generalization_descriptor_ensembles.json"
    descriptors = evidence.ensemble(descriptor_path, "revision/results/generalization_descriptor_ensembles")
    richer_path = "revision/protocol_richer_ensembles.json"
    richer = evidence.ensemble(richer_path, "revision/results/richer_ensembles")
    original_path = "manifests/final_ensemble_manifest.json"
    inherited = evidence.read(original_path)
    anchor_audit = "revision/results/model_baseline_comparison_validation"
    anchor = evidence.read(f"{anchor_audit}/manifest.json")
    if anchor["input_sha256"][original_path] != evidence.hashes[original_path]:
        raise ValueError("Original anchor differs from audited ensemble")
    for seed in (1409281222, 2696188251):
        evidence.read(f"revision/results/generalization_training/learning_0.1/painn_3d_seed{seed}/failure.json")
    failed_log = "revision/logs/v3_generalization_validation_audit_1701869_219.out"
    evidence.hashes[failed_log] = sha256_file(root / failed_log)
    if evidence.hashes[failed_log] != "4b623bf932092b424d2e05ecf58c1bf82a00849c27116cad5946139333ef3266":
        raise ValueError("Original CUDA failure log changed")
    for suffix in ("native", "local"):
        row = evidence.read(f"{anchor_audit}/{suffix}_audit.json")
        if (row["status"] != "passed" or row["manifest_sha256"] != evidence.hashes[f"{anchor_audit}/manifest.json"]
                or "painn_3d_dft_r0" not in row["models"]):
            raise ValueError("Original PaiNN validation audit missing")
    tasks = []
    for study, spec in protocol["studies"].items():
        for condition in [*NEURAL, *("descriptor_" + t for t in TIERS)]:
            if (study, condition) == FAILED:
                continue
            full = study == "learning_1.0"
            if condition.startswith("descriptor_"):
                tier = condition.removeprefix("descriptor_")
                manifest_path = richer_path if full else descriptor_path
                parent = richer if full else descriptors
                model_key = f"{tier}_shared_flag" if full else f"{study}/{tier}"
                entry = parent["models"][model_key]
                if set(entry["families"]) != set(protocol["families"]):
                    raise ValueError("Missing target family")
                for family in entry["families"].values():
                    validate_members(family["members"], seeds)
                selection = {"model_key": model_key,
                             "family_members": {f: v["members"] for f, v in entry["families"].items()}}
                kind = "descriptor"
            elif full and condition == "painn_3d":
                manifest_path = original_path
                entry = inherited["models"][condition]
                validate_members(entry["members"], seeds)
                if any(m["status"] != "valid" for m in entry["members"]):
                    raise ValueError("Invalid inherited member")
                selection = {"model_key": condition, "members": entry["members"]}
                kind = "original_neural"
            else:
                prefix = (f"architecture_ensemble_{condition}" if full
                          else f"generalization_ensemble_{study}_{condition}")
                manifest_path = f"revision/protocol_{prefix}.json"
                entry = evidence.ensemble(manifest_path, f"revision/results/{prefix}")
                validate_members(entry["members"], seeds)
                selection = {"members": entry["members"]}
                kind = "architecture_neural" if full else "generalization_neural"
            expected_ids = {p: spec["ids_sha256"][p] for p in ("train", "val")}
            if "ids_sha256" in entry and entry["ids_sha256"] != expected_ids:
                raise ValueError("Inner ensemble partition hashes changed")
            if kind == "architecture_neural" and any(entry[f"{p}_ids_sha256"] != expected_ids[k]
                                                       for p, k in (("train", "train"), ("validation", "val"))):
                raise ValueError("Full architecture anchor IDs changed")
            tasks.append({"task_id": len(tasks), "study": study, "condition": condition,
                          "kind": kind, "cohort": assignments[study], "train_n": spec["counts"]["train"],
                          "actual_molecule_fraction": spec.get("actual_molecule_fraction"),
                          "inner_ids_sha256": expected_ids, "manifest": manifest_path,
                          "manifest_sha256": evidence.hashes[manifest_path], "selection": selection,
                          "energy_uncertainty_calibration": calibration(entry),
                          "full_data_anchor_reused": full})
    contrasts, unavailable = declared_contrasts(tasks)
    if len(tasks) != 71 or len(cohorts) != 9 or sum(t["kind"].endswith("neural") for t in tasks) != 47:
        raise ValueError("Unexpected evaluation inventory")
    result = {
        "status": "frozen_evaluation_design_not_execution_authorization",
        "created_utc": datetime.now(timezone.utc).isoformat(), "seeds": seeds,
        "states": 30, "solvents": protocol["solvents"], "families": protocol["families"],
        "test_inference_authorized": False, "held_domain_inference_authorized": False,
        "outer_targets_read": False, "new_model_inference": False,
        "cohorts": cohorts, "tasks": tasks, "contrasts": contrasts, "unavailable_contrasts": unavailable,
        "unavailable_conditions": [{"study": FAILED[0], "condition": FAILED[1],
            "failed_seeds": [1409281222, 2696188251], "training_tasks": [181, 182],
            "reason": "Only three valid members, below frozen minimum-four. Preserve failed runs; no refit, seed replacement, earlier-checkpoint substitution or three-member ensemble."}],
        "aggregation": "Five fixed seeds; float64 arithmetic prediction/probability means, expm1 after mean logf, CT argmax and band threshold0.5. Preserve frozen validation energy scales without recalibration.",
        "metrics": {
            "primary": ["S1_MAE_eV", "visible_peak_energy_MAE_eV", "E30_molecule_MAE_eV"],
            "secondary": "All30 per-state energy/logf/raw-f MAE, RMSE, signed error and R2; pooled R2 with training-mean baseline; all available peak/NTO/band families and exact masks; conditional four-class and model-gated five-class CT confusion, priors, macro-F1; specificity and rare-class counts; spectrum cosine/IAE; state-index solvent shifts, not character-tracked shifts.",
            "support": "Report reference-valid and train-supported counts separately for every solvent/output; neural support per solvent, shared trees across solvents. Pairwise comparisons use intersection of reference masks and both training-support masks, never prediction-error selection. Undefined/unsupported outputs remain missing, not zero. No silently dropped nonfinite predictions.",
            "baselines": "Fit state means, majority classes, uniform oscillator strength and average spectrum on each study's inner train only; never use full-data constants for held-domain or reduced-data studies. Exact-reference energies with uniform f are explicitly an oracle diagnostic.",
            "uncertainty": "Raw and frozen validation-scaled population energy variance:68%/95% coverage,95% interval width, per-molecule error-spread Spearman and prespecified10 equal-count spread bins. No fitted OOD thresholds or recalibration.",
        },
        "bootstrap": {"seed": 20261013, "resamples": 2000,
            "grouping": "Transitive closure of original identity groups and audited geometry links, including paths through IDs outside the cohort; same closure as split design.",
            "definition": "Paired molecule-weighted mean error differences; resample eligible identity components, retain all their molecules, percentile95% intervals. Fewer than2 groups: undefined interval. Same draws for the same mask; conditional on frozen ensembles, not seed uncertainty; no multiplicity adjustment or confirmatory p-values."},
        "interpretation": "Post-review descriptive evaluation of historically examined data, not a fresh confirmatory holdout. Exact-ligand exclusions do not imply scaffold disjointness. Held-metal embeddings were not trained for the absent element. Ground-state feature costs and full-data anchor training provenance remain unequal and explicit. No model/seed/hyperparameter selection from outer results.",
        "execution_gates": ["Implement and test inference adapters, supported-output metrics and paired analysis without outer access",
            "Freeze clean execution and wrappers; pass synthetic and authorized inner-validation smoke checks",
            "Verify every checkpoint/estimator/input hash on Vulcan and freeze passed readiness receipt",
            "Obtain separate saved human evaluation authorization bound to this plan, readiness and eligibility hashes",
            "Check scheduler, receipts and absent outputs before each submission; persist job ID immediately",
            "Independently audit native exports and retrieved arrays before scientific interpretation"],
        "execution_readiness": "pending; this design neither claims implementation readiness nor permits inference",
        "input_sha256": evidence.hashes, "script_sha256": sha256_file(Path(__file__)),
    }
    result["content_sha256"] = object_sha256(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    destination = root / PLAN
    if destination.exists():
        raise ValueError("Refusing to overwrite frozen evaluation plan")
    plan = build(root)
    if args.freeze:
        with destination.open("x") as stream:
            stream.write(json.dumps(plan, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"frozen": args.freeze, "tasks": len(plan["tasks"]), "cohorts": len(plan["cohorts"]),
                      "contrasts": len(plan["contrasts"]), "unavailable_contrasts": len(plan["unavailable_contrasts"]),
                      "metadata_bindings": len(plan["input_sha256"]), "outer_access": False}))


if __name__ == "__main__":
    main()
