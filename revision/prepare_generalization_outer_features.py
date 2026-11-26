"""Ground-state-only outer features; reuse audited development rows unchanged."""

import json
import multiprocessing as mp
import os
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import rdBase

from revision.audit_structural_features import check_blocks
from revision.descriptor_baselines import GROUND_SCALARS
from revision.freeze_descriptor_ensembles import verify_snapshot
from revision.generalization_descriptor_adapter_smoke import PLAN, PLAN_SHA, write
from revision.prepare_structural_features import feature_schema, initialize, prepare_one
from revision.richer_descriptors import assemble_features, availability
from revision.structural_features import atomic_constants
from tmqmg_es import config as C
from tmqmg_es.provenance import git_is_dirty, object_sha256, runtime_manifest, sha256_file

OUTPUT = "revision/data/generalization_outer_features"


def run(root, out):
    protocol_file = "revision/protocol_outer_input_preparation.json"
    # Compare the file contents with the recorded fingerprint before relying on this input.
    if sha256_file(root/protocol_file) != sha256_file(C.REPO_ROOT/protocol_file):
        raise ValueError("Input preparation protocol differs from execution")
    protocol = json.loads((root/protocol_file).read_text())
    # Verify that the inputs are the same files used to define this calculation.
    for p, h in protocol["input_sha256"].items():
        if sha256_file(root/p) != h: raise ValueError("Changed input: " + p)
    if sha256_file(root/PLAN) != PLAN_SHA: raise ValueError("Changed evaluation plan")
    plan = json.loads((root/PLAN).read_text())
    staged = root/"revision/data/generalization_evaluation_sources"
    staging = json.loads((staged/"staging.json").read_text())
    if staging["status"] != "staged_pending_independent_audit" or staging["protocol_sha256"] != PLAN_SHA:
        raise ValueError("Staging is incomplete or belongs to another design")
    for p, h in staging["source_files_sha256"].items():
        if sha256_file(staged/p) != h: raise ValueError("Staged source changed")
    base = root/"revision/data/structural_features"
    summary = json.loads((base/"summary.json").read_text())
    for p, h in summary["source_sha256"].items():
        if sha256_file(C.REPO_ROOT/"revision"/p) != h:
            raise ValueError("Feature implementation differs from training")
    structural = pd.read_parquet(base/"features.parquet")
    statuses = pd.read_csv(base/"preparation.csv", keep_default_na=False).set_index("id", verify_integrity=True)
    if sha256_file(base/"features.parquet") != summary["features_sha256"] or sha256_file(base/"preparation.csv") != summary["preparation_sha256"]:
        raise ValueError("Development features changed")
    ids = sorted({i for c in plan["cohorts"].values() for i in c["ids"]}
                 | {i for names in staging["inner_prefix_ids"].values() for i in names})
    missing = sorted(set(ids) - set(structural.index))
    if set(missing) != set(plan["cohorts"]["eligible_original_test"]["ids"]):
        raise ValueError("Only eligible original-test rows may need new features")
    parent_path = root/"revision/data/tmQMg_properties_and_targets.csv"
    # Explicit projection excludes every excited-state column in the parent CSV.
    columns = list(dict.fromkeys(["id", "charge", "smiles", "metal_center", "n_atoms", *GROUND_SCALARS]))
    parent = pd.read_csv(parent_path, usecols=columns).set_index("id", verify_integrity=True).loc[ids]
    structural_protocol = json.loads((root/"revision/protocol_structural_features.json").read_text())
    constants = atomic_constants(root/"revision/third_party/molSimplify", structural_protocol)
    schema = feature_schema(constants)
    if schema != summary["blocks"]: raise ValueError("Feature schema changed")
    records = [(i, float(parent.loc[i,"charge"]), parent.loc[i,"smiles"], parent.loc[i,"metal_center"],
                int(parent.loc[i,"n_atoms"]), staging["source_files_sha256"][f"xyz/{i}.xyz"]) for i in missing]
    values, rows = [], []
    with mp.get_context("spawn").Pool(4, initializer=initialize,
             initargs=(staged/"xyz", staged/"u-NatQ_graphs", constants, schema)) as pool:
        for index, (value, status) in enumerate(pool.imap(prepare_one, records, chunksize=16),1):
            if status["nbo_gml_sha256"] != staging["source_files_sha256"][f"u-NatQ_graphs/{status['id']}.gml"]:
                raise ValueError("NBO bytes changed")
            values.append(value); rows.append(status)
            if index % 500 == 0: print("Prepared new ground-state rows",index,len(missing),flush=True)
    new = pd.DataFrame(np.stack(values),index=pd.Index(missing,name="id"),columns=structural.columns)
    new_status = pd.DataFrame(rows).set_index("id",verify_integrity=True)
    existing = [i for i in ids if i in structural.index]
    # Join the pieces in their existing order. The resulting row or column positions follow that
    # order.
    structural = pd.concat([structural.loc[existing],new]).loc[ids]
    statuses = pd.concat([statuses.loc[existing],new_status]).loc[ids]
    check_blocks(structural,statuses,schema)
    structural.to_parquet(out/"structural.parquet")
    statuses.to_csv(out/"preparation.csv")
    rich = json.loads((root/"revision/protocol_richer_descriptors.json").read_text())
    selected_tiers = {t["condition"].removeprefix("descriptor_") for t in plan["tasks"] if t["kind"]=="descriptor"}
    tiers = {}; cohorts = {}
    for tier in rich["tiers"]:
        if tier["name"] not in selected_tiers: continue
        features = assemble_features(structural,schema,parent,tier)
        available = availability(statuses,parent,tier,schema)
        features.to_parquet(out/(tier["name"]+".parquet"))
        available.to_parquet(out/(tier["name"]+"_availability.parquet"))
        tiers[tier["name"]] = {"columns":features.columns.tolist(),"availability_counts":available.sum().astype(int).to_dict()}
        for name,cohort in plan["cohorts"].items():
            folder=out/name;folder.mkdir(exist_ok=True)
            features.loc[cohort["ids"]].to_parquet(folder/(tier["name"]+".parquet"))
            available.loc[cohort["ids"]].to_parquet(folder/(tier["name"]+"_availability.parquet"))
            cohorts[name]=dict(ids_sha256=cohort["ids_sha256"],n=cohort["n"])
    files={str(p.relative_to(root)):sha256_file(p) for p in out.rglob("*") if p.is_file() and p.name!="started.json"}
    return dict(status="prepared_pending_native_local_audit",n_rows=len(ids),new_rows=len(missing),reused_rows=len(existing),
        ids_sha256=object_sha256(ids),new_ids_sha256=object_sha256(missing),cohorts=cohorts,tiers=tiers,blocks=schema,
        files_sha256=files,staging_sha256=sha256_file(staged/"staging.json"),protocol_sha256=sha256_file(root/protocol_file),
        rdkit_version=rdBase.rdkitVersion,excited_state_targets_read=False,new_fitting=False,model_inference_performed=False,
        failure_reasons={b:statuses.loc[statuses[b+"_status"]!="available",b+"_reason"].value_counts().to_dict() for b in schema})


def main():
    root=Path("/scratch/ismael/V3_After_Rev")
    source=sha256_file(C.REPO_ROOT/"source_manifest.json")
    if git_is_dirty(C.REPO_ROOT):raise ValueError("Dirty execution")
    verify_snapshot(root,C.REPO_ROOT.name,source)
    out=root/OUTPUT;out.mkdir(exist_ok=False)
    write(out/"started.json",dict(runtime=runtime_manifest(C.REPO_ROOT),source_manifest_sha256=source))
    try:
        report=run(root,out);report.update(runtime=runtime_manifest(C.REPO_ROOT),source_manifest_sha256=source)
        write(out/"preparation.json",report)
    except Exception:
        write(out/"failure.json",dict(traceback=traceback.format_exc()));raise


if __name__=="__main__":main()
