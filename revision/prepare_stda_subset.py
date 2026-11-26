"""Freeze a target-blind validation subset for a bounded gas-phase control."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tmqmg_es.config import SYMBOL_TO_Z
from tmqmg_es.provenance import sha256_file


def select_ids(table, val_ids):
    frame = table.set_index('id', verify_integrity=True).loc[val_ids]
    chosen = []
    # Within each metal, rank validation IDs by a reproducible hash and take up to two. Selection needs no excitation labels.
    for metal, rows in frame.groupby('metal_center', sort=True):
        ranked = sorted(rows.index, key=lambda x: hashlib.sha256(('r1-stda-v1:' + x).encode()).hexdigest())
        chosen.extend(ranked[:2])
    return chosen


def main():
    root = Path(__file__).resolve().parents[1]
    out = root / 'revision/protocol_stda_subset_20261020.json'
    assert not out.exists(), 'Frozen subset exists; do not replace'
    split_path = root / 'outputs/phase1/splits/development.json'
    split = json.loads(split_path.read_text())
    fingerprint = json.loads((root / 'outputs/phase1/data_fingerprint.json').read_text())
    assert sha256_file(split_path) == fingerprint['development_split_sha256']
    assert 'test' not in split and not set(split['train']) & set(split['val'])
    parent_path = root / 'revision/data/tmQMg_properties_and_targets.csv'
    table = pd.read_csv(parent_path, usecols=['id', 'metal_center', 'charge', 'n_atoms', 'n_electrons'])
    ids = select_ids(table, split['val'])
    table = table.set_index('id', verify_integrity=True)
    base = root / 'revision/data/generalization_evaluation_sources'
    reference = json.loads((base / 'task_065_inner.json').read_text())['molecules']
    inventory_path = root / 'revision/results/stda_parameter_inventory_20261020.json'
    # Look up the elements covered by the parameter sets before assembling the calculation records.
    allowed = set(json.loads(inventory_path.read_text())['common_explicit_atomic_numbers'])
    records = []
    for molecule_id in ids:
        row = table.loc[molecule_id]
        path = base / 'xyz' / (molecule_id + '.xyz')
        entry = {'id': molecule_id, 'metal': row.metal_center, 'charge': int(row.charge),
                 'n_atoms': int(row.n_atoms), 'n_electrons': int(row.n_electrons),
                 'multiplicity': 1, 'partition': 'val', 'xyz': str(path.relative_to(root))}
        reasons = []
        if not path.exists() or molecule_id not in reference:
            reasons.append('missing_audited_geometry')
        else:
            entry['xyz_sha256'] = sha256_file(path)
            assert entry['xyz_sha256'] == reference[molecule_id]['xyz_sha256']
            lines = path.read_text().splitlines()
            atoms = [line.split() for line in lines[2:] if line.strip()]
            assert int(lines[0]) == len(atoms) == row.n_atoms
            assert all(len(atom) == 4 for atom in atoms)
            assert np.isfinite(np.asarray([atom[1:] for atom in atoms], float)).all()
            numbers = [SYMBOL_TO_Z[atom[0]] for atom in atoms]
            assert sum(numbers) - row.charge == row.n_electrons
            if int(row.n_electrons) % 2:
                reasons.append('odd_electron_count')
            missing = sorted(set(numbers) - allowed)
            if missing:
                reasons.append('missing_parameter_blocks:' + ','.join(map(str, missing)))
            entry['atomic_numbers'] = sorted(set(numbers))
        entry['preflight_exclusions'] = reasons
        records.append(entry)
    assert len(ids) == len(set(ids)) <= 60 and set(ids) <= set(split['val'])
    protocol = dict(status='frozen_selection_pending_runtime_readiness', records=records,
        selection='Two per validation metal, ascending SHA256 of r1-stda-v1:<ID>; no target or model-error selection; retain exclusions without replacement.',
        scope='Gas-phase, same DFT geometry, closed-shell singlet, development-only descriptive comparison; not a new confirmatory test.',
        max_molecules=60, energy_window_eV=12, stages=['xtb4stda', 'std2 -xtb -e 12'],
        missing_states='Report coverage; no padding or forced30-state correspondence when fewer states returned.',
        no_ct_nto_equivalence=True, no_acetone_claim=True, no_delta_learning=True,
        readiness='Build/handoff output audit; exact charge/spin CLI; parser and completion markers; input/binary hashes; scheduler reconciliation before molecular launch.',
        evaluation='S1 and state-index E/f on available ordered singlets; all30 summary only where available, with denominators. Spectra use unchanged benchmark broadening/regions where comparable. Report method error and runtime separately from geometry generation.',
        spin_provenance=[{'file':'PostDoc_papers/tmQMg.pdf','page':6,'sha256':sha256_file(root/'PostDoc_papers/tmQMg.pdf')},
                         {'file':'PostDoc_papers/tmQMg_STAR.pdf','page':4,'sha256':sha256_file(root/'PostDoc_papers/tmQMg_STAR.pdf')}],
        input_sha256={str(p.relative_to(root)):sha256_file(p) for p in [split_path,parent_path,inventory_path,base/'task_065_inner.json',Path(__file__)]},
        human_authorization='OK proceed with the bounded sTDA-xTB comparison and all remaining computations. Keep the automatic follow-up, don\'t duplicate jobs, preserve failures, and notify me only about meaningful results or problems. Ensure everything is done 100% correctly',
        test_or_held_domain_inference=False)
    with out.open('x') as stream:
        json.dump(protocol, stream, indent=2)
    print(len(records), 'selected;', sum(not r['preflight_exclusions'] for r in records), 'passed static geometry/element/electron checks')


if __name__ == '__main__':
    main()
