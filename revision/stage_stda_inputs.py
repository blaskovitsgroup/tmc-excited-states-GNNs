"""Copy the fixed validation inputs from the already used immutable XYZ source."""
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

from tmqmg_es.config import SYMBOL_TO_Z


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    assert root == Path('/scratch/ismael/V3_After_Rev')
    protocol_path = root / 'revision/protocol_stda_subset_20261020.json'
    protocol = json.loads(protocol_path.read_text())
    dest = root / 'revision/data/stda_inputs_20261020'
    assert not dest.exists(), 'Preserve prior staging'
    match_path = root / 'revision/data/tmQM_2024/matched_geometries.csv'
    matching = json.loads((match_path.parent / 'matching.json').read_text())
    assert sha(match_path) == matching['matched_table_sha256']
    with match_path.open() as stream:
        expected = {row['id']: row['dft_sha256'] for row in csv.DictReader(stream)}
    # Use the parameter inventory and validation split to determine which elements and molecules are eligible.
    allowed = set(json.loads((root / 'revision/results/stda_parameter_inventory_20261020.json').read_text())['common_explicit_atomic_numbers'])
    val = set(json.loads((root / 'outputs/phase1/splits/development.json').read_text())['val'])
    dest.mkdir()
    (dest / 'xyz').mkdir()
    rows = []
    # Stage coordinates for the previously selected molecules in the order recorded by the protocol.
    for original in protocol['records']:
        row = dict(original)
        molecule_id = row['id']
        assert molecule_id in val
        source = Path('/scratch/ismael/tmqmg_es_data/xyz') / (molecule_id + '.xyz')
        row['preflight_exclusions'] = []
        if not source.is_file() or molecule_id not in expected:
            row['preflight_exclusions'].append('missing_original_hashed_geometry')
            rows.append(row)
            continue
        assert not source.is_symlink() and sha(source) == expected[molecule_id]
        target = dest / 'xyz' / source.name
        with source.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        assert sha(source) == sha(target) == expected[molecule_id]
        lines = target.read_text().splitlines()
        atoms = [line.split() for line in lines[2:] if line.strip()]
        assert int(lines[0]) == len(atoms) == row['n_atoms']
        assert all(len(a) == 4 and all(math.isfinite(float(v)) for v in a[1:]) for a in atoms)
        numbers = [SYMBOL_TO_Z[a[0]] for a in atoms]
        assert sum(numbers) - row['charge'] == row['n_electrons']
        if row['n_electrons'] % 2:
            row['preflight_exclusions'].append('odd_electron_count')
        absent = sorted(set(numbers) - allowed)
        if absent:
            row['preflight_exclusions'].append('missing_parameter_blocks:' + ','.join(map(str, absent)))
        row.update(xyz=str(target.relative_to(root)), xyz_sha256=sha(target), atomic_numbers=sorted(set(numbers)),
                   read_only_original=str(source))
        rows.append(row)
    report = dict(status='fixed_subset_input_staging_complete', protocol_sha256=sha(protocol_path),
        matched_geometry_table_sha256=sha(match_path), records=rows, script_sha256=sha(Path(__file__)),
        original_sources_modified=False, selection_changed=False, targets_read=False,
        note='Supersedes missing_audited_geometry availability notes from incomplete local staging; no chemical failure removed or molecule replaced.')
    (dest / 'readiness.json').write_text(json.dumps(report, indent=2) + '\n')
    print(len(rows), 'fixed cases;', sum(not row['preflight_exclusions'] for row in rows), 'input checks passed')


if __name__ == '__main__':
    main()
