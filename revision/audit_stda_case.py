"""Independent byte, interface and state-table audit; performs no inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wavefunction_records(data):
    records = []
    offset = 0
    # Walk through the binary wavefunction one record at a time. Each record stores its byte length at both ends.
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError('Truncated wavefunction record')
        size = struct.unpack_from('<i', data, offset)[0]
        end = offset + 4 + size
        if size < 0 or end + 4 > len(data):
            raise ValueError('Invalid wavefunction record length')
        if struct.unpack_from('<i', data, end)[0] != size:
            raise ValueError('Wavefunction record markers disagree')
        records.append(data[offset + 4:end])
        offset = end + 4
    return records


def audit(root, case, native=False):
    receipt = json.loads((case / 'receipt.json').read_text())
    execution_path = root / 'revision/protocol_stda_execution_20261020.json'
    execution = json.loads(execution_path.read_text())
    assert receipt['execution_sha256'] == digest(execution_path)
    absent = []
    for relative, expected in execution['file_sha256'].items():
        path = root / relative
        if not path.exists():
            absent.append(relative)
        else:
            assert digest(path) == expected, relative
    if native:
        assert not absent, absent
    else:
        assert set(absent) <= {execution['producer'], execution['consumer']}, absent
    inputs = json.loads((root / execution['inputs']).read_text())
    row = inputs['records'][receipt['index']]
    assert receipt['molecule'] == row
    assert row['partition'] == 'val' and not row['preflight_exclusions']
    assert receipt['status'] == 'completed_pending_independent_audit'
    assert receipt['geometry_changed'] is False
    assert receipt['test_or_held_domain_inference'] is False
    # A completed case needs both program logs and the numerical outputs that let us check their contents.
    required = {'started.json', 'input.xyz', 'ground_state.log', 'excited_state.log', 'wfn.xtb', 'tda.dat'}
    assert required <= set(receipt['output_sha256'])
    for name, expected in receipt['output_sha256'].items():
        assert Path(name).name == name
        assert digest(case / name) == expected, name
    assert digest(case / 'input.xyz') == row['xyz_sha256'] == digest(root / row['xyz'])
    commands = receipt['commands']
    remote = Path('/scratch/ismael/V3_After_Rev')
    assert len(commands) == 2
    assert commands[0]['command'] == [str(remote / execution['producer']), 'input.xyz', '-chrg', str(row['charge']), '-uhf', '0']
    assert commands[1]['command'] == [str(remote / execution['consumer']), '-xtb', '-e', str(execution['energy_window_eV'])]
    assert all(c['returncode'] == 0 and math.isfinite(c['seconds']) and c['seconds'] > 0 for c in commands)
    ground = (case / 'ground_state.log').read_text()
    excited = (case / 'excited_state.log').read_text()
    assert 'SCC done.' in ground and 'wall time for all' in ground
    for label, expected in [('number of atoms', row['n_atoms']), ('charge', row['charge']), ('spin', 0)]:
        matches = re.findall(r'^\s*' + label + r'\s*:\s*([-+\d.]+)', ground, re.M)
        assert len(matches) == 1 and float(matches[0]) == expected, label
    records = wavefunction_records((case / 'wfn.xtb').read_bytes())
    assert records[0] == struct.pack('<i', 1)
    assert len(records[1]) == 16 and struct.unpack_from('<i', records[1])[0] == row['n_atoms']
    assert 'sTDA done.' in excited
    data = (case / 'tda.dat').read_text().split('DATXY')
    assert len(data) == 2
    table = [[float(x.replace('D', 'E')) for x in line.split()] for line in data[1].splitlines() if line.strip()]
    assert table and all(len(r) == 6 and all(math.isfinite(v) for v in r) for r in table)
    counts = re.findall(r'(\d+)\s+roots found', excited)
    assert len(table) == int(counts[-1]) == receipt['n_states'] == len(receipt['states'])
    assert receipt['all30_available'] == (len(table) >= 30)
    printed = {}
    for line in excited.rsplit('state    eV', 1)[-1].splitlines():
        fields = line.split()
        if len(fields) >= 5 and fields[0].isdigit():
            try:
                printed[int(fields[0])] = [float(x) for x in fields[1:5]]
            except ValueError:
                pass
    columns = ['state', 'energy_eV', 'f_length', 'f_velocity', 'rotational_length', 'rotational_velocity']
    for i, values in enumerate(table):
        assert values[0] == i + 1 and values[1] > 0 and min(values[2:4]) >= 0
        assert i == 0 or values[1] >= table[i - 1][1]
        assert values == [receipt['states'][i][key] for key in columns]
        logrow = printed[i + 1]
        assert abs(logrow[0] - values[1]) <= 0.00056
        assert abs(logrow[2] - values[2]) <= 0.000056
        assert abs(logrow[3] - values[5]) <= 0.000056
    return dict(status='passed', case=case.name, index=receipt['index'], molecule=row['id'],
                receipt_sha256=digest(case / 'receipt.json'), execution_sha256=digest(execution_path),
                native=native, unavailable_local_binaries=absent, output_files_checked=len(receipt['output_sha256']),
                wavefunction_records=len(records), states_checked=len(table), all30_available=len(table) >= 30,
                checks='Frozen inputs/commands/hashes; complete Fortran records; all DATXY columns versus receipt, E/fL/Rv versus printed table; finite ordered states; termination markers',
                scientific_comparison_complete=False, new_inference=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('case', type=Path)
    parser.add_argument('--native', action='store_true')
    args = parser.parse_args()
    result = audit(Path(__file__).resolve().parents[1], args.case, args.native)
    output = args.case / ('native_independent_audit.json' if args.native else 'local_independent_audit.json')
    with output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))
