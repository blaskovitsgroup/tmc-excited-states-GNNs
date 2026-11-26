"""Strict parser for the pinned sTDA DATXY output, with raw-log cross-checks."""
import math
import re
import struct


def parse_states(text, log):
    if 'sTDA done.' not in log:
        raise ValueError('Missing scientific completion marker')
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines.count('DATXY') != 1 or lines[1] not in ('UV', 'VELO'):
        raise ValueError('Unknown spectral output layout')
    rows = []
    # Read the numerical state records that follow the DATXY marker.
    for line in lines[lines.index('DATXY') + 1:]:
        fields = line.split()
        if len(fields) != 6:
            raise ValueError('Incomplete state row')
        state = int(fields[0])
        values = [float(x.replace('D', 'E')) for x in fields[1:]]
        if not all(math.isfinite(x) for x in values):
            raise ValueError('Nonfinite state row')
        energy, fl, fv, rl, rv = values
        if state != len(rows) + 1 or energy <= 0 or min(fl, fv) < 0:
            raise ValueError('Invalid state index, energy or oscillator strength')
        if rows and energy < rows[-1]['energy_eV']:
            raise ValueError('Unordered states')
        rows.append(dict(state=state, energy_eV=energy, f_length=fl, f_velocity=fv,
                         rotational_length=rl, rotational_velocity=rv))
    counts = re.findall(r'(\d+)\s+roots found', log)
    if not rows or not counts or len(rows) != int(counts[-1]):
        raise ValueError('Incomplete root inventory')
    table = log.rsplit('state    eV', 1)[-1]
    printed = {}
    # Parse the independently printed state table so the extracted numerical records can be checked against the log.
    for line in table.splitlines():
        fields = line.split()
        if len(fields) >= 5 and fields[0].isdigit():
            try:
                printed[int(fields[0])] = (float(fields[1]), float(fields[3]))
            except ValueError:
                continue
    for row in rows:
        if row['state'] not in printed:
            raise ValueError('State absent from printed table')
        energy, fl = printed[row['state']]
        if abs(energy - row['energy_eV']) > 0.00056 or abs(fl - row['f_length']) > 0.000056:
            raise ValueError('Energy or length-gauge strength disagrees with log')
    return rows


def check_ground(log, wavefunction, n_atoms, charge):
    if 'SCC done.' not in log or 'wall time for all' not in log:
        raise ValueError('Missing ground-state completion markers')
    for label, expected in [('number of atoms', n_atoms), ('charge', charge), ('spin', 0.0)]:
        match = re.search(r'^\s*' + label + r'\s*:\s*([-+\d.]+)', log, re.M)
        if match is None or float(match.group(1)) != expected:
            raise ValueError('Unexpected ground-state ' + label)
    if len(wavefunction) < 36 or struct.unpack('<iii', wavefunction[:12]) != (4, 1, 4):
        raise ValueError('Not the pinned32-bit restricted wavefunction interface')
    if struct.unpack('<i', wavefunction[12:16])[0] != 16 or struct.unpack('<i', wavefunction[16:20])[0] != n_atoms:
        raise ValueError('Wavefunction atom count/layout differs')
