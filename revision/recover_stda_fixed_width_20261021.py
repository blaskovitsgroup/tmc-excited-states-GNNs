"""Recover SALTMO's fixed-width printed table without changing frozen outputs."""
import argparse
import json
import math
from pathlib import Path
import re
import struct

from revision.audit_stda_case import digest, wavefunction_records


def printed_rows(log):
    if log.count('state    eV') != 1 or 'sTDA done.' not in log:
        raise ValueError('Unexpected printed state table')
    block = log.split('state    eV', 1)[1].split('alpha tensor', 1)[0]
    rows = []
    # Read the state table from the printed log using the original column positions.
    for line in block.splitlines()[1:]:
        if not line.strip():
            continue
        if len(line) < 44:
            raise ValueError('Truncated fixed-width row')
        # Pinned stda.f format 11: i5,f9.3,f8.1,2f11.4, then amplitudes.
        fields = [line[:5], line[5:14], line[14:22], line[22:33], line[33:44]]
        values = [int(fields[0])] + [float(x) for x in fields[1:]]
        if values[0] != len(rows)+1 or not all(math.isfinite(x) for x in values):
            raise ValueError('Invalid state inventory or nonfinite printed value')
        rows.append(values)
    if not rows:
        raise ValueError('Empty state table')
    return rows


def main(native=False):
    root = Path(__file__).resolve().parents[1]
    # Limit recovery to the archived SALTMO calculation so its output can be checked against the original receipt.
    case = root/'revision/results/stda_validation_20261020/case_025_SALTMO'
    original = case/'receipt.json'
    receipt = json.loads(original.read_text())
    assert receipt['status'] == 'failed_preserved' and receipt['index'] == 25
    assert 'State absent from printed table' in receipt['traceback']
    execution_path = root/'revision/protocol_stda_execution_20261020.json'
    execution = json.loads(execution_path.read_text())
    assert digest(execution_path) == receipt['execution_sha256']
    absent = []
    for name, expected in execution['file_sha256'].items():
        if not (root/name).exists(): absent.append(name)
        else: assert digest(root/name) == expected, name
    assert not absent if native else set(absent) <= {execution['producer'],execution['consumer']}
    for name, expected in receipt['output_sha256'].items():
        assert Path(name).name == name and digest(case/name) == expected, name
    inputs = json.loads((root/execution['inputs']).read_text())
    molecule = inputs['records'][25]
    assert receipt['molecule'] == molecule and molecule['partition'] == 'val'
    assert not molecule['preflight_exclusions'] and not receipt['geometry_changed']
    assert not receipt['test_or_held_domain_inference']
    assert digest(case/'input.xyz') == molecule['xyz_sha256'] == digest(root/molecule['xyz'])
    remote = Path('/scratch/ismael/V3_After_Rev')
    commands = receipt['commands']
    assert len(commands)==2 and all(c['returncode']==0 and c['seconds']>0 for c in commands)
    assert commands[0]['command']==[str(remote/execution['producer']),'input.xyz','-chrg','0','-uhf','0']
    assert commands[1]['command']==[str(remote/execution['consumer']),'-xtb','-e',str(execution['energy_window_eV'])]
    ground=(case/'ground_state.log').read_text()
    assert 'SCC done.' in ground and 'wall time for all' in ground
    for label, expected in [('number of atoms',40),('charge',0),('spin',0)]:
        values=re.findall(r'^\s*'+label+r'\s*:\s*([-+\d.]+)',ground,re.M)
        assert len(values)==1 and float(values[0])==expected
    records=wavefunction_records((case/'wfn.xtb').read_bytes())
    assert records[0]==struct.pack('<i',1)
    assert len(records[1])==16 and struct.unpack_from('<i',records[1])[0]==40
    source=root/'revision/third_party/std2_build_20261020/stda.f'
    assert 'format(i5,f9.3,f8.1,2f11.4' in source.read_text()
    log=(case/'excited_state.log').read_text()
    printed=printed_rows(log)
    text=(case/'tda.dat').read_text()
    assert text.count('DATXY')==1
    table=[[float(x.replace('D','E')) for x in line.split()] for line in text.split('DATXY')[1].splitlines() if line.strip()]
    assert len(table)==len(printed)==int(re.findall(r'(\d+)\s+roots found',log)[-1])
    for i,(row,p) in enumerate(zip(table,printed)):
        assert len(row)==6 and all(math.isfinite(x) for x in row)
        assert row[0]==p[0]==i+1 and row[1]>0 and min(row[2:4])>=0
        assert i==0 or row[1]>=table[i-1][1]
        assert abs(row[1]-p[1])<=.00056 and abs(row[2]-p[3])<=.000056 and abs(row[5]-p[4])<=.000056
    result=dict(status='passed_fixed_width_recovery_audit',native=native,
        original_failure_preserved=True,original_receipt_sha256=digest(original),
        output_sha256=receipt['output_sha256'],execution_sha256=digest(execution_path),
        parser_sha256=digest(Path(__file__)),upstream_format_source_sha256=digest(source),
        n_states=len(table),all30_available=len(table)>=30,wavefunction_records=len(records),
        columns=['state','energy_eV','f_length','f_velocity','rotational_length','rotational_velocity'],states=table,
        new_calculation=False,scientific_comparison_complete=False,
        caveat='Very low first excitation retained. Printed alpha-tensor field overflow is present outside the state table; alpha is not used or claimed validated. No change to state validity bounds or chemistry settings.')
    out=case/('native_fixed_width_recovery.json' if native else 'local_fixed_width_recovery.json')
    with out.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(dict(status=result['status'],native=native,states=len(table),first_state=table[0])))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--native',action='store_true')
    main(p.parse_args().native)
