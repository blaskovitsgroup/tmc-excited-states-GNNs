"""Run one frozen gas-phase validation case without overwriting any attempt."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

from revision.stda_outputs import check_ground, parse_states
from tmqmg_es.provenance import sha256_file


# Verify the execution plan, select the molecule and create a fresh case directory so an old
# calculation cannot be overwritten.
def main(index):
    root = Path(__file__).resolve().parents[1]
    assert root == Path('/scratch/ismael/V3_After_Rev')
    execution = json.loads((root / 'revision/protocol_stda_execution_20261020.json').read_text())
    for relative, digest in execution['file_sha256'].items():
        assert sha256_file(root / relative) == digest, relative
    inputs = json.loads((root / execution['inputs']).read_text())
    row = inputs['records'][index]
    assert not row['preflight_exclusions'] and row['partition'] == 'val'
    out = root / 'revision/results/stda_validation_20261020' / f'case_{index:03d}_{row["id"]}'
    out.mkdir(parents=True, exist_ok=False)
    receipt = dict(status='started', index=index, molecule=row, job_id=os.environ.get('SLURM_JOB_ID'),
        execution_sha256=sha256_file(root / 'revision/protocol_stda_execution_20261020.json'),
        commands=[], test_or_held_domain_inference=False, geometry_changed=False)
    (out / 'started.json').write_text(json.dumps(receipt, indent=2) + '\n')

    # Run each external command in the case directory and capture its log, elapsed time and failure
    # status.
    def run(command, name):
        start = time.monotonic()
        with (out / name).open('x') as stream:
            try:
                result = subprocess.run(command, cwd=out, stdout=stream, stderr=subprocess.STDOUT,
                                        timeout=execution['timeout_seconds_per_stage'])
            except subprocess.TimeoutExpired:
                receipt['commands'].append(dict(command=command, timeout=True, seconds=time.monotonic()-start))
                raise
        receipt['commands'].append(dict(command=command, returncode=result.returncode,
                                        seconds=time.monotonic()-start))
        result.check_returncode()

    try:
        source = root / row['xyz']
        # Set up the executable paths and run the ground-state calculation. Check its output before
        # handing the wavefunction to the excited-state program.
        assert sha256_file(source) == row['xyz_sha256']
        shutil.copyfile(source, out / 'input.xyz')
        assert sha256_file(out / 'input.xyz') == row['xyz_sha256']
        producer = root / execution['producer']
        consumer = root / execution['consumer']
        os.environ['XTB4STDAHOME'] = str(producer.parent.parent)
        os.environ['STD2HOME'] = str(consumer.parent.parent)
        run([str(producer), 'input.xyz', '-chrg', str(row['charge']), '-uhf', '0'], 'ground_state.log')
        check_ground((out / 'ground_state.log').read_text(), (out / 'wfn.xtb').read_bytes(),
                     row['n_atoms'], row['charge'])
        # Parse the excited states and record how many were recovered. On failure, keep the attempt
        # and its output fingerprints for later investigation.
        run([str(consumer), '-xtb', '-e', str(execution['energy_window_eV'])], 'excited_state.log')
        states = parse_states((out / 'tda.dat').read_text(), (out / 'excited_state.log').read_text())
        receipt.update(status='completed_pending_independent_audit', states=states,
                       n_states=len(states), all30_available=len(states) >= 30)
    except Exception:
        receipt.update(status='failed_preserved', traceback=traceback.format_exc())
        raise
    finally:
        receipt['output_sha256'] = {p.name:sha256_file(p) for p in out.iterdir() if p.is_file()}
        (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, required=True, choices=range(60))
    main(parser.parse_args().index)
