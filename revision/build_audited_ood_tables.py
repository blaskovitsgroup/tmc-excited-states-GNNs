"""Export existing audited OOD metrics and paired intervals without rescoring."""
import json
import math
from pathlib import Path
from revision.build_audited_anchor_tables import sha
from revision.build_audited_learning_tables import LABELS, check_contrast

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {'metal_Fe': 'Fe holdout', 'metal_Ru': 'Ru holdout', 'metal_Ir': 'Ir holdout',
           'charge_-1': 'Charge -1 holdout', 'charge_+1': 'Charge +1 holdout',
           'size_above_72_atoms': 'Size above 72 atoms',
           'triphenylphosphine': 'Triphenylphosphine holdout', '2_2_bipyridine': "2,2'-Bipyridine holdout"}


# Read the evaluation and audit records, checking file identity before using their values.
def main():
    hashes = {}
    def read(name, expected=None):
        path = ROOT/name
        digest = sha(path)
        if expected is not None:
            assert digest == expected, name
        hashes[name] = digest
        return json.loads(path.read_text())
    audit = read('revision/results/available_final_contrasts_20261020_2220_audit.json')
    assert audit['status'] == 'passed_available_contrast_crosscheck'
    pairs = read('revision/results/available_final_contrasts_20261020_2220.json', audit['result_sha256'])
    plan = read('revision/protocol_generalization_evaluation.json', pairs['protocol_sha256'])
    coverage = read('revision/results/final_evaluation_audit_coverage_20261020_2222.json')
    covered = {r['task_id']: r for r in coverage['results']}
    tasks = [t for t in plan['tasks'] if t['study'] in STUDIES]
    assert len(tasks) == 48
    # Walk through the planned tasks. Preserve the two documented failures separately and read
    # metrics for the successful evaluations.
    rows, failures, runs = [], [], {}
    for task in tasks:
        tid = task['task_id']
        base = f'revision/results/generalization_evaluation/task_{tid:03d}/'
        # Read the two failure records where a valid evaluation was unavailable.
        if tid in (15, 30):
            failure = read(base+'failure.json')
            assert failure['task_id'] == tid
            failures.append(dict(task=task, failure_sha256=hashes[base+'failure.json']))
            continue
        run = read(base+'run.json', covered[tid]['run_sha256'])
        runs[tid] = hashes[base+'run.json']
        for name, digest in covered[tid]['audits'].items():
            read(base+name, digest)
        assert all(run[k] == task[k] for k in ('study', 'condition', 'cohort'))
        # Check the scored cohort and extract the energy measurements and available-case counts for
        # each solvent.
        metrics = read(base+'metrics.json', run['output_sha256']['metrics.json'])
        for solvent in ('gasphase', 'acetone'):
            energy = metrics['continuous']['energy']['solvents'][solvent]
            visible = metrics['continuous']['peak_energy']['solvents'][solvent]['by_output'][1]
            assert len(energy['by_output']) == 30
            assert all(v['n'] == run['n'] for v in energy['by_output'])
            row = dict(task_id=tid, study=task['study'], condition=task['condition'], solvent=solvent,
                n=run['n'], visible_n=visible['n'], ids_sha256=run['ids_sha256'],
                all30=energy['molecule_weighted_mae'], s1=energy['by_output'][0]['mae'], visible=visible['mae'])
            assert all(math.isfinite(row[k]) and row[k]>=0 for k in ('all30','s1','visible'))
            rows.append(row)
    by_task = {(r['task_id'],r['solvent']):r for r in rows}
    # Match each paired comparison to the relevant held-domain tasks. The two sides need to describe
    # the same experimental question.
    selected = []
    for pair in pairs['results']:
        spec = pair['specification']
        left,right = spec['left_task'],spec['right_task']
        if left not in runs or right not in runs:
            continue
        assert pair['index'] in audit['checked']
        assert pair['left_run_sha256'] == runs[left] and pair['right_run_sha256'] == runs[right]
        for solvent in ('gasphase','acetone'):
            for name,field in [('E30_molecule_MAE_eV','all30'),('S1_MAE_eV','s1'),('visible_peak_energy_MAE_eV','visible')]:
                check_contrast(pair['scores'][name][solvent], by_task[left,solvent], by_task[right,solvent], field)
        selected.append(pair)
    assert len(rows)==92 and len(selected)==57 and len(pairs['unavailable'])==7
    # Export the machine-readable measurements and format the publication tables, including the
    # records of unavailable results.
    output=ROOT/'revision/tables/audited_ood_20261021'
    output.mkdir(exist_ok=False)
    evidence=dict(status='exported_audited_ood_metrics',rows=rows,paired_comparisons=selected,
        failures=failures, unavailable_contrasts=pairs['unavailable'], bootstrap=pairs['bootstrap'],
        input_sha256=hashes,script_sha256=sha(Path(__file__)),new_inference=False,new_scoring=False)
    with (output/'evidence.json').open('x') as stream:
        json.dump(evidence,stream,indent=2,allow_nan=False)
        stream.write('\n')
    for study,label in STUDIES.items():
        lines=[]
        for solvent in ('gasphase','acetone'):
            lines += [r'\begin{table}[htbp]',r'\centering\small\color{red}',
                r'\caption{\textcolor{red}{'+label+'; '+solvent+r'. Energy MAEs (eV) from frozen ensembles. $n$ is the all-state cohort; $n_{\rm vis}$ is reference-defined visible support. Failed conditions are unavailable, not reduced ensembles.}}',
                r'\begin{tabular}{lrrrrr}\toprule',r'Model & $n$ & $n_{\rm vis}$ & All30 & S$_1$ & Visible \\\midrule']
            for task in [t for t in tasks if t['study']==study]:
                key=task['task_id'],solvent
                if key not in by_task:
                    lines.append(LABELS[task['condition']]+r' & \multicolumn{5}{c}{Unavailable: numerical failure} \\')
                else:
                    r=by_task[key]
                    lines.append(f"{LABELS[r['condition']]} & {r['n']} & {r['visible_n']} & {r['all30']:.4f} & {r['s1']:.4f} & {r['visible']:.4f}"+r' \\')
            lines += [r'\bottomrule\end{tabular}',r'\end{table}']
        with (output/(study+'.tex')).open('x') as stream:
            stream.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(rows=len(rows),paired_comparisons=len(selected),failures=len(failures))))


if __name__=='__main__':
    main()
