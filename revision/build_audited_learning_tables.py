"""Export frozen learning results and existing paired intervals; no rescoring."""
import json
import math
from pathlib import Path

from revision.build_audited_anchor_tables import sha

LABELS = {'painn_3d': 'PaiNN', 'graph_baseline_matched_capacity': 'Connectivity',
          'graph_unatq_matched_capacity': 'u-NatQ', 'graph_dnatq_matched_capacity': 'd-NatQ',
          'descriptor_geometry': 'XGB geometry', 'descriptor_structure_nbo_gs': 'XGB structure + NBO + GS'}
STUDIES = ('learning_0.01', 'learning_0.1', 'learning_0.5', 'learning_1.0')
SOLVENTS = ('gasphase', 'acetone')


# Validate the expected counts and numeric ranges of each reported row.
def check_row(row):
    if row['n'] != 7424 or row['visible_n'] != {'gasphase': 3097, 'acetone': 3046}[row['solvent']]:
        raise ValueError('Changed cohort or visible support')
    if row['train_n'] < 1 or not math.isclose(row['actual_fraction'], row['train_n']/59417, abs_tol=1e-12):
        raise ValueError('Incorrect training fraction')
    if any(not math.isfinite(row[k]) or row[k] < 0 for k in ('all30', 's1', 'visible')):
        raise ValueError('Invalid saved error')


# Check that every paired comparison has a finite estimate and a properly ordered interval.
def check_contrast(score, left, right, field):
    if left['ids_sha256'] != right['ids_sha256']:
        raise ValueError('Contrasts need identical ordered cohorts')
    count = left['visible_n'] if field == 'visible' else left['n']
    if score['n_molecules'] != count or not math.isclose(score['delta_mae'], left[field]-right[field], abs_tol=1e-10):
        raise ValueError('Saved paired difference or denominator differs')
    interval = score['ci95']
    if len(interval) != 2 or not all(math.isfinite(v) for v in interval) or interval[0] > interval[1]:
        raise ValueError('Invalid saved interval')


# Load the plan and verified files through a helper that checks their fingerprints before reading
# them.
def build(root):
    hashes = {}
    def read(name, expected=None):
        path = root/name
        hashes[name] = sha(path)
        if expected is not None and hashes[name] != expected:
            raise ValueError('Changed audited source: '+name)
        return json.loads(path.read_text())

    pair_audit = read('revision/results/available_final_contrasts_20261020_2220_audit.json')
    assert pair_audit['status'] == 'passed_available_contrast_crosscheck'
    pairs = read('revision/results/available_final_contrasts_20261020_2220.json', pair_audit['result_sha256'])
    plan = read('revision/protocol_generalization_evaluation.json', pairs['protocol_sha256'])
    # Select the learning-size tasks, then retrieve each completed run and its independent audit.
    coverage = read('revision/results/final_evaluation_audit_coverage_20261020_2222.json')
    covered = {r['task_id']: r for r in coverage['results']}
    # Select the planned studies by identifier and read their saved scores.
    tasks = [t for t in plan['tasks'] if t['study'] in STUDIES]
    assert len(tasks) == 23
    rows, run_hashes = [], {}
    for task in tasks:
        tid = task['task_id']
        base = f'revision/results/generalization_evaluation/task_{tid:03d}/'
        run_hashes[tid] = covered[tid]['run_sha256']
        run = read(base+'run.json', run_hashes[tid])
        for name, digest in covered[tid]['audits'].items():
            read(base+name, digest)
        assert all(run[k] == task[k] for k in ('study', 'condition', 'cohort'))
        # Extract the energy and other reported measurements for the correct cohort and solvent.
        assert run['cohort'] == 'eligible_original_test'
        metrics = read(base+'metrics.json', run['output_sha256']['metrics.json'])
        for solvent in SOLVENTS:
            energy = metrics['continuous']['energy']['solvents'][solvent]
            visible = metrics['continuous']['peak_energy']['solvents'][solvent]['by_output'][1]
            assert len(energy['by_output']) == 30 and all(s['n'] == 7424 for s in energy['by_output'])
            row = dict(task_id=tid, study=task['study'], condition=task['condition'], solvent=solvent,
                train_n=task['train_n'], actual_fraction=task['actual_molecule_fraction'],
                n=run['n'], visible_n=visible['n'], ids_sha256=run['ids_sha256'],
                all30=energy['molecule_weighted_mae'], s1=energy['by_output'][0]['mae'], visible=visible['mae'])
            check_row(row)
            rows.append(row)
    assert len({r['ids_sha256'] for r in rows}) == 1
    by_task = {(r['task_id'],r['solvent']): r for r in rows}
    # Match the paired comparisons to the audited task results before arranging them for publication.
    selected_pairs = []
    for pair in pairs['results']:
        spec = pair['specification']
        left, right = spec['left_task'], spec['right_task']
        if left not in run_hashes or right not in run_hashes:
            continue
        assert pair['index'] in pair_audit['checked']
        assert pair['left_run_sha256'] == run_hashes[left] and pair['right_run_sha256'] == run_hashes[right]
        for solvent in SOLVENTS:
            for name, field in [('E30_molecule_MAE_eV','all30'), ('S1_MAE_eV','s1'), ('visible_peak_energy_MAE_eV','visible')]:
                check_contrast(pair['scores'][name][solvent], by_task[left,solvent], by_task[right,solvent], field)
        selected_pairs.append(pair)
    unavailable = plan['unavailable_conditions']
    assert len(unavailable) == 1 and unavailable[0]['study'] == 'learning_0.1' and unavailable[0]['condition'] == 'painn_3d'
    assert unavailable[0]['failed_seeds'] == [1409281222, 2696188251]
    # Write the machine-readable results and format the table for each solvent.
    output = root/'revision/tables/audited_learning_20261021'
    output.mkdir(exist_ok=False)
    result = dict(status='exported_from_audited_metrics', rows=rows, paired_comparisons=selected_pairs,
        unavailable_conditions=unavailable, unavailable_learning_contrasts=plan['unavailable_contrasts'],
        bootstrap=pairs['bootstrap'], input_sha256=hashes, script_sha256=sha(Path(__file__)),
        new_inference=False, new_scoring=False, new_selection=False,
        limitations='Same historically examined original-test cohort, not fresh confirmatory data. Conditional frozen-ensemble intervals do not measure training-seed uncertainty. Learning curves do not establish OOD transfer or equal input-generation costs.')
    (output/'evidence.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    by_key = {(r['study'],r['condition'],r['solvent']):r for r in rows}
    for solvent in SOLVENTS:
        lines = [r'\begin{table}[htbp]', r'\centering\color{red}\small',
            '\\caption{\\textcolor{red}{Learning-size comparison in '+('the gas phase' if solvent=='gasphase' else 'acetone')+
            r'. All30, S$_1$ and visible-peak energy MAEs are in eV. All models use the same 7,424 eligible original-test complexes; visible support is '+
            ('3,097' if solvent=='gasphase' else '3,046')+
            r'. Counts are actual training molecules, not nominal subset percentages. Graph models are capacity-matched. The unavailable PaiNN condition retains both failed fixed seeds; no reduced ensemble or imputation is used.}}',
            r'\label{tab:learning_'+solvent+'}',r'\begin{tabular}{llrrr}',r'\toprule',
            r'Training $n$ & Model & All30 & S$_1$ & Visible peak \\',r'\midrule']
        # Fill in the training-size and model combinations. An unavailable PaiNN result is
        # represented explicitly instead of inventing a score.
        for study in STUDIES:
            for condition,label in LABELS.items():
                row = by_key.get((study,condition,solvent))
                if row is None:
                    assert (study,condition)==('learning_0.1','painn_3d')
                    lines.append(r'6,058 & PaiNN & \multicolumn{3}{c}{Unavailable: two failed seeds} \\')
                else:
                    lines.append(f"{row['train_n']:,} & {label} & {row['all30']:.3f} & {row['s1']:.3f} & {row['visible']:.3f} "+r'\\')
            if study!=STUDIES[-1]: lines.append(r'\midrule')
        lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}',r'\FloatBarrier','']
        (output/(solvent+'.tex')).write_text('\n'.join(lines))
    print(json.dumps(dict(rows=len(rows),paired_comparisons=len(selected_pairs),output=str(output))))


if __name__ == '__main__':
    build(Path(__file__).resolve().parents[1])
