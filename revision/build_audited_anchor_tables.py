"""Export existing audited metrics, without predictions, fitting or rescoring."""
import hashlib
import json
from pathlib import Path


LABELS = {65: 'PaiNN', 66: 'Connectivity (capacity-matched)',
          67: 'u-NatQ (capacity-matched)', 68: 'd-NatQ (capacity-matched)',
          69: 'XGBoost, geometry', 70: 'XGBoost, structure + NBO + GS'}
SOLVENTS = ('gasphase', 'acetone')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_pair(score, left, right, count):
    # Recompute the signed difference between the two errors and verify the number of molecules behind it.
    if abs(score['delta_mae'] - (left - right)) > 1e-10 or score['n_molecules'] != count:
        raise ValueError('Paired score or common-cohort denominator differs')
    if not score['ci95'][0] <= score['delta_mae'] <= score['ci95'][1]:
        raise ValueError('Point estimate outside saved interval')


def build(root):
    hashes = {}

    def read(relative, expected=None):
        path = root / relative
        hashes[relative] = sha(path)
        if expected is not None and hashes[relative] != expected:
            raise ValueError('Changed audited artifact: ' + relative)
        return json.loads(path.read_text())

    coverage = read('revision/results/final_evaluation_audit_coverage_20261020_2222.json')
    audited = {r['task_id']: r for r in coverage['results']}
    pair_audit = read('revision/results/available_final_contrasts_20261020_2220_audit.json')
    pairs = read('revision/results/available_final_contrasts_20261020_2220.json', pair_audit['result_sha256'])
    rows = []
    run_hashes = {}
    cohort_hash = None
    for task_id, label in LABELS.items():
        base = f'revision/results/generalization_evaluation/task_{task_id:03d}/'
        run = read(base + 'run.json', audited[task_id]['run_sha256'])
        run_hashes[task_id] = audited[task_id]['run_sha256']
        for name, digest in audited[task_id]['audits'].items():
            read(base + name, digest)
        if run['study'] != 'learning_1.0' or run['cohort'] != 'eligible_original_test' or run['n'] != 7424:
            raise ValueError('Wrong anchor cohort')
        if cohort_hash is None:
            cohort_hash = run['ids_sha256']
        if run['ids_sha256'] != cohort_hash:
            raise ValueError('Different ordered cohorts')
        metrics = read(base + 'metrics.json', run['output_sha256']['metrics.json'])
        for solvent in SOLVENTS:
            energy = metrics['continuous']['energy']['solvents'][solvent]
            visible = metrics['continuous']['peak_energy']['solvents'][solvent]['by_output'][1]
            if len(energy['by_output']) != 30 or any(v['n'] != 7424 for v in energy['by_output']):
                raise ValueError('Incomplete state support')
            if visible['n'] != {'gasphase': 3097, 'acetone': 3046}[solvent]:
                raise ValueError('Visible denominator differs')
            if abs(energy['pooled']['mae'] - energy['molecule_weighted_mae']) > 1e-10:
                raise ValueError('Pooled and molecule-weighted scores differ')
            rows.append(dict(task_id=task_id, label=label, solvent=solvent,
                all30_mae_eV=energy['molecule_weighted_mae'], S1_mae_eV=energy['by_output'][0]['mae'],
                visible_mae_eV=visible['mae'], all30_molecules=7424, visible_molecules=visible['n']))
    # Look up each score by both experiment and solvent so the paired difference compares like with like.
    by_key = {(r['task_id'], r['solvent']): r for r in rows}
    comparisons = []
    for index in (86, 87):
        if index not in pair_audit['checked']:
            raise ValueError('Comparison was not audited')
        pair = next(p for p in pairs['results'] if p['index'] == index)
        left, right = pair['specification']['left_task'], pair['specification']['right_task']
        if left not in (69, 70) or right != 65:
            raise ValueError('Unexpected comparison')
        if pair['left_run_sha256'] != run_hashes[left] or pair['right_run_sha256'] != run_hashes[right]:
            raise ValueError('Comparison run binding differs')
        for solvent in SOLVENTS:
            for name, field, countfield in [('E30_molecule_MAE_eV', 'all30_mae_eV', 'all30_molecules'),
                    ('S1_MAE_eV', 'S1_mae_eV', 'all30_molecules'),
                    ('visible_peak_energy_MAE_eV', 'visible_mae_eV', 'visible_molecules')]:
                score = pair['scores'][name][solvent]
                check_pair(score, by_key[left, solvent][field], by_key[right, solvent][field],
                           by_key[left, solvent][countfield])
        comparisons.append(pair)
    output = root / 'revision/tables/audited_anchors_20261021'
    output.mkdir(parents=True, exist_ok=False)
    result = dict(status='exported_from_audited_metrics', rows=rows, paired_comparisons=comparisons,
        input_sha256=hashes, cohort_ids_sha256=cohort_hash, new_inference=False, new_scoring=False,
        limitation='Historically examined original-test cohort, not fresh confirmatory data; comparisons do not equalize input-generation costs.')
    with (output / 'evidence.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    lines = [r'\begin{table}[htbp]', r'\centering', r'\color{red}', r'\small',
        r'\caption{\textcolor{red}{Expanded comparison on the same 7,424 eligible original-test complexes, with KADCOI excluded. All entries are five-member ensembles selected using validation data. MAEs are in eV. The all30 metric averages the errors of the 30 state energies within each molecule, then across molecules. S$_1$ uses all 7,424 complexes. Visible-peak energy uses 3,097 gas-phase and 3,046 acetone reference-defined visible maxima, independently of predicted band presence. The geometry descriptor tier uses 295 molecular features; the structure + NBO + GS tier uses 2,487, plus a solvent flag for each shared-environment model. The latter tier requires additional quantum-chemical inputs. Historical test exposure means this is not a fresh confirmatory holdout.}}',
        r'\label{tab:expanded_anchors}', r'\begin{tabular}{llrrr}', r'\toprule',
        r'Model & Environment & All30 & S$_1$ & Visible peak \\', r'\midrule']
    for r in rows:
        lines.append(f"{r['label']} & {'Gas phase' if r['solvent']=='gasphase' else 'Acetone'} & {r['all30_mae_eV']:.3f} & {r['S1_mae_eV']:.3f} & {r['visible_mae_eV']:.3f} " + r'\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
    with (output / 'energy_table.tex').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps({'rows': len(rows), 'paired_comparisons_bound': len(comparisons), 'output': str(output)}))


if __name__ == '__main__':
    build(Path(__file__).resolve().parents[1])
