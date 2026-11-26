"""Format hash-bound saved anchor metrics; no predictions or rescoring."""
import json
import math
from pathlib import Path

from build_audited_anchor_tables import LABELS, SOLVENTS, sha


VISIBLE = {'gasphase': 3097, 'acetone': 3046}
CLASSES = ['ddT', 'LLCT', 'MLCT', 'LMCT']


def checked_read(root, relative, digest):
    path = root / relative
    if sha(path) != digest:
        raise ValueError('Changed bound source: ' + relative)
    return json.loads(path.read_text())


def regression(report, counts):
    # Check how many reference values contributed to each error before putting it in the table.
    if [v['n'] for v in report['by_output']] != counts:
        raise ValueError('Regression output support differs')
    values = [v['mae'] for v in report['by_output']]
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError('Invalid regression summary')
    return values


def classification(report, n, classes):
    if (report['n'] != n or report['reference_valid_n'] != n
            or report['unsupported_reference_n'] != 0
            or len(report['reference_counts']) != classes
            or sum(report['reference_counts']) != n):
        raise ValueError('Classification support differs')
    for key in ('accuracy', 'macro_f1'):
        if not math.isfinite(report[key]) or not 0 <= report[key] <= 1:
            raise ValueError('Invalid classification summary')


def extract(metrics, solvent):
    nvis = VISIBLE[solvent]
    if metrics['classification']['ct_classes'] != CLASSES:
        raise ValueError('CT class order changed')
    if metrics['classification']['end_to_end_fifth_class'] != 'no_qualifying_visible_band':
        raise ValueError('Joint CT definition changed')
    # Keep errors on the logarithmic and original oscillator-strength scales separate. They have different numerical meanings.
    logf = metrics['continuous']['logf']['solvents'][solvent]
    raw = metrics['raw_f']['solvents'][solvent]
    regression(logf, [7424] * 30)
    regression(raw, [7424] * 30)
    nto = regression(metrics['continuous']['nto']['solvents'][solvent], [nvis] * 2)
    c = metrics['classification']['solvents'][solvent]
    if c['excluded_visible_without_ct'] or c['unknown_visible_band_reference']:
        raise ValueError('Incomplete classification reference support')
    classification(c['ct_conditional'], nvis, 4)
    classification(c['ct_model_gated'], 7424, 5)
    for region in ('uv', 'vis', 'nir'):
        classification(c['band'][region], 7424, 2)
    if c['ct_model_gated']['reference_counts'] != c['ct_conditional']['reference_counts'] + [7424 - nvis]:
        raise ValueError('Conditional and joint class counts differ')
    for r in (logf, raw):
        if not math.isclose(r['molecule_weighted_mae'], r['pooled']['mae'], abs_tol=1e-12):
            raise ValueError('Complete-state MAE weighting differs')
    return dict(logf_mae=logf['molecule_weighted_mae'], raw_f_mae=raw['molecule_weighted_mae'],
                nto_occupied_mae=nto[0], nto_virtual_mae=nto[1], classification=c)


def table(caption, label, headers, rows):
    lines = [r'\begin{table}[htbp]', r'\centering\color{red}\small',
             r'\setlength{\tabcolsep}{4pt}',
             r'\caption{\textcolor{red}{' + caption + '}}',
             r'\label{' + label + '}',
             r'\begin{tabular}{ll' + 'r' * (len(headers) - 2) + '}',
             r'\toprule', ' & '.join(headers) + r' \\', r'\midrule']
    lines.extend(' & '.join(row) + r' \\' for row in rows)
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}', r'\FloatBarrier', '']
    return '\n'.join(lines)


def build(root):
    receipt_path = root / 'revision/results/anchor_integration_20261021_0032.json'
    receipt = json.loads(receipt_path.read_text())
    evidence_path = 'revision/tables/audited_anchors_20261021/evidence.json'
    evidence = checked_read(root, evidence_path, receipt['sha256'][evidence_path])
    hashes = {str(receipt_path.relative_to(root)): sha(receipt_path),
              evidence_path: sha(root / evidence_path)}
    rows, baseline = [], {}
    for task, label in LABELS.items():
        path = f'revision/results/generalization_evaluation/task_{task:03d}/metrics.json'
        metrics = checked_read(root, path, evidence['input_sha256'][path])
        hashes[path] = sha(root / path)
        for solvent in SOLVENTS:
            row = extract(metrics, solvent)
            base = metrics['baselines']['classification']['solvents'][solvent]
            classification(base['ct_conditional'], VISIBLE[solvent], 4)
            classification(base['ct_model_gated'], 7424, 5)
            if solvent in baseline and base != baseline[solvent]:
                raise ValueError('Training-majority baseline differs between anchors')
            baseline[solvent] = base
            if base['ct_conditional']['reference_counts'] != row['classification']['ct_conditional']['reference_counts']:
                raise ValueError('Model and baseline reference counts differ')
            rows.append(dict(task_id=task, label=label, solvent=solvent, **row))
    out = root / 'revision/tables/audited_auxiliary_20261021'
    out.mkdir(exist_ok=False)
    data = dict(rows=rows, training_majority_baselines=baseline, input_sha256=hashes,
                cohort_ids_sha256=evidence['cohort_ids_sha256'], new_inference=False,
                new_scoring=False, scope='Same historically examined7424-ID cohort as the audited energy anchors; CT/NTO only concern the qualifying visible transition.')
    with (out / 'evidence.json').open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
    reg, ct, bands = [], [], []
    for r in rows:
        prefix = [r['label'].replace(' (capacity-matched)', ''), 'Gas phase' if r['solvent'] == 'gasphase' else 'Acetone']
        reg.append(prefix + [f'{r[k]:.4f}' for k in ('logf_mae', 'raw_f_mae', 'nto_occupied_mae', 'nto_virtual_mae')])
        c = r['classification']
        ct.append(prefix + [f'{c[gate][metric]:.3f}' for gate in ('ct_conditional', 'ct_model_gated') for metric in ('accuracy', 'macro_f1')])
        bands.append(prefix + [f'{c["band"][region]["positive_f1"]:.3f}' for region in ('uv', 'vis', 'nir')]
                     + [f'{c["band"]["uv"]["specificity"]:.3f}'])
    for solvent in SOLVENTS:
        c = baseline[solvent]
        prefix = ['Training majority', 'Gas phase' if solvent == 'gasphase' else 'Acetone']
        ct.append(prefix + [f'{c[gate][metric]:.3f}' for gate in ('ct_conditional', 'ct_model_gated') for metric in ('accuracy', 'macro_f1')])
        bands.append(prefix + [f'{c["band"][region]["positive_f1"]:.3f}' for region in ('uv', 'vis', 'nir')]
                     + [f'{c["band"]["uv"]["specificity"]:.3f}'])
    texts = {
        'regression_table.tex': table('Oscillator-strength and NTO metal-fraction MAEs for the six ensembles in Table~\\ref{tab:expanded_anchors}. Graph models use the capacity-matched configurations. Oscillator errors average all 30 states for all 7,424 complexes; $\\log(1+f)$ and raw $f$ are dimensionless. Occupied and virtual NTO fractions refer only to the qualifying visible transition, with 3,097 gas-phase and 3,046 acetone labels. Neither NTO column is a 30-state result.', 'tab:expanded_aux_regression', ['Model', 'Environment', '$\\log(1+f)$', 'Raw $f$', 'NTO occ.', 'NTO virt.'], reg),
        'ct_table.tex': table('CT classification for the same ensembles. Conditional accuracy and macro-F1 use four classes on the reference-visible subset (3,097 gas phase; 3,046 acetone). Model-gated accuracy and macro-F1 use all 7,424 complexes and add a fifth class, no qualifying visible band; predicted visible-band probability is thresholded at 0.5 before assigning a CT class. The two macro-F1 columns describe different tasks and must not be interpreted as a directly paired decrease. Baseline labels are fixed from training data.', 'tab:expanded_ct', ['Model', 'Environment', 'Cond. acc.', 'Cond. F1', 'Gated acc.', 'Gated F1'], ct),
        'band_table.tex': table('Positive-class band-presence F1 and UV specificity for the same ensembles, each using 7,424 complexes. Gas-phase positives: UV 7,419, visible 3,097, near-IR 48; acetone positives: UV 7,422, visible 3,046, near-IR 52. Near-perfect UV positive F1 is compatible with zero specificity and does not establish discrimination of the rare negatives. Near-IR estimates are based on few positives. Training-majority predictions are fixed before evaluation.', 'tab:expanded_bands', ['Model', 'Environment', 'UV F1', 'Visible F1', 'Near-IR F1', 'UV spec.'], bands)}
    for name, content in texts.items():
        with (out / name).open('x') as f:
            f.write(content)
    print(json.dumps({'output': str(out), 'model_rows': len(rows), 'tables': len(texts)}))


if __name__ == '__main__':
    build(Path(__file__).resolve().parents[1])
