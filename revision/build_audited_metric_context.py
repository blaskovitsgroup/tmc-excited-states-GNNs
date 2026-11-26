"""Present audited state scores and spectral controls without rescoring."""
import json
import math
from pathlib import Path

from build_audited_anchor_tables import LABELS, SOLVENTS, sha
from build_audited_auxiliary_tables import checked_read


CURVES = ('model_energies_learned_f', 'model_energies_uniform_training_f',
          'exact_TDDFT_energies_uniform_training_f_oracle', 'single_training_average_spectrum')
SHORT = {65: 'PaiNN', 66: 'Conn.', 67: 'u-NatQ', 68: 'd-NatQ',
         69: 'XGB geom.', 70: 'XGB rich'}


def validate_energy(report):
    # Each of the 7,424 complexes contributes 30 state energies to the pooled score.
    if len(report['by_output']) != 30 or report['pooled']['n'] != 7424 * 30:
        raise ValueError('Incomplete energy state inventory')
    for state in report['by_output']:
        if state['n'] != 7424 or not math.isfinite(state['r2']) or state['r2'] > 1:
            raise ValueError('Invalid per-state energy score')
    if not math.isfinite(report['pooled']['r2']) or report['pooled']['r2'] > 1:
        raise ValueError('Invalid pooled energy score')


def validate_spectra(report):
    # Spectrum scores depend on the energy grid and peak broadening. Verify those settings before comparing the reported values.
    if report['grid_eV'] != [0.5, 8.0] or report['grid_points'] != 256 or report['sigma_eV'] != 0.2:
        raise ValueError('Spectral convention changed')
    for solvent in SOLVENTS:
        block = report['solvents'][solvent]
        if (block['reference_complete_n'] != 7424 or block['scored_n'] != 7424
                or block['unsupported_complete_n'] or block['reference_norm_le_1e_minus12']
                or block['reference_area_sum_le_1e_minus12']):
            raise ValueError('Spectrum support or zero-reference convention differs')
        if set(block['curves']) != set(CURVES):
            raise ValueError('Missing or unexpected spectrum control')
        for curve in block['curves'].values():
            if (not math.isfinite(curve['cosine']) or not 0 <= curve['cosine'] <= 1
                    or not math.isfinite(curve['iae']) or curve['iae'] < 0):
                raise ValueError('Invalid spectrum score')


def build(root):
    path = 'revision/results/anchor_integration_20261021_0032.json'
    receipt = json.loads((root / path).read_text())
    hashes = {path: sha(root / path)}
    path = 'revision/tables/audited_anchors_20261021/evidence.json'
    anchor = checked_read(root, path, receipt['sha256'][path])
    hashes[path] = sha(root / path)
    reports, controls = {}, {}
    for task in LABELS:
        path = f'revision/results/generalization_evaluation/task_{task:03d}/metrics.json'
        m = checked_read(root, path, anchor['input_sha256'][path])
        hashes[path] = sha(root / path)
        validate_spectra(m['baselines']['spectra'])
        reports[str(task)] = dict(energy=m['continuous']['energy'],
            logf=m['continuous']['logf'], raw_f=m['raw_f'],
            energy_training_mean=m['baselines']['continuous']['energy']['training_mean'],
            spectra=m['baselines']['spectra'])
        for solvent in SOLVENTS:
            energy = m['continuous']['energy']['solvents'][solvent]
            mean = m['baselines']['continuous']['energy']['training_mean']['solvents'][solvent]
            validate_energy(energy)
            validate_energy(mean)
            curves = m['baselines']['spectra']['solvents'][solvent]['curves']
            common = dict(training_mean=mean, spectra={name: curves[name] for name in CURVES[2:]})
            if solvent in controls and common != controls[solvent]:
                raise ValueError('Common training/reference controls differ between anchors')
            controls[solvent] = common
    out = root / 'revision/tables/audited_metric_context_20261021'
    out.mkdir(exist_ok=False)
    with (out / 'evidence.json').open('x') as stream:
        json.dump(dict(reports=reports, common_controls=controls, input_sha256=hashes,
            cohort_ids_sha256=anchor['cohort_ids_sha256'], new_inference=False, new_scoring=False),
            stream, indent=2, allow_nan=False)
        stream.write('\n')
    for solvent in SOLVENTS:
        env = 'Gas-phase' if solvent == 'gasphase' else 'Acetone'
        lines = [r'\begin{table}[!htbp]', r'\centering\color{red}\footnotesize', r'\renewcommand{\arraystretch}{0.9}',
            r'\setlength{\tabcolsep}{4pt}',
            r'\caption{\textcolor{red}{' + env + r' excitation-energy $R^2$ on the same 7,424 eligible original-test complexes. Each state is scored separately; the final row pools all 30 states and is not the average of the preceding rows. The mean baseline predicts the corresponding state and environment mean from training data. Conn., u-NatQ and d-NatQ denote the capacity-matched graph models. XGB geom. and XGB rich denote the geometry and structure + NBO + GS descriptor tiers. Values close to zero are rounded, not set to zero.}}',
            r'\label{tab:state_r2_' + solvent + '}', r'\begin{tabular}{lrrrrrrr}',
            r'\toprule', 'State & Train mean & ' + ' & '.join(SHORT.values()) + r' \\', r'\midrule']
        for j in range(30):
            baseline = controls[solvent]['training_mean']['by_output'][j]['r2']
            vals = [reports[str(t)]['energy']['solvents'][solvent]['by_output'][j]['r2'] for t in LABELS]
            lines.append(f'S$_{{{j+1}}}$ & {baseline:.5f} & ' + ' & '.join(f'{v:.3f}' for v in vals) + r' \\')
        vals = [reports[str(t)]['energy']['solvents'][solvent]['pooled']['r2'] for t in LABELS]
        baseline = controls[solvent]['training_mean']['pooled']['r2']
        lines += [r'\midrule', f'Pooled & {baseline:.5f} & ' + ' & '.join(f'{v:.3f}' for v in vals) + r' \\',
                  r'\bottomrule', r'\end{tabular}', r'\end{table}', r'\FloatBarrier', '']
        with (out / f'state_r2_{solvent}.tex').open('x') as stream:
            stream.write('\n'.join(lines))
    lines = [r'\begin{table}[htbp]', r'\centering\color{red}\small', r'\setlength{\tabcolsep}{4pt}',
        r'\caption{\textcolor{red}{Spectrum controls on 7,424 complexes per environment using all 30 states, 256 equally spaced energy-grid points from 0.5 to 8.0 eV, and Gaussian $\sigma=0.20$ eV (HWHM approximately 0.2355 eV). Scores are molecule-averaged cosine similarity and normalized integrated absolute error (IAE). Learned $f$ uses each ensemble\textquotesingle s predicted strengths; uniform $f$ assigns the same training-set mean raw strength to every state. The exact-energy control uses reference TD-DFT energies and uniform $f$, so it is an oracle diagnostic, not a deployable baseline. The training-average spectrum is one fixed curve per environment. Dashes indicate that no learned-strength variant applies to the control. The graph rows are capacity-matched.}}',
        r'\label{tab:spectrum_controls}', r'\begin{tabular}{llrrrr}', r'\toprule',
        r'& & \multicolumn{2}{c}{Learned $f$} & \multicolumn{2}{c}{Uniform $f$ / control} \\',
        r'Model/control & Environment & Cosine & IAE & Cosine & IAE \\', r'\midrule']
    for solvent in SOLVENTS:
        env = 'Gas phase' if solvent == 'gasphase' else 'Acetone'
        for task in LABELS:
            curves = reports[str(task)]['spectra']['solvents'][solvent]['curves']
            vals = [curves[name][key] for name in CURVES[:2] for key in ('cosine', 'iae')]
            lines.append(SHORT[task] + ' & ' + env + ' & ' + ' & '.join(f'{v:.3f}' for v in vals) + r' \\')
        for label, key in [('Exact energies, uniform $f$', CURVES[2]), ('Training-average spectrum', CURVES[3])]:
            values = controls[solvent]['spectra'][key]
            lines.append(f"{label} & {env} & --- & --- & {values['cosine']:.3f} & {values['iae']:.3f} " + r'\\')
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines += [r'\end{tabular}', r'\end{table}', r'\FloatBarrier', '']
    with (out / 'spectrum_table.tex').open('x') as stream:
        stream.write('\n'.join(lines))
    print(json.dumps({'output': str(out), 'state_rows': 62, 'spectrum_rows': 16}))


if __name__ == '__main__':
    build(Path(__file__).resolve().parents[1])
