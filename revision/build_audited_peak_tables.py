"""Export audited regional summaries without inference or rescoring."""
import json
import math
from pathlib import Path

from build_audited_anchor_tables import LABELS, SOLVENTS, sha
from build_audited_auxiliary_tables import checked_read, table


COUNTS = [[7419, 3097, 48], [7422, 3046, 52]]
REGIONS = ['UV', 'Visible', 'Near-IR']
FAMILIES = ['peak_energy', 'peak_logf', 'peak_logwidth']


def extract(metrics, solvent):
    index = SOLVENTS.index(solvent)
    reports = {}
    # Collect peak metrics for one solvent at a time so each region uses the reference count for that solvent.
    for family in FAMILIES:
        report = metrics['continuous'][family]
        if (report['reference_counts'] != COUNTS or report['scored_counts'] != COUNTS
                or report['training_support'] != [[True] * 3] * 2
                or report['unsupported_reference_counts'] != [[0] * 3] * 2):
            raise ValueError('Regional support differs from frozen anchor cohort')
        outputs = report['solvents'][solvent]['by_output']
        if [r['n'] for r in outputs] != COUNTS[index]:
            raise ValueError('Regional output order or counts changed')
        for r in outputs:
            if any(not math.isfinite(r[k]) for k in ('mae', 'rmse', 'signed_error', 'r2')):
                raise ValueError('Nonfinite regional metric')
            if r['mae'] < 0 or r['rmse'] < r['mae'] - 1e-12 or r['r2'] > 1:
                raise ValueError('Invalid regional metric')
        reports[family] = outputs
    return [dict(region=region, n=COUNTS[index][j],
                 **{family: reports[family][j] for family in FAMILIES})
            for j, region in enumerate(REGIONS)]


def build(root):
    receipt_path = 'revision/results/anchor_integration_20261021_0032.json'
    receipt = json.loads((root / receipt_path).read_text())
    evidence_path = 'revision/tables/audited_anchors_20261021/evidence.json'
    source = checked_read(root, evidence_path, receipt['sha256'][evidence_path])
    hashes = {p: sha(root / p) for p in (receipt_path, evidence_path)}
    rows = []
    # Use the same extraction for every model shown in the paper table.
    for task, label in LABELS.items():
        path = f'revision/results/generalization_evaluation/task_{task:03d}/metrics.json'
        metrics = checked_read(root, path, source['input_sha256'][path])
        hashes[path] = sha(root / path)
        for solvent in SOLVENTS:
            for row in extract(metrics, solvent):
                rows.append(dict(task_id=task, label=label, solvent=solvent, **row))
    out = root / 'revision/tables/audited_peaks_20261021'
    out.mkdir(exist_ok=False)
    data = dict(rows=rows, input_sha256=hashes,
                cohort_ids_sha256=source['cohort_ids_sha256'],
                new_inference=False, new_scoring=False,
                scope='Reference-defined regional maxima, independent of predicted band presence; historical original-test cohort, not fresh holdout.')
    with (out / 'evidence.json').open('x') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
    for solvent in SOLVENTS:
        display = []
        for r in rows:
            if r['solvent'] != solvent:
                continue
            display.append([r['label'].replace(' (capacity-matched)', ''), r['region'],
                            str(r['n']), f"{r['peak_energy']['mae']:.4f}",
                            f"{r['peak_energy']['r2']:.3f}",
                            f"{r['peak_logf']['mae']:.4f}",
                            f"{r['peak_logwidth']['mae']:.4f}"])
        environment = 'gas phase' if solvent == 'gasphase' else 'acetone'
        caption = ('Regional-maximum regression for the six expanded ensembles in ' + environment
                   + '. Graph configurations are capacity-matched. Each row uses all reference-defined maxima in that region, irrespective of predicted band presence; $n$ is the number of complexes. Energy MAE is in eV. The other MAEs use $\\log(1+f_{\\max})$ and $\\log(1+w)$, where $w$ is the data-set broadness descriptor, not an experimental linewidth. Negative energy $R^2$ values are retained. Near-IR results have limited support.')
        text = table(caption, 'tab:expanded_peaks_' + solvent,
                     ['Model', 'Region', '$n$', '$E$ MAE', '$E$ $R^2$', '$\\log(1+f)$', '$\\log(1+w)$'], display)
        with (out / (solvent + '.tex')).open('x') as f:
            f.write(text)
    print(json.dumps({'output': str(out), 'rows': len(rows)}))


if __name__ == '__main__':
    build(Path(__file__).resolve().parents[1])
