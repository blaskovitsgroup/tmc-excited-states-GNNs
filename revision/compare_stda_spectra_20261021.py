"""First-thirty-state spectral comparison; no inference or fitted parameters."""
import json
import math
from pathlib import Path

import numpy as np

from revision.audit_stda_case import digest
from revision.trivial_baselines import GRID, SIGMA, spectrum, spectrum_scores


# Check the dimensions and energy values, then broaden the discrete transitions onto the shared
# spectral grid.
def checked_curve(energy, strength):
    energy, strength = np.asarray(energy, float), np.asarray(strength, float)
    if energy.shape != (60, 30) or strength.shape != energy.shape:
        raise ValueError('Fixed sixty by thirty arrays required')
    if not np.isfinite(energy).all() or np.any(energy <= 0):
        raise ValueError('Invalid energies')
    # Combine individual transitions into one curve.
    return spectrum(energy, strength)


# Rebuild the curves a second way by explicitly summing each transition's broadened contribution at
# each grid point.
def scalar_curve(energy, strength):
    return np.array([[math.fsum(float(f) * math.exp(-((float(x)-float(e))**2)/(2*.2**2))
                               for e, f in zip(es, fs))
                      for x in np.linspace(.5, 8., 256)] for es, fs in zip(energy, strength)])


# Verify the saved state comparison. Convert reference strengths from their log representation before
# constructing predicted and reference curves.
def main():
    root = Path(__file__).resolve().parents[1]
    source = root/'revision/results/stda_state_comparison_20261021.json'
    audit = root/'revision/results/stda_state_comparison_independent_audit_20261021.json'
    data, proof = json.loads(source.read_text()), json.loads(audit.read_text())
    assert proof['status'] == 'passed_independent_state_comparison_audit'
    assert digest(source) == proof['result_sha256']
    assert len(set(data['ids'])) == data['fixed_denominator'] == 60
    for name, expected in data['input_sha256'].items():
        assert digest(root/name) == expected, name
    e, f = np.array(data['stda_energy_eV']), np.array(data['stda_f_length'])
    te, tf = np.array(data['reference_energy_eV']), np.expm1(data['reference_log1pf'])
    pred, true = checked_curve(e, f), checked_curve(te, tf)
    # Compare the curves by cosine similarity and integrated error, then repeat the calculations
    # independently to check the numbers.
    cosine, iae = spectrum_scores(pred, true)
    # Independently reconstruct each grid point and each molecule's scores.
    other_pred, other_true = scalar_curve(e, f), scalar_curve(te, tf)
    # Compare the recomputed numbers with their reference values, allowing the stated numerical
    # tolerance.
    np.testing.assert_allclose(pred, other_pred, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(true, other_true, rtol=1e-12, atol=1e-14)
    independent = []
    for p, t in zip(other_pred, other_true):
        c = math.fsum(p*t)/(math.sqrt(math.fsum(p*p))*math.sqrt(math.fsum(t*t))+1e-12)
        a = math.fsum(abs(p-t))/(math.fsum(t)+1e-12)
        independent.append((c, a))
    np.testing.assert_allclose(np.column_stack([cosine, iae]), independent, rtol=1e-12, atol=1e-14)
    # Store the spectral results and their scope, including the restriction to the fixed validation
    # subset and the first 30 states.
    result = dict(status='passed_vectorized_and_independent_scalar_spectral_checks',
        ids=data['ids'], fixed_denominator=60, states_per_molecule=30,
        grid_eV=GRID.tolist(), sigma_eV=SIGMA,
        cosine=float(cosine.mean()), iae=float(iae.mean()),
        per_molecule_cosine=cosine.tolist(), per_molecule_iae=iae.tolist(),
        reference_norm_le_1e_minus12=int((np.linalg.norm(true, axis=1)<=1e-12).sum()),
        reference_area_sum_le_1e_minus12=int((true.sum(1)<=1e-12).sum()),
        source_sha256={str(p.relative_to(root)):digest(p) for p in
                       [source, audit, Path(__file__), root/'revision/trivial_baselines.py', root/'tmqmg_es/train/metrics.py']},
        new_inference=False, new_selection=False,
        limits='Fixed validation-only, two-per-metal, gas-phase same-DFT-geometry subset. Both spectra use only the first30 states, not all81855 sTDA states. No electronic-character matching is assumed. SALTMO0.0017eV state retained in broadening, with its original parser failure and alpha print-overflow caveat preserved. TD-DFT disagreement is not experimental error. No acetone/CT/NTO equivalence. No PaiNN spectral comparison: saved energy-only members lack oscillator strengths. No amplitude normalization or tuning; IAE is the benchmark sum(abs(pred-ref))/(sum(ref)+1e-12).')
    out = root/'revision/results/stda_spectral_comparison_20261021.json'
    with out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({k:result[k] for k in ('status','cosine','iae','fixed_denominator','reference_norm_le_1e_minus12')}))


if __name__ == '__main__':
    main()
