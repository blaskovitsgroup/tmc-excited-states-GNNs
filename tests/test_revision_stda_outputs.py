from pathlib import Path
import pytest
from revision.stda_outputs import parse_states, check_ground


ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / 'revision/results/stda_build_omp_20261020'


def test_real_upstream_handoff():
    log = (SMOKE / 'upstream_excited_state.log').read_text()
    text = (SMOKE / 'upstream_pNA_smoke/tda.dat').read_text()
    rows = parse_states(text, log)
    assert len(rows) == 78 and rows[0]['energy_eV'] == 3.2899
    assert rows[0]['f_length'] == 0.494870
    check_ground((SMOKE / 'upstream_ground_state.log').read_text(),
                 (SMOKE / 'upstream_pNA_smoke/wfn.xtb').read_bytes(), 16, 0)


@pytest.mark.parametrize('mode', ['completion', 'truncation', 'nonfinite', 'negative', 'gauge'])
def test_reject_corrupted_output(mode):
    log = (SMOKE / 'upstream_excited_state.log').read_text()
    text = (SMOKE / 'upstream_pNA_smoke/tda.dat').read_text()
    if mode == 'completion':
        log = log.replace('sTDA done.', '')
    elif mode == 'truncation':
        text = '\n'.join(text.splitlines()[:-1])
    elif mode == 'nonfinite':
        text = text.replace('3.2899', 'nan', 1)
    elif mode == 'negative':
        text = text.replace('0.494870', '-0.494870', 1)
    else:
        text = text.replace('0.494870', '0.000517', 1)
    with pytest.raises(ValueError):
        parse_states(text, log)
