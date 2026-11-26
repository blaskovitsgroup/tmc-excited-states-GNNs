import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('web_predictor', ROOT / 'predictor_webapp/app.py')
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


@pytest.fixture(scope='module')
def ensembles():
    torch.set_num_threads(1)
    for key in ('dft', 'xtb'):
        app.PREDICTORS[key] = app.Predictor('cpu', key)
    return app.PREDICTORS


@pytest.mark.parametrize('key', ['dft', 'xtb'])
def test_model_selection_and_all_head_aggregation(ensembles, key):
    predictor = ensembles[key]
    xyz = (ROOT / 'predictor_webapp/example.xyz').read_text()
    _, z, positions, _ = app.parse_xyz_text(xyz)
    data, _ = predictor.build_data(z, positions, 0)
    batch = app.Batch.from_data_list([data])
    with torch.inference_mode():
        raw = [model(batch) for model in predictor.models]
    result = app.run_prediction({'xyz': xyz, 'charge': 0, 'model': key})
    assert result['model']['key'] == key
    assert len(predictor.models) == len(set(predictor.member_seeds)) == 5
    for solvent in app.C.SOLVENTS:
        heads = raw[0][solvent]
        assert all(torch.isfinite(out[solvent][name]).all() for out in raw for name in heads)
        energy = np.stack([out[solvent]['E'][0].numpy() for out in raw]).astype(float)
        logf = np.stack([out[solvent]['logf'][0].numpy() for out in raw]).astype(float)
        np.testing.assert_allclose(result[solvent]['E_eV'], energy.mean(0), atol=1e-12)
        np.testing.assert_allclose(result[solvent]['E_std_eV'], energy.std(0) * np.sqrt(predictor.var_scale), atol=1e-12)
        np.testing.assert_allclose(result[solvent]['f'], np.expm1(logf.mean(0)), atol=1e-12)
        band = np.stack([torch.sigmoid(out[solvent]['band_logits'][0]).numpy() for out in raw]).astype(float).mean(0)
        for index, region in enumerate(app.C.REGIONS):
            assert result[solvent]['peaks'][region]['presence_probability'] == float(band[index])
            expected = {name: np.stack([out[solvent][name][0].numpy() for out in raw]).astype(float).mean(0)[index]
                        for name in ('peak_E', 'peak_f', 'sigma')}
            assert result[solvent]['peaks'][region]['E_max_eV'] == expected['peak_E']
            np.testing.assert_allclose(result[solvent]['peaks'][region]['f_max'], np.expm1(expected['peak_f']))
            np.testing.assert_allclose(result[solvent]['peaks'][region]['broadness_sigma'], np.expm1(expected['sigma']))
        ct = np.stack([torch.softmax(out[solvent]['ct_logits'][0], -1).numpy() for out in raw]).astype(float).mean(0)
        np.testing.assert_allclose(list(result[solvent]['ct']['probs'].values()), ct)
        nto = np.stack([out[solvent]['mfrac'][0].numpy() for out in raw]).astype(float).mean(0)
        np.testing.assert_allclose([result[solvent]['nto']['M_frac_occ'], result[solvent]['nto']['M_frac_virt']], nto)
        grid = np.array(result[solvent]['spectrum']['E_grid_eV'])
        expected_spectrum = (np.expm1(logf.mean(0))[None, :] * np.exp(
            -(grid[:, None] - energy.mean(0)[None, :])**2 / (2 * .2**2))).sum(1)
        np.testing.assert_allclose(result[solvent]['spectrum']['intensity'], expected_spectrum)
    assert (result['ood']['percentile_vs_test'] is None) == (key == 'xtb')
    assert 'test_mae' not in json.dumps(result['model'])
    json.dumps(result, allow_nan=False)


def test_checkpoints_differ_between_geometry_models(ensembles):
    assert app.WEB_MODELS['dft']['members'][0]['sha256'] != app.WEB_MODELS['xtb']['members'][0]['sha256']
    assert ensembles['dft'].member_seeds == ensembles['xtb'].member_seeds


def test_bad_checkpoint_rejected(monkeypatch):
    monkeypatch.setattr(app, 'sha256_file', lambda path: 'incorrect')
    with pytest.raises(RuntimeError, match='hash mismatch'):
        app.Predictor('cpu', 'xtb')


@pytest.mark.parametrize('payload', [[], {'model': 'other'}, {'model': []}, {'model': 'xtb', 'xyz': 12}])
def test_invalid_request(ensembles, payload):
    with pytest.raises(ValueError):
        app.run_prediction(payload)


@pytest.mark.parametrize('charge', ['1.5', 'nan', 'inf', {}])
def test_invalid_charge(ensembles, charge):
    with pytest.raises(ValueError, match='integer'):
        app.run_prediction({'xyz': (ROOT / 'predictor_webapp/example.xyz').read_text(), 'charge': charge})


@pytest.mark.parametrize('xyz', ['-2\n\n', '100000\n\n', '2\n\nNi 0 0 0\nC nan 0 0',
                                  '2\n\nNi 0 0 0\nC 1 0 0\nO 2 0 0'])
def test_invalid_xyz(xyz):
    with pytest.raises(ValueError):
        app.parse_xyz_text(xyz)


def test_selector_sent_and_recorded():
    html = (ROOT / 'predictor_webapp/index.html').read_text()
    assert '<option value="xtb">GFN2-xTB-trained</option>' in html
    assert "model: $('#model').value" in html
    assert "$('#model').addEventListener('change', predict)" in html

