"""Checks for the CNN -> V5 confidence-based fallback and its Smart check interface."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from leaflab import fallback
from leaflab.download import CLASSES

PRECISION = {'cnn': {c: 0.9 for c in CLASSES}, 'v5': {**{c: 0.8 for c in CLASSES}, 'virus': 0.95}}
CONFIG = {'threshold': 0.6, 'precision': PRECISION}


def probabilities(top, confidence):
    rest = (1 - confidence) / (len(CLASSES) - 1)
    return {c: confidence if c == top else rest for c in CLASSES}


def never_called():
    raise AssertionError('V5 must not run when the CNN is confident')


def test_confident_cnn_answers_without_second_opinion():
    result = fallback.decide(probabilities('fungi', 0.6), never_called, CONFIG)
    assert (result['category'], result['status'], result['decided_by']) == ('fungi', 'confident', 'CNN')
    assert result['v5_category'] is None


def test_deployed_threshold_seventy_percent_boundary():
    config = fallback.load_config(Path(__file__).resolve().parents[1])
    assert config['threshold'] == 0.7
    result = fallback.decide(probabilities('fungi', .7), never_called, config)
    assert result['status'] == 'confident'
    result = fallback.decide(probabilities('fungi', .6999), lambda: 'fungi', config)
    assert result['status'] == 'agreed' and result['v5_category'] == 'fungi'


def test_unsure_cnn_asks_v5_and_agreement_is_still_flagged():
    result = fallback.decide(probabilities('pest', 0.59), lambda: 'pest', CONFIG)
    assert (result['category'], result['status'], result['v5_category']) == ('pest', 'agreed', 'pest')


def test_disagreement_uses_the_more_reliable_model_for_its_category():
    to_v5 = fallback.decide(probabilities('healthy', 0.4), lambda: 'virus', CONFIG)
    assert (to_v5['category'], to_v5['status'], to_v5['decided_by']) == ('virus', 'uncertain', 'V5')
    to_cnn = fallback.decide(probabilities('healthy', 0.4), lambda: 'pest', CONFIG)
    assert (to_cnn['category'], to_cnn['decided_by']) == ('healthy', 'CNN')
    with pytest.raises(ValueError):
        fallback.decide(probabilities('healthy', 0.4), lambda: 'weeds', CONFIG)


def test_precision_by_category_handles_unpredicted_categories():
    precision = fallback.precision_by_category(['pest', 'pest', 'fungi'], ['pest', 'fungi', 'fungi'])
    assert precision['pest'] == 1.0 and precision['fungi'] == 0.5 and precision['virus'] == 0.0


def test_threshold_selection_prefers_higher_threshold_on_ties():
    labels = ['fungi', 'pest']
    rows = np.array([[probabilities('fungi', 0.9)[c] for c in CLASSES],
                     [probabilities('pest', 0.9)[c] for c in CLASSES]])
    best, scores = fallback.select_threshold(labels, rows, ['pest', 'fungi'], PRECISION, [0.5, 0.7])
    assert best['threshold'] == 0.7 and best['accuracy'] == 1.0 and len(scores) == 2
    assert all(s['v5_consulted'] == 0 for s in scores)


def test_cnn_ensemble_probabilities_sum_to_one(tmp_path):
    torch = pytest.importorskip('torch')
    from leaflab import cnn
    bundle = tmp_path / 'cnn'
    bundle.mkdir()
    torch.save(cnn.LeafCNN().state_dict(), bundle / 'model.pt')
    (bundle / 'metadata.json').write_text(json.dumps({
        'schema_version': 1, 'model': 'custom_cnn_from_scratch', 'model_sha256': cnn.sha256(bundle / 'model.pt'),
        'architecture': {'filters': [32, 64, 128, 256], 'dropout': 0.35}, 'class_order': list(CLASSES),
        'preprocessing': {'mean': [0.5] * 3, 'std': [0.25] * 3}, 'evaluation': {'tta': True}}))
    result = fallback.CNNEnsemble([bundle, bundle], 'cpu').probabilities(Image.new('RGB', (300, 200), 'green'))
    assert list(result) == list(CLASSES) and sum(result.values()) == pytest.approx(1.0, abs=1e-5)


def test_smart_check_mode_in_app(monkeypatch, tmp_path):
    pytest.importorskip('torch')
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    from leaflab import inference

    (tmp_path / 'data/raw/healthy').mkdir(parents=True)
    Image.new('RGB', (32, 32), (70, 120, 50)).save(tmp_path / 'data/raw/healthy/sample.jpg')
    for name in ('cnn-a', 'cnn-b'):
        (tmp_path / 'runs' / name).mkdir(parents=True)
        (tmp_path / 'runs' / name / 'model.pt').write_bytes(b'weights')
        (tmp_path / 'runs' / name / 'metadata.json').write_text(json.dumps(
            {'name': name, 'model_sha256': hashlib.sha256(b'weights').hexdigest()}))
    (tmp_path / 'reports/fallback').mkdir(parents=True)
    (tmp_path / 'reports/fallback/config.json').write_text(json.dumps(
        {**CONFIG, 'cnn_models': ['runs/cnn-a', 'runs/cnn-b']}))
    catalog = [{'version': n, 'name': f'Model {n}', 'path': str(tmp_path / f'v{n}'), 'ready': n == 5,
                'status': 'Ready', 'signature': str(n), 'metrics': {}} for n in range(1, 6)]
    monkeypatch.setattr(inference, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(inference, 'model_catalog', lambda: catalog)
    monkeypatch.setattr(inference, 'validation_samples', lambda: [
        {'path': 'healthy/sample.jpg', 'label': 'healthy', 'split': 'val'}])
    state = {'cnn': probabilities('healthy', 0.9), 'v5_calls': 0}

    class FakeEnsemble:
        def __init__(self, paths, device):
            assert len(paths) == 2 and all((Path(p)/'metadata.json').is_file() for p in paths)

        def probabilities(self, image):
            assert image.mode == 'RGB'
            return state['cnn']

    class FakePredictor:
        def __init__(self, path, device):
            pass

        def predict(self, image):
            state['v5_calls'] += 1
            return 'virus'

    monkeypatch.setattr(fallback, 'CNNEnsemble', FakeEnsemble)
    monkeypatch.setattr(inference, 'ImagePredictor', FakePredictor)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=30).run()
    assert not app.exception
    assert app.radio(key='mode').value == 'Smart check'
    assert app.button(key='analyse_smart').disabled
    app.button(key='use_sample').click().run()
    app.button(key='analyse_smart').click().run()
    result = app.session_state['smart_result']
    assert (result['category'], result['status'], state['v5_calls']) == ('healthy', 'confident', 0)
    assert app.success and not app.exception
    state['cnn'] = probabilities('healthy', 0.3)
    app.button(key='analyse_smart').click().run()
    result = app.session_state['smart_result']
    assert (result['category'], result['status'], result['decided_by']) == ('virus', 'uncertain', 'V5')
    assert state['v5_calls'] == 1 and app.error and not app.exception
    app.radio(key='mode').set_value('Compare models').run()
    assert app.multiselect(key='selected_models').options == [
        'V5 · Model 5', 'Custom CNN · Three-model CNN ensemble'] and not app.exception


def test_nematode_alert_rules():
    confident = fallback.decide(probabilities('nematode', 0.8), never_called, CONFIG)
    assert fallback.nematode_alert({**confident, 'probabilities': probabilities('nematode', 0.8)}).startswith(
        'Nematode result')
    possible = {'category': 'bacteria', 'v5_category': None,
                'probabilities': {**probabilities('bacteria', 0.7), 'nematode': 0.12}}
    assert 'also possible (CNN 12%)' in fallback.nematode_alert(possible)
    assert 'V5 says nematode' in fallback.nematode_alert({**possible, 'v5_category': 'nematode',
                                                          'probabilities': probabilities('bacteria', 0.4)})
    assert fallback.nematode_alert({'category': 'bacteria', 'v5_category': None,
                                    'probabilities': {**probabilities('bacteria', 0.9), 'nematode': 0.09}}) is None
    assert 'roots' in fallback.NEMATODE_ADVICE


def test_nematode_alert_is_shown_in_both_app_modes(monkeypatch, tmp_path):
    pytest.importorskip('torch')
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    from leaflab import inference

    (tmp_path / 'data/raw/nematode').mkdir(parents=True)
    Image.new('RGB', (32, 32), (180, 170, 60)).save(tmp_path / 'data/raw/nematode/leaf.jpg')
    (tmp_path / 'runs/cnn-a').mkdir(parents=True)
    (tmp_path / 'runs/cnn-a/model.pt').write_bytes(b'weights')
    (tmp_path / 'runs/cnn-a/metadata.json').write_text(json.dumps(
        {'model_sha256': hashlib.sha256(b'weights').hexdigest()}))
    (tmp_path / 'reports/fallback').mkdir(parents=True)
    (tmp_path / 'reports/fallback/config.json').write_text(json.dumps({**CONFIG, 'cnn_models': ['runs/cnn-a']}))
    catalog = [{'version': n, 'name': f'Model {n}', 'path': str(tmp_path / f'v{n}'), 'ready': n == 5,
                'status': 'Ready', 'signature': str(n), 'metrics': {}} for n in range(1, 6)]
    monkeypatch.setattr(inference, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(inference, 'model_catalog', lambda: catalog)
    monkeypatch.setattr(inference, 'validation_samples', lambda: [
        {'path': 'nematode/leaf.jpg', 'label': 'nematode', 'split': 'val'}])

    class FakeEnsemble:
        def __init__(self, paths, device):
            pass

        def probabilities(self, image):
            return {**probabilities('bacteria', 0.75), 'nematode': 0.2}

    class FakePredictor:
        def __init__(self, path, device):
            pass

        def predict(self, image):
            return 'nematode'

    monkeypatch.setattr(fallback, 'CNNEnsemble', FakeEnsemble)
    monkeypatch.setattr(inference, 'ImagePredictor', FakePredictor)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=30).run()
    app.button(key='use_sample').click().run()
    app.button(key='analyse_smart').click().run()
    assert not app.exception and app.session_state['smart_result']['category'] == 'bacteria'
    assert any('Nematode damage is also possible (CNN 20%)' in item.value for item in app.info)
    app.radio(key='mode').set_value('Compare models').run()
    app.button(key='analyse').click().run()
    assert not app.exception
    assert any(item.value.startswith('V5 predicted nematode.') for item in app.info)
