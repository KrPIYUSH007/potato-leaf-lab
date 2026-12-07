"""Deployment regressions: absent local bundles, verified downloads and retry."""
import hashlib
import io
import json
from pathlib import Path

import pytest

from leaflab import cloud


def fixture_manifest(root):
    content = b'saved model bytes'
    digest = hashlib.sha256(content).hexdigest()
    entry = {'metadata': {'schema_version': 5, 'artifact_sha256': {'classifier.joblib': digest}},
             'artifacts': {'classifier.joblib': {'sha256': digest, 'url': 'https://example.com/model'}}}
    (root / 'cloud-models.json').write_text(json.dumps({'models': {'5': entry}}))
    return content


def test_empty_cloud_downloads_and_reuses_verified_bundle(tmp_path, monkeypatch):
    content = fixture_manifest(tmp_path)
    calls = []

    def download(*args, **kwargs):
        calls.append(True)
        return io.BytesIO(content)

    monkeypatch.setattr(cloud, 'urlopen', download)
    path = cloud.ensure_model(tmp_path, 5)
    assert (path / 'classifier.joblib').read_bytes() == content
    assert json.loads((path / 'metadata.json').read_text())['schema_version'] == 5
    cloud.ensure_model(tmp_path, 5)
    assert len(calls) == 1
    (path / 'classifier.joblib').write_bytes(b'corrupted on disk')
    cloud.ensure_model(tmp_path, 5)
    assert (path / 'classifier.joblib').read_bytes() == content
    assert len(calls) == 2


def test_bad_download_never_installs_metadata_and_can_retry(tmp_path, monkeypatch):
    content = fixture_manifest(tmp_path)
    monkeypatch.setattr(cloud, 'urlopen', lambda *a, **kw: io.BytesIO(b'corrupted'))
    with pytest.raises(ValueError, match='verification failed'):
        cloud.ensure_model(tmp_path, 5)
    assert not (tmp_path / 'runs/baseline-v5/metadata.json').exists()
    assert not list((tmp_path / 'runs/cloud-artifacts').glob('*.part'))
    monkeypatch.setattr(cloud, 'urlopen', lambda *a, **kw: io.BytesIO(content))
    assert (cloud.ensure_model(tmp_path, 5) / 'metadata.json').is_file()


def test_fresh_deployment_lists_published_model_and_downloads_on_predict(tmp_path, monkeypatch):
    from PIL import Image
    from streamlit.testing.v1 import AppTest
    from leaflab import inference

    fixture_manifest(tmp_path)
    image_folder = tmp_path / 'data/raw/healthy'
    image_folder.mkdir(parents=True)
    Image.new('RGB', (32, 32), 'green').save(image_folder / 'leaf.jpg')
    monkeypatch.setattr(inference, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(inference, 'model_catalog', lambda: inference_catalog(tmp_path))
    monkeypatch.setattr(inference, 'validation_samples', lambda: [
        {'path': 'healthy/leaf.jpg', 'label': 'healthy', 'split': 'val'}])
    calls = []
    monkeypatch.setattr(cloud, 'ensure_model', lambda root, version: calls.append(version))

    class Predictor:
        def __init__(self, *args):
            pass

        def predict(self, image):
            return 'healthy'

    monkeypatch.setattr(inference, 'ImagePredictor', Predictor)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=30).run()
    assert not app.exception
    assert app.multiselect(key='selected_models').value == [5]
    assert not calls
    app.button(key='use_sample').click().run()
    app.button(key='analyse').click().run()
    assert not app.exception
    assert calls == [5]
    assert app.session_state['predictions'][0]['category'] == 'healthy'


def inference_catalog(root):
    return [{'version': 5, 'name': 'ConvNeXt-Tiny + SVM', 'path': str(root / 'runs/baseline-v5'),
             'ready': False, 'status': 'Model files needed', 'signature': '', 'metrics': {}}]


def cnn_manifest(root, content=b'cnn weights'):
    digest = hashlib.sha256(content).hexdigest()
    entry = {'metadata': {'model_sha256': digest, 'model': 'custom_cnn_from_scratch'},
             'artifacts': {'model.pt': {'sha256': digest, 'url': 'https://example.com/cnn'}}}
    (root / 'cloud-models.json').write_text(json.dumps({'models': {}, 'cnn_models': {'runs/cnn-a': entry}}))
    return content


def test_cnn_bundle_downloads_verifies_and_reuses(tmp_path, monkeypatch):
    content = cnn_manifest(tmp_path)
    calls = []

    def download(*args, **kwargs):
        calls.append(True)
        return io.BytesIO(content)

    monkeypatch.setattr(cloud, 'urlopen', download)
    path = cloud.ensure_cnn_model(tmp_path, 'runs/cnn-a')
    assert (path / 'model.pt').read_bytes() == content
    assert json.loads((path / 'metadata.json').read_text())['model_sha256'] == hashlib.sha256(content).hexdigest()
    cloud.ensure_cnn_model(tmp_path, 'runs/cnn-a')
    assert len(calls) == 1
    (path / 'model.pt').write_bytes(b'changed')
    cloud.ensure_cnn_model(tmp_path, 'runs/cnn-a')
    assert (path / 'model.pt').read_bytes() == content and len(calls) == 2
    with pytest.raises(ValueError, match='No published CNN bundle'):
        cloud.ensure_cnn_model(tmp_path, 'runs/cnn-missing')


def test_bad_cnn_download_is_not_installed(tmp_path, monkeypatch):
    cnn_manifest(tmp_path)
    monkeypatch.setattr(cloud, 'urlopen', lambda *a, **kw: io.BytesIO(b'corrupted'))
    with pytest.raises(ValueError, match='verification failed'):
        cloud.ensure_cnn_model(tmp_path, 'runs/cnn-a')
    assert not (tmp_path / 'runs/cnn-a/metadata.json').exists()


def test_repository_manifest_pins_matching_cnn_release_files():
    manifest = json.loads((Path(__file__).resolve().parents[1] / 'cloud-models.json').read_text(encoding='utf-8'))
    config = json.loads((Path(__file__).resolve().parents[1] / 'reports/fallback/config.json').read_text())
    assert sorted(manifest['cnn_models']) == sorted(config['cnn_models'])
    for path, entry in manifest['cnn_models'].items():
        digest = entry['artifacts']['model.pt']['sha256']
        assert entry['metadata']['model_sha256'] == digest
        assert entry['artifacts']['model.pt']['url'].endswith(f'/inference-models-v1/{digest}.pt')
    assert [e['metadata']['model_sha256'] for e in manifest['cnn_models'].values()] == config['cnn_model_sha256']


def test_fresh_deployment_offers_smart_check_and_downloads_cnn_on_first_use(tmp_path, monkeypatch):
    from PIL import Image
    from streamlit.testing.v1 import AppTest
    from leaflab import fallback, inference

    cnn_manifest(tmp_path)
    (tmp_path / 'reports/fallback').mkdir(parents=True)
    (tmp_path / 'reports/fallback/config.json').write_text(json.dumps({
        'threshold': 0.5, 'cnn_models': ['runs/cnn-a'],
        'precision': {'cnn': {}, 'v5': {}}}))
    image_folder = tmp_path / 'data/raw/healthy'
    image_folder.mkdir(parents=True)
    Image.new('RGB', (32, 32), 'green').save(image_folder / 'leaf.jpg')
    catalog = inference_catalog(tmp_path)
    catalog[0].update(ready=True, status='Ready to test', signature='v5')
    monkeypatch.setattr(inference, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(inference, 'model_catalog', lambda: catalog)
    monkeypatch.setattr(inference, 'validation_samples', lambda: [
        {'path': 'healthy/leaf.jpg', 'label': 'healthy', 'split': 'val'}])
    downloads = []
    monkeypatch.setattr(cloud, 'ensure_cnn_model', lambda root, path: downloads.append(path))

    class Ensemble:
        def __init__(self, paths, device):
            assert paths == [str(tmp_path / 'runs/cnn-a')]

        def probabilities(self, image):
            return {'healthy': 0.9, **{c: 0.1 / 6 for c in
                                       ('bacteria', 'fungi', 'nematode', 'pest', 'phytophthora', 'virus')}}

    monkeypatch.setattr(fallback, 'CNNEnsemble', Ensemble)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py'), default_timeout=30).run()
    assert not app.exception and app.radio(key='mode').value == 'Smart check'
    assert not downloads
    app.button(key='use_sample').click().run()
    app.button(key='analyse_smart').click().run()
    assert not app.exception and downloads == ['runs/cnn-a']
    assert app.session_state['smart_result']['status'] == 'confident'
