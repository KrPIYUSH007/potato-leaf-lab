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
