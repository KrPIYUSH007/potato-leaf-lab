"""Interface regressions for input changes, unavailable models and held-out samples."""
import csv
import io
import json
import hashlib
from pathlib import Path

import pytest
from PIL import Image, UnidentifiedImageError

pytest.importorskip('torch')
pytest.importorskip('streamlit')
from streamlit.testing.v1 import AppTest

from leaflab import inference
from leaflab.baseline import PREPROCESSING
from leaflab.download import CLASSES


def test_invalid_upload_is_rejected():
    with pytest.raises(UnidentifiedImageError):
        inference.decode_image(b'This is not a photo')
    image = Image.new('RGBA', (24, 24), (0, 128, 0, 255))
    data = io.BytesIO()
    image.save(data, format='PNG')
    assert inference.decode_image(data.getvalue()).mode == 'RGB'


def test_validation_reference_requires_exact_bytes_and_excludes_test_images(tmp_path):
    (tmp_path/'reports/data-v1').mkdir(parents=True)
    with (tmp_path/'reports/data-v1/manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['path', 'label', 'split', 'file_sha256'])
        writer.writeheader()
        writer.writerows([
            {'path': 'fungi/leaf.jpg', 'label': 'fungi', 'split': 'val',
             'file_sha256': hashlib.sha256(b'validation-image').hexdigest()},
            {'path': 'pest/leaf.jpg', 'label': 'pest', 'split': 'test',
             'file_sha256': hashlib.sha256(b'test-image').hexdigest()}])
    assert inference.validation_reference(b'validation-image', tmp_path)['label'] == 'fungi'
    assert inference.validation_reference(b'changed-image', tmp_path) is None
    assert inference.validation_reference(b'test-image', tmp_path) is None


def test_validation_sample_picker_excludes_test_images(tmp_path):
    (tmp_path/'reports/data-v1').mkdir(parents=True)
    (tmp_path/'data/raw').mkdir(parents=True)
    for name in ['validation.jpg', 'test.jpg']:
        Image.new('RGB', (24, 24)).save(tmp_path/'data/raw'/name)
    with (tmp_path/'reports/data-v1/manifest.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['path', 'label', 'split'])
        writer.writeheader()
        writer.writerows([{'path': 'validation.jpg', 'label': 'healthy', 'split': 'val'},
                          {'path': 'test.jpg', 'label': 'healthy', 'split': 'test'}])
    assert [row['path'] for row in inference.validation_samples(tmp_path)] == ['validation.jpg']


def test_changed_bundle_is_rejected_before_loading(tmp_path):
    metadata = {'schema_version': 1, 'class_order': list(CLASSES),
                'preprocessing': PREPROCESSING,
                'feature_extractor_sha256': '0'*64, 'svm_sha256': '0'*64}
    (tmp_path/'metadata.json').write_text(json.dumps(metadata))
    (tmp_path/'feature_extractor.pt').write_bytes(b'changed weights')
    with pytest.raises(ValueError, match='verification failed'):
        inference.ImagePredictor(tmp_path, 'cpu')


def test_model_comparison_and_stale_result_reset(monkeypatch, tmp_path):
    (tmp_path/'data/raw/healthy').mkdir(parents=True)
    Image.new('RGB', (32, 32), (70, 120, 50)).save(tmp_path/'data/raw/healthy/sample.jpg')
    catalog = [{'version': n, 'name': f'Model {n}', 'path': str(tmp_path/f'v{n}'),
                'ready': n in (1, 5), 'status': 'Ready' if n in (1, 5) else 'Model files needed',
                'signature': str(tmp_path/str(n)), 'metrics': {'accuracy': .8, 'macro_f1': .7}}
               for n in range(1, 6)]
    monkeypatch.setattr(inference, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(inference, 'model_catalog', lambda: catalog)
    monkeypatch.setattr(inference, 'validation_samples', lambda: [
        {'path': 'healthy/sample.jpg', 'label': 'healthy', 'split': 'val'}])

    class FakePredictor:
        def __init__(self, path, device):
            self.path = path

        def predict(self, image):
            assert image.mode == 'RGB'
            return 'healthy' if self.path.endswith('v5') else 'fungi'

    monkeypatch.setattr(inference, 'ImagePredictor', FakePredictor)
    app_path = Path(__file__).resolve().parents[1]/'app.py'
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    assert app.button(key='analyse').disabled
    assert app.multiselect(key='selected_models').options == ['V1 · Model 1', 'V5 · Model 5']
    app.button(key='use_sample').click().run()
    app.button(key='analyse').click().run()
    assert app.session_state['predictions'][0]['category'] == 'healthy'
    app.multiselect(key='selected_models').set_value([1, 5]).run()
    assert 'predictions' not in app.session_state
    app.button(key='analyse').click().run()
    assert [row['category'] for row in app.session_state['predictions']] == ['fungi', 'healthy']
    assert not app.exception
    for entry in catalog:
        entry.update(ready=True, status='Ready to test')
    app.run()
    app.multiselect(key='selected_models').set_value([1, 2, 3, 4, 5]).run()
    app.button(key='analyse').click().run()
    assert len(app.session_state['predictions']) == 5
    assert app.dataframe[0].value['Model'].tolist() == ['V1', 'V2', 'V3', 'V4', 'V5']
    assert not app.exception
