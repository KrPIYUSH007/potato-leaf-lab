"""Runner checks for dataset separation, missing bundles and honest result reporting."""
import json

import pytest
from PIL import Image

pytest.importorskip('torch')
from leaflab import inference
import run_models


def catalog():
    return [{'version': version, 'path': f'model-{version}', 'ready': True,
             'status': 'Ready', 'metrics': {}, 'name': f'Model {version}'}
            for version in range(1, 6)]


class FakePredictor:
    def __init__(self, path, device):
        self.device = device

    def predict(self, image):
        return 'pest'


def test_validation_selection_excludes_training_and_test_rows():
    rows = [{'split': split, 'label': label, 'path': f'{split}/{label}/{index}.jpg'}
            for split in ['train', 'val', 'test'] for label in ['fungi', 'pest']
            for index in [0, 1]]
    subset = run_models.select_validation_rows(rows, per_class=1)
    assert len(subset) == 2 and all(row['split'] == 'val' for row in subset)
    assert len(run_models.select_validation_rows(rows, all_validation=True)) == 4


def test_prediction_runner_accepts_a_path_with_spaces_and_writes_results(monkeypatch, tmp_path):
    image = tmp_path/'leaf photo.png'
    Image.new('RGB', (24, 24)).save(image)
    monkeypatch.setattr(inference, 'model_catalog', lambda root: catalog())
    monkeypatch.setattr(inference, 'ImagePredictor', FakePredictor)
    monkeypatch.setattr(inference, 'validation_reference', lambda content, root: None)
    out = tmp_path/'output'
    result = run_models.main(['predict', '--image', str(image), '--versions', '1', '5',
                              '--device', 'cpu', '--out', str(out)])
    assert result == 0
    report = json.loads((out/'results.json').read_text())
    assert [row['version'] for row in report['records']] == [1, 5]
    assert all(row['dataset_correct'] is None for row in report['records'])
    assert (out/'predictions.csv').is_file()


def test_missing_bundle_causes_nonzero_exit(monkeypatch, tmp_path):
    entries = catalog()
    entries[0]['ready'] = False
    monkeypatch.setattr(inference, 'model_catalog', lambda root: entries)
    assert run_models.main(['predict', '--image', str(tmp_path/'leaf.jpg')]) == 2


@pytest.mark.parametrize('saved_prediction,expected_exit', [('pest', 0), ('fungi', 1)])
def test_verification_separates_consistency_from_classification_correctness(
        monkeypatch, tmp_path, saved_prediction, expected_exit):
    image = tmp_path/'leaf.png'
    Image.new('RGB', (24, 24)).save(image)
    monkeypatch.setattr(inference, 'model_catalog', lambda root: catalog())
    monkeypatch.setattr(inference, 'ImagePredictor', FakePredictor)
    monkeypatch.setattr(run_models, 'prepare_cases', lambda args: [
        {'image': image, 'dataset_path': 'fungi/leaf.png', 'dataset_label': 'fungi'}])
    monkeypatch.setattr(run_models, 'saved_predictions', lambda version: {'fungi/leaf.png': saved_prediction})
    out = tmp_path/'verification'
    result = run_models.main(['verify', '--versions', '1', '--device', 'cpu', '--out', str(out)])
    assert result == expected_exit
    record = json.loads((out/'results.json').read_text())['records'][0]
    assert record['dataset_correct'] is False
    assert record['saved_prediction_match'] == (saved_prediction == 'pest')
