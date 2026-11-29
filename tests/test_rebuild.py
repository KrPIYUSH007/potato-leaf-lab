"""Checks for reconstructed-model fusion, class order and cascade inference."""
import json

import numpy as np
import pytest

pytest.importorskip('torch')
pytest.importorskip('torchvision')
from leaflab.download import CLASSES, sha256
from leaflab.inference import model_catalog
from leaflab.rebuild import BUNDLE_FORMAT, aligned_probability, combine_features, predict_transformed


def test_feature_fusion_respects_original_version_normalization():
    features = {'inception': np.array([[3.0, 4.0]]), 'resnet50': np.array([[0.0, 2.0]])}
    np.testing.assert_allclose(combine_features(features, ['inception'], False), [[3.0, 4.0]])
    np.testing.assert_allclose(combine_features(features, ['inception', 'resnet50'], True),
                               [[0.6, 0.8, 0.0, 1.0]])


class FixedProbabilities:
    def __init__(self, classes, values):
        self.classes_ = np.array(classes)
        self.values = np.array(values)

    def predict_proba(self, features):
        return self.values[:len(features)]


def test_voting_probability_columns_follow_labels():
    classes = list(CLASSES)[::-1]
    model = FixedProbabilities(classes, [list(range(7))])
    np.testing.assert_array_equal(aligned_probability(model, np.zeros((1, 2))), [[6, 5, 4, 3, 2, 1, 0]])


def test_reconstructed_cascade_uses_probability_winner_and_priority():
    probability = np.zeros((2, 7))
    probability[0, [1, 4, 5]] = [0.4, 0.35, 0.25]
    probability[1, [1, 4, 5]] = [0.35, 0.25, 0.4]
    bundle = {'version': 4, 'members': [FixedProbabilities(CLASSES, probability)],
              'weights': [1.0], 'thresholds': [0.1, 0.2],
              'experts': [FixedProbabilities(['fungi', 'pest'], [[0.1, 0.9], [0.1, 0.9]]),
                          FixedProbabilities(['fungi', 'phytophthora'], [[0.1, 0.9], [0.9, 0.1]])]}
    assert predict_transformed(bundle, np.zeros((2, 3))).tolist() == ['pest', 'fungi']
    bundle['version'] = 3
    assert predict_transformed(bundle, np.zeros((2, 3))).tolist() == ['fungi', 'phytophthora']


def test_catalog_uses_local_rebuild_scores_and_requires_complete_bundle(tmp_path):
    model = tmp_path/'runs/baseline-v2'
    model.mkdir(parents=True)
    for name in ['inception.pt', 'classifier.joblib']:
        (model/name).write_bytes(b'fixture')
    metadata = {'schema_version': 2, 'bundle_format': BUNDLE_FORMAT,
                'backbones': {'inception': {}}, 'validation_accuracy': 0.7, 'validation_macro_f1': 0.6,
                'artifact_sha256': {name: sha256(model/name) for name in ['inception.pt', 'classifier.joblib']}}
    (model/'metadata.json').write_text(json.dumps(metadata))
    original = tmp_path/'reports/baseline-v2'
    original.mkdir(parents=True)
    (original/'metrics.json').write_text(json.dumps({'accuracy': 0.9, 'macro_f1': 0.8}))
    entry = model_catalog(tmp_path)[1]
    assert entry['ready'] and entry['score_source'] == 'Local rebuild'
    assert entry['metrics']['accuracy'] == 0.7
    (model/'inception.pt').unlink()
    assert not model_catalog(tmp_path)[1]['ready']
