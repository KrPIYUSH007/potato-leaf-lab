"""Confidence-based fallback: the CNN ensemble answers when it is confident; otherwise V5 gives a second opinion.

Decision rule (settings in reports/fallback/config.json, chosen on validation data only):
1. CNN confidence >= threshold -> use the CNN answer ("confident").
2. Otherwise ask V5. Same answer -> use it ("agreed"; still worth checking: the CNN was unsure).
3. Different answers -> use the model that was more reliable on validation when it predicted
   that category (its precision for it), and mark the result "uncertain" so a person can check it.
"""
import json
import threading
from pathlib import Path

import numpy as np

from .download import CLASSES

CONFIG_PATH = Path('reports') / 'fallback' / 'config.json'
STATUSES = ('confident', 'agreed', 'uncertain')


def load_config(root):
    path = Path(root) / CONFIG_PATH
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def decide(cnn_probabilities, second_opinion, config):
    """Combine the CNN probabilities with a lazily requested V5 answer.

    cnn_probabilities: mapping of category -> probability (CNN ensemble).
    second_opinion: callable returning V5's category; only called when the CNN is unsure.
    """
    cnn_category = max(cnn_probabilities, key=cnn_probabilities.get)
    confidence = float(cnn_probabilities[cnn_category])
    result = {'cnn_category': cnn_category, 'cnn_confidence': confidence, 'v5_category': None,
              'threshold': config['threshold']}
    if confidence >= config['threshold']:
        return {**result, 'category': cnn_category, 'status': 'confident', 'decided_by': 'CNN'}
    v5_category = second_opinion()
    if v5_category not in CLASSES:
        raise ValueError('Second model returned an unknown category')
    result['v5_category'] = v5_category
    if v5_category == cnn_category:
        return {**result, 'category': cnn_category, 'status': 'agreed', 'decided_by': 'CNN and V5'}
    cnn_reliability = config['precision']['cnn'][cnn_category]
    v5_reliability = config['precision']['v5'][v5_category]
    if v5_reliability > cnn_reliability:
        return {**result, 'category': v5_category, 'status': 'uncertain', 'decided_by': 'V5'}
    return {**result, 'category': cnn_category, 'status': 'uncertain', 'decided_by': 'CNN'}


def precision_by_category(labels, predictions):
    """Share of each model's predictions of a category that were correct (0 when never predicted)."""
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    return {c: float((labels[predictions == c] == c).mean()) if (predictions == c).any() else 0.0
            for c in CLASSES}


def apply_rule(probabilities, v5_predictions, config):
    """Vectorised decide() for evaluation. probabilities: (N, 7) in CLASSES order."""
    results = []
    for row, v5 in zip(probabilities, v5_predictions, strict=True):
        results.append(decide(dict(zip(CLASSES, map(float, row))), lambda v5=v5: v5, config))
    return results


def select_threshold(labels, probabilities, v5_predictions, precision, thresholds):
    """Pick the threshold with the best validation macro-F1, then accuracy, then the higher threshold."""
    from sklearn.metrics import accuracy_score, f1_score
    scores = []
    for threshold in thresholds:
        config = {'threshold': float(threshold), 'precision': precision}
        decisions = apply_rule(probabilities, v5_predictions, config)
        predicted = [d['category'] for d in decisions]
        scores.append({'threshold': float(threshold),
                       'macro_f1': float(f1_score(labels, predicted, labels=list(CLASSES),
                                                  average='macro', zero_division=0)),
                       'accuracy': float(accuracy_score(labels, predicted)),
                       'v5_consulted': sum(d['v5_category'] is not None for d in decisions),
                       'uncertain': sum(d['status'] == 'uncertain' for d in decisions)})
    best = max(scores, key=lambda s: (round(s['macro_f1'], 10), round(s['accuracy'], 10), s['threshold']))
    return best, scores


class CNNEnsemble:
    """Equal-weight CNN ensemble returning per-category probabilities for one PIL image."""

    def __init__(self, model_paths, requested_device='auto'):
        import torch
        from . import cnn
        cnn.configure_torch()
        self.torch, self.cnn = torch, cnn
        self.device = cnn.select_device(requested_device)
        self.models = [cnn.load_model(path, self.device) for path in model_paths]
        if any(metadata['class_order'] != list(CLASSES) for _, metadata in self.models):
            raise ValueError('Unsupported class-label order')
        self.lock = threading.RLock()

    def probabilities(self, image):
        from .imaging import resize_array
        from .resources import MODEL_LOCK
        batch = self.torch.from_numpy(resize_array(image)).unsqueeze(0)
        with MODEL_LOCK, self.lock:
            values = self.cnn.ensemble_log_probs(self.models, batch, self.device)[0].exp().cpu().tolist()
        return dict(zip(CLASSES, values))


NEMATODE_ALERT_PROBABILITY = 0.10  # chosen on validation: shown on 14/453 photos, covering 8 of 9 nematode photos
NEMATODE_ADVICE = ('Nematodes attack the roots, so leaf symptoms alone cannot confirm them: yellowing and stunting '
                   'can also come from water or nutrient stress, and our models often confuse nematode with '
                   'bacteria or fungi. To confirm, dig up a plant and look for galls or small cysts on the roots, '
                   'or ask for a soil test.')


def nematode_alert(result):
    """Return a nematode caution for a Smart check result, or None when nematode is not a likely answer."""
    probability = float(result.get('probabilities', {}).get('nematode', 0.0))
    if result['category'] == 'nematode':
        return 'Nematode result: please confirm. ' + NEMATODE_ADVICE
    if result.get('v5_category') == 'nematode' or probability >= NEMATODE_ALERT_PROBABILITY:
        return (f'Nematode damage is also possible (CNN {probability:.0%}'
                f'{", V5 says nematode" if result.get("v5_category") == "nematode" else ""}). ' + NEMATODE_ADVICE)
    return None
