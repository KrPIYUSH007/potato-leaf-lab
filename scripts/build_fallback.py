"""Choose and evaluate the CNN -> V5 confidence-based fallback (leaflab/fallback.py).

`select` uses validation data only: CNN ensemble probabilities and V5's validation predictions
(reports/v5-check-val). It writes reports/fallback/config.json, which the app reads.
`test` applies the locked config once to the test images, using V5's recorded test predictions
(reports/v5-final-test). Both models' test scores were already known, so this is an estimate.

    & ./.venv/Scripts/python.exe scripts/build_fallback.py select
    & ./.venv/Scripts/python.exe scripts/build_fallback.py test --confirm-final-test
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leaflab import fallback  # noqa: E402
from leaflab.cnn import classification_metrics  # noqa: E402
from leaflab.download import CLASSES, sha256  # noqa: E402
from leaflab.prepare import validate_manifest  # noqa: E402

CNN_MODELS = ['runs/cnn-pre-v2', 'runs/cnn-pre-v2-seed7', 'runs/cnn-pre-v2-seed21']
V5_PREDICTIONS = {'val': 'reports/v5-check-val/validation_predictions.csv',
                  'test': 'reports/v5-final-test/test_predictions.csv'}
THRESHOLDS = [round(t, 2) for t in np.arange(0.50, 0.951, 0.05)]
OUT = Path('reports/fallback')


def cnn_probabilities(rows, data, device):
    from PIL import Image
    ensemble = fallback.CNNEnsemble(CNN_MODELS, device)
    result = []
    for row in rows:
        with Image.open(Path(data) / row['path']) as image:
            probabilities = ensemble.probabilities(image)
        result.append([probabilities[c] for c in CLASSES])
    return np.array(result)


def v5_predictions(split, rows):
    with open(V5_PREDICTIONS[split], newline='', encoding='utf-8') as stream:
        recorded = {r['path']: r['predicted_label'] for r in csv.DictReader(stream)}
    return [recorded[row['path']] for row in rows]


def write_decisions(path, rows, decisions):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['path', 'true_label', 'final_category', 'status', 'decided_by',
                         'cnn_category', 'cnn_confidence', 'v5_category'])
        writer.writerows([r['path'], r['label'], d['category'], d['status'], d['decided_by'],
                          d['cnn_category'], f'{d["cnn_confidence"]:.4f}', d['v5_category'] or '']
                         for r, d in zip(rows, decisions))


def summary(rows, decisions, split):
    labels = [r['label'] for r in rows]
    metrics = classification_metrics(labels, [d['category'] for d in decisions], split)
    metrics['status_counts'] = {s: sum(d['status'] == s for d in decisions) for s in fallback.STATUSES}
    metrics['status_accuracy'] = {
        s: float(np.mean([d['category'] == l for d, l in zip(decisions, labels) if d['status'] == s]))
        for s in fallback.STATUSES if metrics['status_counts'][s]}
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('step', choices=['select', 'test'])
    parser.add_argument('--confirm-final-test', action='store_true')
    parser.add_argument('--data', default='data/raw')
    parser.add_argument('--manifest', default='reports/data-v1/manifest.csv')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    all_rows = validate_manifest(args.manifest, args.data)
    if args.step == 'select':
        rows = [r for r in all_rows if r['split'] == 'val']
        labels = [r['label'] for r in rows]
        probabilities = cnn_probabilities(rows, args.data, args.device)
        v5 = v5_predictions('val', rows)
        cnn_predicted = [CLASSES[i] for i in probabilities.argmax(1)]
        precision = {'cnn': fallback.precision_by_category(labels, cnn_predicted),
                     'v5': fallback.precision_by_category(labels, v5)}
        best, scores = fallback.select_threshold(labels, probabilities, v5, precision, THRESHOLDS)
        config = {
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'description': 'CNN ensemble answers when confident; otherwise V5 is consulted (see leaflab/fallback.py)',
            'threshold': best['threshold'], 'precision': precision,
            'cnn_models': CNN_MODELS, 'second_model_version': 5,
            'selected_on': 'validation (453 images) only; highest macro-F1, then accuracy, then higher threshold',
            'manifest_sha256': sha256(args.manifest),
            'cnn_model_sha256': [json.loads((Path(p) / 'metadata.json').read_text())['model_sha256']
                                 for p in CNN_MODELS]}
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / 'config.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
        (OUT / 'threshold_search_val.json').write_text(json.dumps(scores, indent=2) + '\n', encoding='utf-8')
        decisions = fallback.apply_rule(probabilities, v5, config)
        (OUT / 'validation_metrics.json').write_text(
            json.dumps(summary(rows, decisions, 'val'), indent=2) + '\n', encoding='utf-8')
        write_decisions(OUT / 'validation_decisions.csv', rows, decisions)
        print(json.dumps({'threshold': best, 'search': scores}, indent=2))
    else:
        if not args.confirm_final_test:
            raise SystemExit('Pass --confirm-final-test to apply the locked config to the test images.')
        if (OUT / 'test_metrics.json').exists():
            raise FileExistsError('The fallback test estimate already exists')
        config = fallback.load_config('.')
        rows = [r for r in all_rows if r['split'] == 'test']
        decisions = fallback.apply_rule(cnn_probabilities(rows, args.data, args.device),
                                        v5_predictions('test', rows), config)
        metrics = summary(rows, decisions, 'test')
        metrics['note'] = ('Estimate: both models\' test scores were already known when this rule was built; '
                           'the threshold and tie-break were chosen on validation only.')
        (OUT / 'test_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
        write_decisions(OUT / 'test_decisions.csv', rows, decisions)
        print(json.dumps({k: metrics[k] for k in ('accuracy', 'macro_f1', 'status_counts', 'status_accuracy')},
                         indent=2))


if __name__ == '__main__':
    main()
