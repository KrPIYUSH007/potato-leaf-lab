"""Score a saved SVM bundle (v1-v5) on the validation split, or once on the reserved test split.

Uses the interface's own ImagePredictor, so preprocessing and classification match the live app.
Writes metrics.json, <split>_predictions.csv, confusion_matrix.csv and run.json, like `cnn-evaluate`.

    & ./.venv/Scripts/python.exe scripts/evaluate_svm_bundle.py --model runs/baseline-v5 --split val --report reports/v5-check-val
    & ./.venv/Scripts/python.exe scripts/evaluate_svm_bundle.py --model runs/baseline-v5 --split test --confirm-final-test --report reports/v5-final-test
"""
import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leaflab.baseline import environment_report, write_json  # noqa: E402
from leaflab.cnn import write_prediction_reports  # noqa: E402
from leaflab.download import sha256  # noqa: E402
from leaflab.inference import ImagePredictor  # noqa: E402
from leaflab.prepare import validate_manifest  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--model', required=True)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--confirm-final-test', action='store_true')
    parser.add_argument('--report', required=True)
    parser.add_argument('--data', default='data/raw')
    parser.add_argument('--manifest', default='reports/data-v1/manifest.csv')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    args = parser.parse_args()
    if args.split == 'test' and not args.confirm_final_test:
        raise SystemExit('The test split is reserved. Pass --confirm-final-test only for a locked model.')
    report = Path(args.report)
    if report.exists():
        raise FileExistsError(f'Report directory already exists: {report}')
    rows = [row for row in validate_manifest(args.manifest, args.data) if row['split'] == args.split]
    predictor = ImagePredictor(args.model, args.device)
    started = time.perf_counter()
    predictions = []
    for index, row in enumerate(rows, 1):
        with Image.open(Path(args.data) / row['path']) as image:
            predictions.append(predictor.predict(image))
        if index % 50 == 0 or index == len(rows):
            print(f'Predicted {index}/{len(rows)} ({time.perf_counter() - started:.0f}s)', flush=True)
    seconds = time.perf_counter() - started
    report.mkdir(parents=True)
    write_prediction_reports(report, rows, predictions, args.split)
    write_json(report / 'run.json', {
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'split': args.split,
        'manifest_sha256': sha256(args.manifest), 'model': str(args.model),
        'model_metadata_sha256': sha256(Path(args.model) / 'metadata.json'),
        'artifact_sha256': predictor.metadata.get('artifact_sha256'),
        'device': str(predictor.device), 'inference_seconds': seconds,
        'environment': environment_report()})
    correct = sum(p == r['label'] for p, r in zip(predictions, rows))
    print(f'{args.split}: {correct}/{len(rows)} correct; see {report}/metrics.json', flush=True)


if __name__ == '__main__':
    main()
