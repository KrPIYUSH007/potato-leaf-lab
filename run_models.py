"""Run V1-V5 on a photo or verify their saved validation predictions."""
import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSIONS = [1, 2, 3, 4, 5]


def select_validation_rows(rows, per_class=1, all_validation=False):
    selected, counts = [], Counter()
    for row in rows:
        if row['split'] != 'val':
            continue
        if all_validation or counts[row['label']] < per_class:
            selected.append(row)
            counts[row['label']] += 1
    return selected


def saved_predictions(version):
    folder = ROOT/f'reports/live-models/v{version}' if version in (2, 3, 4) else ROOT/f'reports/baseline-v{version}'
    with (folder/'validation_predictions.csv').open(newline='', encoding='utf-8') as stream:
        return {row['path']: row['predicted_label'] for row in csv.DictReader(stream)}


def prepare_cases(args):
    from leaflab.download import sha256
    from leaflab.inference import decode_image, validation_reference
    if args.command == 'predict':
        image = Path(args.image).resolve()
        content = image.read_bytes()
        decode_image(content)
        reference = validation_reference(content, ROOT)
        return [{'image': image, 'dataset_path': reference['path'] if reference else None,
                 'dataset_label': reference['label'] if reference else None}]
    from leaflab.prepare import validate_manifest
    rows = validate_manifest(ROOT/'reports/data-v1/manifest.csv')
    selected = select_validation_rows(rows, args.per_class, args.all_validation)
    if not selected:
        raise ValueError('No validation samples were selected')
    cases = []
    for row in selected:
        path = ROOT/'data/raw'/row['path']
        if sha256(path) != row['file_sha256']:
            raise ValueError(f'Image differs from the frozen manifest: {row["path"]}')
        cases.append({'image': path, 'dataset_path': row['path'], 'dataset_label': row['label']})
    return cases


def run_cases(args, entries, cases):
    from leaflab.inference import ImagePredictor, decode_image
    records, errors = [], []
    for version in args.versions:
        print(f'Loading V{version}...', flush=True)
        try:
            started = time.perf_counter()
            predictor = ImagePredictor(entries[version]['path'], args.device)
            load_seconds = time.perf_counter()-started
            expected = saved_predictions(version) if any(case['dataset_path'] for case in cases) else {}
            for index, case in enumerate(cases, 1):
                started = time.perf_counter()
                predicted = predictor.predict(decode_image(case['image']))
                label = case['dataset_label']
                saved = expected.get(case['dataset_path'])
                if args.command == 'verify' and saved is None:
                    raise ValueError(f'No recorded validation prediction for {case["dataset_path"]}')
                record = {'version': version, 'image': str(case['image']),
                          'dataset_path': case['dataset_path'], 'prediction': predicted,
                          'dataset_label': label,
                          'dataset_correct': predicted == label if label else None,
                          'saved_prediction': saved,
                          'saved_prediction_match': predicted == saved if saved is not None else None,
                          'device': str(predictor.device), 'model_load_seconds': load_seconds,
                          'prediction_seconds': time.perf_counter()-started}
                records.append(record)
                if args.command == 'predict':
                    check = str(record['dataset_correct']) if label else 'Unknown label'
                    print(f'V{version}: {predicted} | dataset label: {label or "unknown"} | correct: {check}', flush=True)
                elif len(cases) > 50 and index % 50 == 0:
                    print(f'V{version}: {index}/{len(cases)} validation images', flush=True)
            current = [row for row in records if row['version'] == version]
            if args.command == 'verify':
                matches = sum(row['saved_prediction_match'] is True for row in current)
                correct = sum(row['dataset_correct'] is True for row in current)
                print(f'V{version}: saved/live match {matches}/{len(current)}; '
                      f'dataset correct {correct}/{len(current)}', flush=True)
            del predictor
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            errors.append({'version': version, 'error': str(error)})
            print(f'V{version} ERROR: {error}', file=sys.stderr, flush=True)
    return records, errors


def write_results(out, args, records, errors):
    from leaflab.baseline import write_json
    out.mkdir(parents=True, exist_ok=False)
    summary = {'command': args.command, 'versions': args.versions,
               'scope': ('full_validation' if args.all_validation else 'sampled_validation')
                        if args.command == 'verify' else 'uploaded_image',
               'records': records, 'errors': errors}
    write_json(out/'results.json', summary)
    fields = ['version', 'image', 'prediction', 'dataset_label', 'dataset_correct',
              'saved_prediction', 'saved_prediction_match', 'device',
              'model_load_seconds', 'prediction_seconds']
    temporary = out/'predictions.csv.tmp'
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(out/'predictions.csv')
    print(f'Results saved in {out}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run and verify all five Potato Leaf Lab versions')
    commands = parser.add_subparsers(dest='command', required=True)
    status = commands.add_parser('status', help='List available model bundles and validation scores')
    predict = commands.add_parser('predict', help='Run models on one image')
    predict.add_argument('--image', required=True, help='Path to a JPG, PNG or other readable image')
    verify = commands.add_parser('verify', help='Compare live predictions with saved validation predictions')
    selection = verify.add_mutually_exclusive_group()
    selection.add_argument('--per-class', type=int, default=1,
                           help='Validation images per category; default 1 gives 35 predictions across five models')
    selection.add_argument('--all-validation', action='store_true', help='Run all 453 validation images per model')
    for command in (status, predict, verify):
        command.add_argument('--versions', nargs='+', type=int, choices=VERSIONS, default=VERSIONS)
    for command in (predict, verify):
        command.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
        command.add_argument('--out', help='New output directory; default is a timestamped folder under runs/model-tests')
    args = parser.parse_args(argv)
    args.versions = list(dict.fromkeys(args.versions))
    if args.command == 'verify' and args.per_class < 1:
        parser.error('--per-class must be positive')
    from leaflab.inference import model_catalog
    entries = {row['version']: row for row in model_catalog(ROOT)}
    if args.command == 'status':
        for version in args.versions:
            entry = entries[version]
            accuracy = entry['metrics'].get('accuracy')
            score = f'{100*accuracy:.2f}%' if accuracy is not None else 'unavailable'
            print(f'V{version}: {entry["status"]} | validation accuracy {score} | {entry["name"]}')
        return 0
    missing = [version for version in args.versions if not entries[version]['ready']]
    if missing:
        print(f'Model bundles are unavailable for {missing}. See RUN_AND_TEST.md for setup/rebuilding.', file=sys.stderr)
        return 2
    out = Path(args.out).resolve() if args.out else ROOT/'runs/model-tests'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    if out.exists():
        print(f'Output directory already exists: {out}. Choose a new --out directory.', file=sys.stderr)
        return 2
    try:
        from leaflab.baseline import select_device
        select_device(args.device)
        cases = prepare_cases(args)
        if args.command == 'verify':
            print(f'Verifying {len(cases)} validation images for each selected model.', flush=True)
        records, errors = run_cases(args, entries, cases)
        write_results(out, args, records, errors)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    mismatch = args.command == 'verify' and any(row['saved_prediction_match'] is False for row in records)
    return 1 if errors or mismatch else 0


if __name__ == '__main__':
    raise SystemExit(main())
