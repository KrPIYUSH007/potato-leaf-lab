"""Reconstruct V2-V4 from their recorded settings and export complete image bundles."""
import argparse
import csv
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .baseline import configure_torch, environment_report, select_device, write_json, write_validation_reports
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
import torch

from .download import CLASSES, sha256
from .prepare import validate_manifest
from .v5 import BACKBONES, apply_specialists, get_features, metric_pair

BUNDLE_FORMAT = 'reconstructed-svm-v1'
FEATURE_NAMES = {2: ['inception'], 3: ['inception', 'resnet50'],
                 4: ['inception', 'resnet50', 'convnext']}


def combine_features(features, names, normalize_each):
    return np.hstack([Normalizer().transform(features[name]) if normalize_each else features[name]
                      for name in names])


def aligned_probability(model, values):
    probability = model.predict_proba(values)
    return probability[:, [list(model.classes_).index(label) for label in CLASSES]]


def predict_transformed(bundle, values):
    if bundle['version'] == 2:
        return bundle['members'][0].predict(values)
    probability = np.zeros((len(values), len(CLASSES)))
    for model, weight in zip(bundle['members'], bundle['weights'], strict=True):
        probability += weight * aligned_probability(model, values)
    predicted = np.array(CLASSES)[probability.argmax(axis=1)]
    if bundle['version'] == 4:
        expert_predictions = []
        for expert in bundle['experts']:
            scores = expert.predict_proba(values)
            expert_predictions.append(expert.classes_[scores.argmax(axis=1)])
        predicted = apply_specialists(probability, expert_predictions, bundle['thresholds'])
    return predicted


def predict_features(bundle, features):
    combined = combine_features(features, bundle['feature_names'], bundle['normalize_each'])
    return predict_transformed(bundle, bundle['preprocessor'].transform(combined))


def fit_classifier(version, training, labels, validation, settings):
    names = FEATURE_NAMES[version]
    normalize_each = version != 2
    x_train = combine_features(training, names, normalize_each)
    x_val = combine_features(validation, names, normalize_each)
    preprocessor = make_pipeline(StandardScaler(), Normalizer())
    x_train = preprocessor.fit_transform(x_train)
    x_val = preprocessor.transform(x_val)
    bundle = {'version': version, 'feature_names': names, 'normalize_each': normalize_each,
              'preprocessor': preprocessor}
    if version == 2:
        model = SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', cache_size=512)
        print('V2: fitting balanced InceptionV3 SVM', flush=True)
        bundle['members'] = [model.fit(x_train, labels)]
    elif version == 3:
        parameters = [dict(kernel='rbf', C=2.0, class_weight='balanced'),
                      dict(kernel='linear', C=1.0, class_weight='balanced'),
                      dict(kernel='rbf', C=3.0, class_weight=None),
                      dict(kernel='poly', degree=2, C=1.5, class_weight='balanced')]
        bundle['members'] = []
        for index, parameters_i in enumerate(parameters, 1):
            print(f'V3: fitting voting member {index}/4 with recorded probability calibration', flush=True)
            model = SVC(**parameters_i, gamma='scale', probability=True, random_state=42, cache_size=512)
            bundle['members'].append(model.fit(x_train, labels))
        bundle['weights'] = settings['ensemble_weights']
    else:
        gamma = 0.5 / (x_train.shape[1] * x_train.var())
        parameters = [dict(kernel='rbf', C=2.0, gamma='scale', class_weight='balanced'),
                      dict(kernel='linear', C=1.0, gamma='scale', class_weight='balanced'),
                      dict(kernel='rbf', C=1.5, gamma=gamma, class_weight='balanced'),
                      dict(kernel='poly', degree=2, C=1.5, gamma='scale', class_weight='balanced')]
        bundle['members'] = []
        for index, parameters_i in enumerate(parameters, 1):
            print(f'V4: fitting calibrated voting member {index}/4', flush=True)
            # Reproduce the original three-fold calibration after full-training preprocessing.
            model = CalibratedClassifierCV(SVC(**parameters_i, cache_size=512), cv=3)
            bundle['members'].append(model.fit(x_train, labels))
        bundle['weights'] = [0.35, 0.25, 0.25, 0.15]
        bundle['experts'] = []
        for pair, penalty in [(('fungi', 'pest'), 2.5), (('phytophthora', 'fungi'), 3.0)]:
            mask = np.isin(labels, pair)
            print(f'V4: fitting specialist for {pair[0]} / {pair[1]}', flush=True)
            expert = SVC(kernel='rbf', C=penalty, gamma='scale', class_weight='balanced',
                         probability=True, random_state=42, cache_size=512)
            bundle['experts'].append(expert.fit(x_train[mask], labels[mask]))
        thresholds = settings['arbitration_thresholds']
        bundle['thresholds'] = [thresholds['t_fp'], thresholds['t_pf']]
    return bundle, predict_transformed(bundle, x_val)


def compare_historical(version, rows, predictions):
    path = Path(f'reports/baseline-v{version}/validation_predictions.csv')
    with path.open(newline='', encoding='utf-8') as stream:
        original = {row['path']: row for row in csv.DictReader(stream)}
    if set(original) != {row['path'] for row in rows}:
        raise ValueError('Historical prediction paths differ from the current validation split')
    if any(original[row['path']]['true_label'] != row['label'] for row in rows):
        raise ValueError('Historical validation labels differ')
    matches = sum(original[row['path']]['predicted_label'] == prediction
                  for row, prediction in zip(rows, predictions, strict=True))
    return {'images': len(rows), 'matching_predictions': matches,
            'all_predictions_match': matches == len(rows),
            'source': path.as_posix()}


def existing_bundle_valid(out, report, manifest_hash, version):
    if not out.exists() and not report.exists():
        return False
    metadata = json.loads((out/'metadata.json').read_text(encoding='utf-8'))
    valid = (metadata.get('bundle_format') == BUNDLE_FORMAT
             and metadata.get('schema_version') == version
             and metadata.get('manifest_sha256') == manifest_hash
             and (report/'metrics.json').is_file())
    if not valid:
        raise ValueError(f'Existing output is incomplete or incompatible: {out}')
    for filename, expected in metadata['artifact_sha256'].items():
        if Path(filename).name != filename or sha256(out/filename) != expected:
            raise ValueError(f'Existing artifact is invalid: {filename}')
    return True


def main():
    parser = argparse.ArgumentParser(description='Rebuild V2-V4 and enable saved-image prediction')
    parser.add_argument('--versions', nargs='+', type=int, choices=[2, 3, 4], default=[2, 3, 4])
    parser.add_argument('--data', default='data/raw')
    parser.add_argument('--manifest', default='reports/data-v1/manifest.csv')
    parser.add_argument('--cache', default='runs/v5-cache')
    parser.add_argument('--out-root', default='runs')
    parser.add_argument('--report-root', default='reports/live-models')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    configure_torch()
    device = select_device(args.device)
    print('Verifying the frozen manifest and source image hashes', flush=True)
    rows = validate_manifest(args.manifest, args.data)
    train_rows = [row for row in rows if row['split'] == 'train']
    val_rows = [row for row in rows if row['split'] == 'val']
    manifest_hash = sha256(args.manifest)
    work = Path(args.cache)
    work.mkdir(parents=True, exist_ok=True)
    torch.hub.set_dir(str(work.parent/'torch-hub'))
    versions = [version for version in dict.fromkeys(args.versions)
                if not existing_bundle_valid(Path(args.out_root)/f'baseline-v{version}',
                                             Path(args.report_root)/f'v{version}', manifest_hash, version)]
    if not versions:
        print('Requested versions already have verified local bundles', flush=True)
        return
    needed = list(dict.fromkeys(name for version in versions for name in FEATURE_NAMES[version]))
    features, states = {}, {}
    for name in needed:
        states[name] = work/f'{name}-weights.pt'
        print(f'Loading verified features for {name}', flush=True)
        features[name] = get_features(name, train_rows+val_rows, args, manifest_hash, device, states[name])
    training = {name: values[:len(train_rows)] for name, values in features.items()}
    validation = {name: values[len(train_rows):] for name, values in features.items()}
    labels = np.array([row['label'] for row in train_rows])
    val_labels = np.array([row['label'] for row in val_rows])
    for version in versions:
        historical_metrics = json.loads(Path(f'reports/baseline-v{version}/metrics.json').read_text())
        bundle, predictions = fit_classifier(version, training, labels, validation, historical_metrics)
        score = metric_pair(val_labels, predictions)
        comparison = compare_historical(version, val_rows, predictions)
        out = Path(args.out_root)/f'baseline-v{version}'
        report = Path(args.report_root)/f'v{version}'
        out.parent.mkdir(parents=True, exist_ok=True)
        report.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f'.rebuild-v{version}-', dir=out.parent) as staging:
            model_stage = Path(staging)/'bundle'
            model_stage.mkdir()
            for name in FEATURE_NAMES[version]:
                shutil.copyfile(states[name], model_stage/f'{name}.pt')
            joblib.dump(bundle, model_stage/'classifier.joblib', compress=3)
            metadata = {
                'schema_version': version, 'bundle_format': BUNDLE_FORMAT,
                'created_at_utc': datetime.now(timezone.utc).isoformat(), 'seed': 42,
                'class_order': list(CLASSES), 'manifest_sha256': manifest_hash,
                'training_images': len(train_rows), 'validation_images': len(val_rows),
                'test_images_used': 0, 'tta': 'original_and_horizontal_flip_mean',
                'feature_names': FEATURE_NAMES[version], 'normalize_each': version != 2,
                'backbones': {name: {'weights': str(BACKBONES[name][1]),
                                     'transform': str(BACKBONES[name][1].transforms())}
                              for name in FEATURE_NAMES[version]},
                'artifact_sha256': {p.name: sha256(p) for p in model_stage.iterdir()},
                'validation_accuracy': score[1], 'validation_macro_f1': score[0],
                'historical_comparison': comparison, 'environment': environment_report(),
                'recipe': 'Recorded settings from the teammate experiment; no new parameter search',
            }
            write_json(model_stage/'metadata.json', metadata)
            with tempfile.TemporaryDirectory(prefix=f'.rebuild-report-v{version}-', dir=report.parent) as temp_report:
                report_stage = Path(temp_report)/'report'
                report_stage.mkdir()
                write_validation_reports(report_stage, val_rows, predictions, [])
                write_json(report_stage/'run.json', metadata)
                model_stage.rename(out)
                report_stage.rename(report)
        print(f'V{version} READY: accuracy={score[1]:.6f}, macro-F1={score[0]:.6f}; '
              f'historical prediction matches={comparison["matching_predictions"]}/{len(val_rows)}', flush=True)


if __name__ == '__main__':
    main()
