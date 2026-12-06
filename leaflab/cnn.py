"""Custom four-block CNN trained from scratch, with optional optimisation settings.

Every option defaults to the Phase IV v1 behaviour (C1/C2), so earlier runs stay reproducible.
"""
import csv
import hashlib
import json
import math
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import v2

from .baseline import configure_torch, environment_report, select_device, write_json
from .download import CLASSES, sha256
from .imaging import resize_array
from .prepare import validate_manifest

CACHE_SIZE = 256
INPUT_SIZE = 224
FILTERS = (32, 64, 128, 256)
DEFAULTS = {'optimizer': 'Adam', 'learning_rate': 1e-3, 'batch_size': 32, 'max_epochs': 50,
            'dropout': 0.35, 'early_stopping_patience': 8, 'seed': 42}
AUGMENTATION = {
    'random_resized_crop': {'size': INPUT_SIZE, 'scale': [0.6, 1.0], 'ratio': [0.85, 1.18]},
    'horizontal_flip': 0.5, 'vertical_flip': 0.5, 'random_rotation_degrees': 15,
    'color_jitter': {'brightness': 0.2, 'contrast': 0.2, 'saturation': 0.2, 'hue': 0.02},
}
STRONG_EXTRAS = {'rand_augment': {'num_ops': 2, 'magnitude': 9},
                 'random_erasing': {'p': 0.25, 'scale': [0.02, 0.15], 'value': 0}}
# Optimisation options. These defaults reproduce the v1 (C1/C2) runs exactly.
OPTION_DEFAULTS = {'loss_weighting': 'none', 'optimizer': 'adam', 'weight_decay': 0.0,
                   'schedule': 'constant', 'warmup_epochs': 0, 'label_smoothing': 0.0,
                   'augmentation': 'basic', 'tta': False, 'width': 1.0}
VARIANTS = {'standard': 'none', 'weighted': 'balanced', 'sqrt-weighted': 'sqrt'}
TTA_VIEWS = ('original', 'horizontal_flip', 'vertical_flip')


def scaled_filters(width=1.0):
    return tuple(int(round(f * width)) for f in FILTERS)


class LeafCNN(nn.Module):
    """Four blocks of two 3x3 conv-BN-ReLU layers and 2x2 max pooling, then GAP."""

    def __init__(self, classes=len(CLASSES), filters=FILTERS, dropout=0.35):
        super().__init__()
        layers, channels = [], 3
        for width in filters:
            layers += [nn.Conv2d(channels, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
                       nn.ReLU(inplace=True),
                       nn.Conv2d(width, width, 3, padding=1, bias=False), nn.BatchNorm2d(width),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            channels = width
        self.features = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels, classes)

    def forward(self, x):
        # Mean over spatial axes is global average pooling with a deterministic CUDA backward.
        return self.classifier(self.dropout(self.features(x).mean(dim=(2, 3))))


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def class_weights(labels, mode='balanced', class_names=CLASSES):
    """Loss weights in class order from the supplied (training) labels.

    balanced: N / (K * n_c).  sqrt: square root of the balanced weights (a softer correction).
    """
    counts = Counter(labels)
    if set(counts) != set(class_names):
        raise ValueError('Every category must occur in the training labels')
    weights = [len(labels) / (len(class_names) * counts[label]) for label in class_names]
    if mode == 'sqrt':
        return [math.sqrt(w) for w in weights]
    if mode != 'balanced':
        raise ValueError(f'Unknown class-weighting mode: {mode}')
    return weights


def load_resized(source):
    """EXIF-correct, convert to RGB, resize shorter edge and center-crop to CACHE_SIZE."""
    with Image.open(source) as image:
        return resize_array(image)


def cached_images(rows, root, manifest_hash, cache):
    key = hashlib.sha256(json.dumps({'manifest_sha256': manifest_hash, 'size': CACHE_SIZE,
                                     'paths': [r['path'] for r in rows]}).encode()).hexdigest()
    path = Path(cache) / f'{key}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved['key'].item() == key and saved['images'].shape == (len(rows), 3, CACHE_SIZE, CACHE_SIZE):
                print(f'Reused resized-image cache for {len(rows)} images', flush=True)
                return torch.from_numpy(saved['images'])
        raise ValueError(f'Invalid image cache: {path}')
    started = time.perf_counter()
    images = np.empty((len(rows), 3, CACHE_SIZE, CACHE_SIZE), dtype=np.uint8)
    for index, row in enumerate(rows):
        images[index] = load_resized(Path(root) / row['path'])
        if index % 250 == 0 or index + 1 == len(rows):
            print(f'Resized {index + 1}/{len(rows)} ({time.perf_counter() - started:.1f}s)', flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as stream:
        temporary = Path(stream.name)
        np.savez(stream, images=images, key=np.array(key))
    temporary.replace(path)
    return torch.from_numpy(images)


def channel_statistics(images, chunk=512):
    """Per-channel mean/std in [0, 1] units from the supplied (training) images, in chunks."""
    total = torch.zeros(3, dtype=torch.float64)
    squares = torch.zeros(3, dtype=torch.float64)
    count = 0
    for start in range(0, len(images), chunk):
        values = torch.as_tensor(images[start:start + chunk]).to(torch.float64) / 255
        total += values.sum(dim=(0, 2, 3))
        squares += (values ** 2).sum(dim=(0, 2, 3))
        count += values.numel() // 3
    mean = total / count
    variance = (squares - count * mean ** 2) / max(count - 1, 1)
    return mean.tolist(), variance.clamp_min(0).sqrt().tolist()


def train_transform(augmentation='basic'):
    a = AUGMENTATION
    steps = [
        v2.RandomResizedCrop(INPUT_SIZE, scale=tuple(a['random_resized_crop']['scale']),
                             ratio=tuple(a['random_resized_crop']['ratio']), antialias=True),
        v2.RandomHorizontalFlip(a['horizontal_flip']), v2.RandomVerticalFlip(a['vertical_flip']),
        v2.RandomRotation(a['random_rotation_degrees']),
        v2.ColorJitter(**a['color_jitter']),
    ]
    if augmentation == 'strong':
        s = STRONG_EXTRAS
        steps += [v2.RandAugment(**s['rand_augment']),
                  v2.RandomErasing(p=s['random_erasing']['p'], scale=tuple(s['random_erasing']['scale']),
                                   value=s['random_erasing']['value'])]
    elif augmentation != 'basic':
        raise ValueError(f'Unknown augmentation: {augmentation}')
    return v2.Compose(steps)


def augmentation_description(augmentation):
    return AUGMENTATION if augmentation == 'basic' else {**AUGMENTATION, **STRONG_EXTRAS}


def eval_transform():
    return v2.CenterCrop(INPUT_SIZE)


def normalize(batch, mean, std):
    mean = torch.tensor(mean, device=batch.device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=batch.device).view(1, 3, 1, 1)
    return (batch.float() / 255 - mean) / std


def batches(images, labels, batch_size, transform, generator=None):
    order = (torch.randperm(len(images), generator=generator) if generator is not None
             else torch.arange(len(images)))
    for start in range(0, len(images), batch_size):
        index = order[start:start + batch_size]
        yield torch.stack([transform(torch.as_tensor(images[int(i)])) for i in index]), labels[index]


def lr_factor(epoch_index, total_epochs, schedule='constant', warmup_epochs=0):
    """Learning-rate multiplier for a 0-based epoch: linear warm-up, then constant or cosine."""
    if warmup_epochs and epoch_index < warmup_epochs:
        return (epoch_index + 1) / warmup_epochs
    if schedule == 'constant':
        return 1.0
    if schedule != 'cosine':
        raise ValueError(f'Unknown schedule: {schedule}')
    progress = (epoch_index - warmup_epochs) / max(1, total_epochs - warmup_epochs)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * progress))


def predict(model, images, mean, std, device, batch_size=64, tta=False):
    """Log-probabilities. With TTA, probabilities are averaged over original and flipped views."""
    model.eval()
    outputs = []
    with torch.inference_mode():
        for batch, _ in batches(images, torch.zeros(len(images), dtype=torch.long),
                                batch_size, eval_transform()):
            batch = normalize(batch.to(device), mean, std)
            views = [batch, batch.flip(3), batch.flip(2)] if tta else [batch]
            probabilities = torch.stack([model(view).float().softmax(1) for view in views]).mean(0)
            outputs.append(probabilities.clamp_min(1e-12).log().cpu())
    return torch.cat(outputs)


def make_optimizer(model, name, learning_rate, weight_decay):
    if name == 'adam':
        return torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    if name == 'adamw':
        return torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    raise ValueError(f'Unknown optimizer: {name}')


def load_pretrained_features(model, bundle):
    """Copy convolutional feature weights from a pretraining bundle; the classifier stays new."""
    root = Path(bundle)
    metadata = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
    if sha256(root / 'model.pt') != metadata['model_sha256']:
        raise ValueError('Pretrained artifact has changed: model.pt')
    if list(metadata['architecture']['filters']) != [m.out_channels for m in model.features
                                                     if isinstance(m, nn.Conv2d)][1::2]:
        raise ValueError('Pretrained bundle has a different network width')
    state = torch.load(root / 'model.pt', map_location='cpu', weights_only=True)
    features = {k[len('features.'):]: v for k, v in state.items() if k.startswith('features.')}
    model.features.load_state_dict(features)
    return {'bundle': str(root), 'model_sha256': metadata['model_sha256'],
            'pretraining_data': metadata.get('training_data')}


def train_model(train_images, train_labels, val_images, val_labels, device, *, epochs, batch_size,
                learning_rate, dropout, patience, seed, mean, std, class_names=CLASSES,
                init_from=None, **options):
    unknown = set(options) - set(OPTION_DEFAULTS)
    if unknown:
        raise TypeError(f'Unknown training options: {sorted(unknown)}')
    o = {**OPTION_DEFAULTS, **options}
    torch.manual_seed(seed)
    model = LeafCNN(classes=len(class_names), filters=scaled_filters(o['width']), dropout=dropout)
    pretrained = load_pretrained_features(model, init_from) if init_from else None
    model = model.to(device)
    weights = None
    if o['loss_weighting'] != 'none':
        weights = torch.tensor(class_weights([class_names[i] for i in train_labels.tolist()],
                                             o['loss_weighting'], class_names),
                               dtype=torch.float32, device=device)
    optimizer = make_optimizer(model, o['optimizer'], learning_rate, o['weight_decay'])
    generator = torch.Generator().manual_seed(seed)
    transform = train_transform(o['augmentation'])
    labels_range = list(range(len(class_names)))
    best, history, stale = None, [], 0
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        current_lr = learning_rate * lr_factor(epoch - 1, epochs, o['schedule'], o['warmup_epochs'])
        for group in optimizer.param_groups:
            group['lr'] = current_lr
        model.train()
        total_loss, seen = 0.0, 0
        for batch, target in batches(train_images, train_labels, batch_size, transform, generator):
            batch, target = normalize(batch.to(device), mean, std), target.to(device)
            loss = F.cross_entropy(model(batch), target, weight=weights,
                                   label_smoothing=o['label_smoothing'])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(target)
            seen += len(target)
        log_probs = predict(model, val_images, mean, std, device, tta=o['tta'])
        val_loss = F.nll_loss(log_probs, val_labels,
                              weight=None if weights is None else weights.cpu()).item()
        predicted = log_probs.argmax(1).numpy()
        record = {'epoch': epoch, 'learning_rate': current_lr, 'train_loss': total_loss / seen,
                  'val_loss': val_loss,
                  'val_accuracy': float(accuracy_score(val_labels.numpy(), predicted)),
                  'val_macro_f1': float(f1_score(val_labels.numpy(), predicted, labels=labels_range,
                                                 average='macro', zero_division=0)),
                  'seconds': time.perf_counter() - started}
        history.append(record)
        improved = best is None or (record['val_macro_f1'], record['val_accuracy']) > \
            (best['val_macro_f1'], best['val_accuracy'])
        if improved:
            best = dict(record, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
            stale = 0
        else:
            stale += 1
        print(f"Epoch {epoch:3d}: lr {current_lr:.2e}, train loss {record['train_loss']:.4f}, "
              f"val loss {val_loss:.4f}, val acc {record['val_accuracy']:.4f}, "
              f"macro-F1 {record['val_macro_f1']:.4f}{' *' if improved else ''} "
              f"({record['seconds']:.1f}s)", flush=True)
        if stale >= patience:
            print(f'Early stopping after {patience} epochs without validation macro-F1 improvement',
                  flush=True)
            break
    model.load_state_dict(best.pop('state'))
    best['pretrained'] = pretrained
    return model, best, history, weights


def classification_metrics(labels, predictions, partition, class_names=CLASSES):
    report = classification_report(labels, predictions, labels=list(class_names),
                                   output_dict=True, zero_division=0)
    return {'partition': partition, 'images': len(labels), 'class_order': list(class_names),
            'accuracy': float(accuracy_score(labels, predictions)),
            'macro_f1': float(f1_score(labels, predictions, labels=list(class_names),
                                       average='macro', zero_division=0)),
            'classification_report': report,
            'confusion_matrix': confusion_matrix(labels, predictions, labels=list(class_names)).tolist()}


def write_prediction_reports(directory, rows, predictions, partition, class_names=CLASSES):
    labels = [row['label'] for row in rows]
    metrics = classification_metrics(labels, predictions, partition, class_names)
    write_json(directory / 'metrics.json', metrics)
    with (directory / f'{"validation" if partition == "val" else partition}_predictions.csv').open(
            'w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['path', 'true_label', 'predicted_label'])
        writer.writerows((r['path'], r['label'], p) for r, p in zip(rows, predictions, strict=True))
    with (directory / 'confusion_matrix.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['true / predicted', *class_names])
        writer.writerows([label, *values] for label, values in
                         zip(class_names, metrics['confusion_matrix'], strict=True))
    return metrics


def write_reports(directory, rows, predictions, history, class_names=CLASSES):
    metrics = write_prediction_reports(directory, rows, predictions, 'val', class_names)
    with (directory / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    return metrics


def limit_per_category(rows, limit):
    """Smoke-test subset: the first `limit` manifest rows of each category (None keeps all)."""
    if limit is None:
        return rows
    seen = Counter()
    kept = []
    for row in rows:
        if seen[row['label']] < limit:
            seen[row['label']] += 1
            kept.append(row)
    return kept


def options_from_args(args):
    return {'loss_weighting': VARIANTS[args.variant], 'optimizer': args.optimizer,
            'weight_decay': args.weight_decay, 'schedule': args.schedule,
            'warmup_epochs': args.warmup_epochs, 'label_smoothing': args.label_smoothing,
            'augmentation': args.augmentation, 'tta': args.tta, 'width': args.width}


def model_metadata(*, model, kind, variant, options, args, mean, std, best, history, weights,
                   training_seconds, environment, class_names, extra):
    return {
        'schema_version': 1, 'model': kind, 'variant': variant,
        'created_at_utc': datetime.now(timezone.utc).isoformat(), **extra,
        'class_order': list(class_names),
        'architecture': {'filters': list(scaled_filters(options['width'])), 'width_multiplier': options['width'],
                         'convs_per_block': 2, 'kernel': 3, 'batch_norm': True, 'activation': 'ReLU',
                         'downsample': 'maxpool2x2', 'head': 'global_average_pool, dropout, linear',
                         'dropout': DEFAULTS['dropout'], 'parameters': parameter_count(model)},
        'preprocessing': {'exif_transpose': True, 'color': 'RGB',
                          'resize_shorter_edge': CACHE_SIZE, 'center_crop_cache': CACHE_SIZE,
                          'eval_center_crop': INPUT_SIZE, 'interpolation': 'bilinear',
                          'normalization': 'training-image channel statistics',
                          'mean': mean, 'std': std},
        'evaluation': {'tta': options['tta'], 'tta_views': list(TTA_VIEWS) if options['tta'] else ['original']},
        'training_augmentation': augmentation_description(options['augmentation']),
        'training': {'optimizer': {'adam': 'Adam', 'adamw': 'AdamW'}[options['optimizer']],
                     'weight_decay': options['weight_decay'], 'learning_rate': args.learning_rate,
                     'schedule': options['schedule'], 'warmup_epochs': options['warmup_epochs'],
                     'label_smoothing': options['label_smoothing'],
                     'batch_size': args.batch_size, 'max_epochs': args.epochs,
                     'early_stopping_patience': args.patience, 'seed': args.seed,
                     'loss': {'none': 'cross-entropy', 'balanced': 'class-weighted cross-entropy',
                              'sqrt': 'square-root class-weighted cross-entropy'}[options['loss_weighting']],
                     'class_weights': None if weights is None else dict(zip(class_names, weights.cpu().tolist())),
                     'initialized_from': best.get('pretrained'),
                     'epochs_run': len(history), 'selected_epoch': best['epoch'],
                     'training_seconds': training_seconds},
        'options': options,
        'selection_rule': 'highest validation macro-F1, then accuracy, then earliest epoch',
        'environment': environment,
    }


def save_run(out, report, model, metadata, rows, predictions, history, class_names=CLASSES):
    out.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cnn-', dir=out.parent) as staging:
        bundle = Path(staging) / 'bundle'
        bundle.mkdir()
        torch.save(model.cpu().state_dict(), bundle / 'model.pt')
        metadata = {**metadata, 'model_sha256': sha256(bundle / 'model.pt'),
                    'model_bytes': (bundle / 'model.pt').stat().st_size}
        write_json(bundle / 'metadata.json', metadata)
        with tempfile.TemporaryDirectory(prefix='.cnn-report-', dir=report.parent) as temp_report:
            report_bundle = Path(temp_report) / 'report'
            report_bundle.mkdir()
            metrics = write_reports(report_bundle, rows, predictions, history, class_names)
            write_json(report_bundle / 'run.json', metadata)
            bundle.rename(out)
            report_bundle.rename(report)
    return metrics


def check_new_paths(out, report):
    if out.resolve() == report.resolve() or out.exists() or report.exists():
        raise FileExistsError('Choose separate, new output/report directories for this run')


def run_cnn(args):
    out, report = Path(args.out), Path(args.report)
    check_new_paths(out, report)
    configure_torch()
    # Some CUDA kernels lack deterministic implementations; warn instead of failing.
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = select_device(args.device)
    environment = environment_report()
    print(f'Checking dataset hashes before training on {device}', flush=True)
    rows = validate_manifest(args.manifest, args.data)
    train_rows = limit_per_category([r for r in rows if r['split'] == 'train'], args.limit)
    val_rows = limit_per_category([r for r in rows if r['split'] == 'val'], args.limit)
    manifest_hash = sha256(args.manifest)
    train_images = cached_images(train_rows, args.data, manifest_hash, args.cache)
    val_images = cached_images(val_rows, args.data, manifest_hash, args.cache)
    to_index = {label: i for i, label in enumerate(CLASSES)}
    train_labels = torch.tensor([to_index[r['label']] for r in train_rows])
    val_labels = torch.tensor([to_index[r['label']] for r in val_rows])
    mean, std = channel_statistics(train_images)
    options = options_from_args(args)
    started = time.perf_counter()
    model, best, history, weights = train_model(
        train_images, train_labels, val_images, val_labels, device, mean=mean, std=std,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        dropout=DEFAULTS['dropout'], patience=args.patience, seed=args.seed,
        init_from=args.init_from, **options)
    training_seconds = time.perf_counter() - started
    log_probs = predict(model, val_images, mean, std, device, tta=options['tta'])
    predictions = [CLASSES[i] for i in log_probs.argmax(1).tolist()]
    metadata = model_metadata(
        model=model, kind='custom_cnn_from_scratch', variant=args.variant, options=options, args=args,
        mean=mean, std=std, best=best, history=history, weights=weights,
        training_seconds=training_seconds, environment=environment, class_names=CLASSES,
        extra={'manifest_sha256': manifest_hash, 'training_images': len(train_rows),
               'validation_images': len(val_rows), 'test_images_used_for_fitting_or_selection': 0})
    metrics = save_run(out, report, model, metadata, val_rows, predictions, history)
    print(json.dumps({'saved_model': str(out), 'report': str(report),
                      'selected_epoch': best['epoch'], 'validation_accuracy': metrics['accuracy'],
                      'validation_macro_f1': metrics['macro_f1']}, indent=2), flush=True)


def load_model(model_path, device):
    root = Path(model_path)
    metadata = json.loads((root / 'metadata.json').read_text(encoding='utf-8'))
    if metadata['schema_version'] != 1 or metadata['model'] != 'custom_cnn_from_scratch':
        raise ValueError('Unsupported CNN model bundle')
    if sha256(root / 'model.pt') != metadata['model_sha256']:
        raise ValueError('Model artifact has changed: model.pt')
    model = LeafCNN(filters=tuple(metadata['architecture']['filters']),
                    dropout=metadata['architecture']['dropout'])
    model.load_state_dict(torch.load(root / 'model.pt', map_location='cpu', weights_only=True))
    return model.eval().to(device), metadata


def bundle_tta(metadata):
    return bool(metadata.get('evaluation', {}).get('tta', False))


def ensemble_log_probs(models, images, device):
    """Average each bundle's (TTA-aware) probabilities; one bundle gives that model's output."""
    probabilities = None
    for model, metadata in models:
        processing = metadata['preprocessing']
        p = predict(model, images, processing['mean'], processing['std'], device,
                    tta=bundle_tta(metadata)).exp()
        probabilities = p if probabilities is None else probabilities + p
    return (probabilities / len(models)).clamp_min(1e-12).log()


def predict_image(model_paths, image_path, requested_device='auto'):
    """Classify one image with a saved bundle, or with an equal-weight ensemble of several bundles."""
    configure_torch()
    device = select_device(requested_device)
    paths = [model_paths] if isinstance(model_paths, (str, Path)) else list(model_paths)
    models = [load_model(path, device) for path in paths]
    class_order = models[0][1]['class_order']
    if any(metadata['class_order'] != class_order for _, metadata in models):
        raise ValueError('All ensemble models must use the same class order')
    image = torch.from_numpy(load_resized(image_path)).unsqueeze(0)
    probabilities = ensemble_log_probs(models, image, device)[0].exp()
    index = int(probabilities.argmax())
    result = {'image': str(image_path), 'predicted_category': class_order[index],
              'model_confidence': float(probabilities[index]), 'models': len(models)}
    print(json.dumps(result, indent=2), flush=True)
    return result


def run_evaluate(args):
    """Score one bundle or an equal-weight ensemble on validation, or once on the reserved test split."""
    report = Path(args.report)
    if report.exists():
        raise FileExistsError(f'Report directory already exists: {report}')
    if args.split == 'test' and not args.confirm_final_test:
        raise SystemExit('The test split is reserved. Pass --confirm-final-test only for the locked final model.')
    configure_torch()
    device = select_device(args.device)
    rows = validate_manifest(args.manifest, args.data)
    split_rows = [r for r in rows if r['split'] == args.split]
    manifest_hash = sha256(args.manifest)
    images = cached_images(split_rows, args.data, manifest_hash, args.cache)
    models = [load_model(path, device) for path in args.models]
    for _, metadata in models:
        if metadata['manifest_sha256'] != manifest_hash:
            raise ValueError('A model was trained on a different manifest')
    started = time.perf_counter()
    log_probs = ensemble_log_probs(models, images, device)
    seconds = time.perf_counter() - started
    predictions = [CLASSES[i] for i in log_probs.argmax(1).tolist()]
    report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cnn-eval-', dir=report.parent) as staging:
        bundle = Path(staging) / 'report'
        bundle.mkdir()
        metrics = write_prediction_reports(bundle, split_rows, predictions, args.split)
        write_json(bundle / 'run.json', {
            'created_at_utc': datetime.now(timezone.utc).isoformat(), 'split': args.split,
            'manifest_sha256': manifest_hash, 'combination': 'mean of model probabilities',
            'models': [{'path': str(p), 'model_sha256': m['model_sha256'], 'seed': m['training']['seed'],
                        'tta': bundle_tta(m)} for p, (_, m) in zip(args.models, models, strict=True)],
            'inference_seconds': seconds, 'device': str(device), 'environment': environment_report()})
        bundle.rename(report)
    print(json.dumps({'report': str(report), 'split': args.split, 'models': len(models),
                      'accuracy': metrics['accuracy'], 'macro_f1': metrics['macro_f1']}, indent=2), flush=True)
    return metrics
