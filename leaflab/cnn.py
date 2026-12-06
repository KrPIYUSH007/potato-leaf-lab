"""Custom four-block CNN trained from scratch, with optional class-weighted loss."""
import csv
import hashlib
import json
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


def class_weights(labels):
    """N / (K * n_c) from the supplied (training) labels, in CLASSES order."""
    counts = Counter(labels)
    if set(counts) != set(CLASSES):
        raise ValueError('Every category must occur in the training labels')
    return [len(labels) / (len(CLASSES) * counts[label]) for label in CLASSES]


def load_resized(path):
    """EXIF-correct, convert to RGB, resize shorter edge and center-crop to CACHE_SIZE."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert('RGB')
        scale = CACHE_SIZE / min(image.size)
        size = (max(CACHE_SIZE, round(image.width * scale)), max(CACHE_SIZE, round(image.height * scale)))
        image = image.resize(size, Image.Resampling.BILINEAR)
        left, top = (image.width - CACHE_SIZE) // 2, (image.height - CACHE_SIZE) // 2
        image = image.crop((left, top, left + CACHE_SIZE, top + CACHE_SIZE))
        return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1).copy()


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


def channel_statistics(images):
    """Per-channel mean/std in [0, 1] units, computed from the supplied (training) images."""
    values = images.to(torch.float64) / 255
    return values.mean(dim=(0, 2, 3)).tolist(), values.std(dim=(0, 2, 3)).tolist()


def train_transform():
    a = AUGMENTATION
    return v2.Compose([
        v2.RandomResizedCrop(INPUT_SIZE, scale=tuple(a['random_resized_crop']['scale']),
                             ratio=tuple(a['random_resized_crop']['ratio']), antialias=True),
        v2.RandomHorizontalFlip(a['horizontal_flip']), v2.RandomVerticalFlip(a['vertical_flip']),
        v2.RandomRotation(a['random_rotation_degrees']),
        v2.ColorJitter(**a['color_jitter']),
    ])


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
        yield torch.stack([transform(images[i]) for i in index]), labels[index]


def predict(model, images, mean, std, device, batch_size=64):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for batch, _ in batches(images, torch.zeros(len(images), dtype=torch.long),
                                batch_size, eval_transform()):
            outputs.append(model(normalize(batch.to(device), mean, std)).float().cpu())
    return torch.cat(outputs)


def train_model(train_images, train_labels, val_images, val_labels, device, *, weighted,
                epochs, batch_size, learning_rate, dropout, patience, seed, mean, std):
    torch.manual_seed(seed)
    model = LeafCNN(dropout=dropout).to(device)
    weights = (torch.tensor(class_weights([CLASSES[i] for i in train_labels.tolist()]),
                            dtype=torch.float32, device=device) if weighted else None)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    transform = train_transform()
    best, history, stale = None, [], 0
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        total_loss, seen = 0.0, 0
        for batch, target in batches(train_images, train_labels, batch_size, transform, generator):
            batch, target = normalize(batch.to(device), mean, std), target.to(device)
            loss = F.cross_entropy(model(batch), target, weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(target)
            seen += len(target)
        logits = predict(model, val_images, mean, std, device)
        val_loss = F.cross_entropy(logits, val_labels, weight=None if weights is None else weights.cpu()).item()
        predicted = logits.argmax(1).numpy()
        record = {'epoch': epoch, 'train_loss': total_loss / seen, 'val_loss': val_loss,
                  'val_accuracy': float(accuracy_score(val_labels.numpy(), predicted)),
                  'val_macro_f1': float(f1_score(val_labels.numpy(), predicted,
                                                 labels=list(range(len(CLASSES))),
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
        print(f"Epoch {epoch:2d}: train loss {record['train_loss']:.4f}, val loss {val_loss:.4f}, "
              f"val acc {record['val_accuracy']:.4f}, macro-F1 {record['val_macro_f1']:.4f}"
              f"{' *' if improved else ''} ({record['seconds']:.1f}s)", flush=True)
        if stale >= patience:
            print(f'Early stopping after {patience} epochs without validation macro-F1 improvement',
                  flush=True)
            break
    model.load_state_dict(best.pop('state'))
    return model, best, history, weights


def write_reports(directory, rows, predictions, history):
    labels = [row['label'] for row in rows]
    report = classification_report(labels, predictions, labels=list(CLASSES),
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(labels, predictions, labels=list(CLASSES)).tolist()
    metrics = {'partition': 'val', 'images': len(rows), 'class_order': list(CLASSES),
               'accuracy': float(accuracy_score(labels, predictions)),
               'macro_f1': float(f1_score(labels, predictions, labels=list(CLASSES),
                                          average='macro', zero_division=0)),
               'classification_report': report, 'confusion_matrix': matrix}
    write_json(directory / 'metrics.json', metrics)
    with (directory / 'history.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (directory / 'validation_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['path', 'true_label', 'predicted_label'])
        writer.writerows((r['path'], r['label'], p) for r, p in zip(rows, predictions, strict=True))
    with (directory / 'confusion_matrix.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['true / predicted', *CLASSES])
        writer.writerows([label, *values] for label, values in zip(CLASSES, matrix, strict=True))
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


def run_cnn(args):
    out, report = Path(args.out), Path(args.report)
    if out.resolve() == report.resolve() or out.exists() or report.exists():
        raise FileExistsError('Choose separate, new output/report directories for this run')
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
    settings = dict(weighted=args.variant == 'weighted', epochs=args.epochs,
                    batch_size=args.batch_size, learning_rate=args.learning_rate,
                    dropout=DEFAULTS['dropout'], patience=args.patience, seed=args.seed)
    started = time.perf_counter()
    model, best, history, weights = train_model(train_images, train_labels, val_images, val_labels,
                                                device, mean=mean, std=std, **settings)
    training_seconds = time.perf_counter() - started
    logits = predict(model, val_images, mean, std, device)
    predictions = [CLASSES[i] for i in logits.argmax(1).tolist()]
    out.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cnn-', dir=out.parent) as staging:
        bundle = Path(staging) / 'bundle'
        bundle.mkdir()
        torch.save(model.cpu().state_dict(), bundle / 'model.pt')
        metadata = {
            'schema_version': 1, 'model': 'custom_cnn_from_scratch', 'variant': args.variant,
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'manifest_sha256': manifest_hash, 'training_images': len(train_rows),
            'validation_images': len(val_rows), 'test_images_used_for_fitting_or_selection': 0,
            'class_order': list(CLASSES),
            'architecture': {'filters': list(FILTERS), 'convs_per_block': 2, 'kernel': 3,
                             'batch_norm': True, 'activation': 'ReLU', 'downsample': 'maxpool2x2',
                             'head': 'global_average_pool, dropout, linear',
                             'dropout': DEFAULTS['dropout'],
                             'parameters': parameter_count(model)},
            'preprocessing': {'exif_transpose': True, 'color': 'RGB',
                              'resize_shorter_edge': CACHE_SIZE, 'center_crop_cache': CACHE_SIZE,
                              'eval_center_crop': INPUT_SIZE, 'interpolation': 'bilinear',
                              'normalization': 'training-image channel statistics',
                              'mean': mean, 'std': std},
            'training_augmentation': AUGMENTATION,
            'training': {'optimizer': 'Adam', 'learning_rate': args.learning_rate,
                         'batch_size': args.batch_size, 'max_epochs': args.epochs,
                         'early_stopping_patience': args.patience, 'seed': args.seed,
                         'loss': 'class-weighted cross-entropy' if weights is not None else 'cross-entropy',
                         'class_weights': None if weights is None else dict(zip(CLASSES, weights.cpu().tolist())),
                         'epochs_run': len(history), 'selected_epoch': best['epoch'],
                         'training_seconds': training_seconds},
            'selection_rule': 'highest validation macro-F1, then accuracy, then earliest epoch',
            'environment': environment,
            'model_sha256': sha256(bundle / 'model.pt'),
            'model_bytes': (bundle / 'model.pt').stat().st_size,
        }
        write_json(bundle / 'metadata.json', metadata)
        with tempfile.TemporaryDirectory(prefix='.cnn-report-', dir=report.parent) as temp_report:
            report_bundle = Path(temp_report) / 'report'
            report_bundle.mkdir()
            metrics = write_reports(report_bundle, val_rows, predictions, history)
            write_json(report_bundle / 'run.json', metadata)
            bundle.rename(out)
            report_bundle.rename(report)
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
    model = LeafCNN(dropout=metadata['architecture']['dropout'])
    model.load_state_dict(torch.load(root / 'model.pt', map_location='cpu', weights_only=True))
    return model.eval().to(device), metadata


def predict_image(model_path, image_path, requested_device='auto'):
    configure_torch()
    device = select_device(requested_device)
    model, metadata = load_model(model_path, device)
    processing = metadata['preprocessing']
    batch = eval_transform()(torch.from_numpy(load_resized(image_path))).unsqueeze(0)
    with torch.inference_mode():
        probabilities = model(normalize(batch.to(device), processing['mean'], processing['std'])).softmax(1)[0].cpu()
    index = int(probabilities.argmax())
    result = {'image': str(image_path), 'predicted_category': metadata['class_order'][index],
              'model_confidence': float(probabilities[index])}
    print(json.dumps(result, indent=2), flush=True)
    return result
