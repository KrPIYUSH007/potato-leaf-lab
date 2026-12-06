"""External field images (PLDD-UP) for CNN pretraining only.

External images never enter the project's validation or test partitions. Every external image
is compared with all 3,015 project images (every split) by file hash, pixel hash and difference
hash (also of the mirrored image); matches are excluded before pretraining.
"""
import csv
import hashlib
import json
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np

from .download import sha256
from .imaging import difference_hash, process_archive_image
from .prepare import validate_manifest

EXTENSIONS = {'.jpg', '.jpeg', '.png'}
# Folder / archive names used by PLDD-UP (Mendeley 3j4nfkvp2n, version 1).
PLDD_LABELS = {'eb': 'early_blight', 'lb': 'late_blight', 'healthy': 'healthy'}
PLDD_CLASSES = ('early_blight', 'healthy', 'late_blight')
FIELDS = ['index', 'archive', 'member', 'label', 'file_sha256', 'pixel_sha256', 'dhash',
          'mirror_dhash', 'nearest_project_distance', 'nearest_project_path', 'status', 'cache_index',
          'error']


def label_for(archive, member):
    parts = [PurePosixPath(archive).stem.lower(), *[p.lower() for p in PurePosixPath(member).parts[:-1]]]
    found = {PLDD_LABELS[p] for p in parts if p in PLDD_LABELS}
    if len(found) != 1:
        raise ValueError(f'Cannot determine exactly one PLDD-UP class for {archive}:{member}')
    return found.pop()


def list_images(archives):
    items = []
    for archive in archives:
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                if not info.is_dir() and PurePosixPath(info.filename).suffix.lower() in EXTENSIONS \
                        and not PurePosixPath(info.filename).name.startswith('._'):
                    items.append((str(archive), info.filename, label_for(archive, info.filename)))
    return items


def hamming_to_project(hashes, project_hashes):
    """Smallest Hamming distance from each 64-bit hash to any project hash, and its index."""
    project = np.array(project_hashes, dtype=np.uint64)
    distances = np.bitwise_count(np.array(hashes, dtype=np.uint64)[:, None] ^ project[None, :])
    return distances.min(1), distances.argmin(1)


def prepare_external(args):
    from .baseline import write_json
    out, cache = Path(args.out), Path(args.cache)
    if out.exists() or cache.exists():
        raise FileExistsError('Choose new --out and --cache paths for a new external audit')
    archives = sorted(Path(a) for a in args.archives)
    project = validate_manifest(args.manifest)
    project_file = {r['file_sha256']: r['path'] for r in project}
    project_pixel = {r['pixel_sha256']: r['path'] for r in project}
    project_dhash = [int(r['dhash'], 16) for r in project]
    items = list_images(archives)
    print(f'Found {len(items)} images in {len(archives)} archives: '
          f'{dict(Counter(label for *_, label in items))}', flush=True)
    cache.mkdir(parents=True)
    images = np.lib.format.open_memmap(cache / 'images-all.npy', mode='w+', dtype=np.uint8,
                                       shape=(len(items), 3, 256, 256))
    records, started = [], time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(process_archive_image, items, chunksize=4)):
            array = result.pop('array', None)
            if array is not None:
                images[index] = array
            records.append({'index': index, **result})
            if (index + 1) % 500 == 0 or index + 1 == len(items):
                print(f'Processed {index + 1}/{len(items)} ({time.perf_counter() - started:.0f}s)', flush=True)
    images.flush()
    valid = [r for r in records if 'error' not in r]
    near, where = hamming_to_project([r['dhash'] for r in valid], project_dhash)
    near_mirror, where_mirror = hamming_to_project([r['mirror_dhash'] for r in valid], project_dhash)
    seen_pixels, kept = set(), []
    for record, d, w, dm, wm in zip(valid, near, where, near_mirror, where_mirror, strict=True):
        distance, match = (int(d), int(w)) if d <= dm else (int(dm), int(wm))
        record['nearest_project_distance'] = distance
        record['nearest_project_path'] = project[match]['path']
        if record['file_sha256'] in project_file or record['pixel_sha256'] in project_pixel:
            record['status'] = 'excluded_exact_project_match'
        elif distance <= args.dhash_distance:
            record['status'] = 'excluded_near_project_match'
        elif record['pixel_sha256'] in seen_pixels:
            record['status'] = 'excluded_external_duplicate'
        else:
            record['status'] = 'kept'
            kept.append(record)
        seen_pixels.add(record['pixel_sha256'])
    for record in records:
        if 'error' in record:
            record['status'] = 'excluded_unreadable'
    # Compact the kept images into the pretraining cache, in manifest order.
    final = np.lib.format.open_memmap(cache / 'images.npy', mode='w+', dtype=np.uint8,
                                      shape=(len(kept), 3, 256, 256))
    for position, record in enumerate(kept):
        final[position] = images[record['index']]
        record['cache_index'] = position
    final.flush()
    del images, final
    (cache / 'images-all.npy').unlink()
    out.mkdir(parents=True)
    with (out / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        for r in records:
            writer.writerow({**r, 'archive': Path(r['archive']).name,
                             'dhash': f"{r['dhash']:016x}" if 'dhash' in r else '',
                             'mirror_dhash': f"{r['mirror_dhash']:016x}" if 'mirror_dhash' in r else '',
                             'cache_index': r.get('cache_index', '')})
    distances = [r['nearest_project_distance'] for r in valid]
    audit = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source': 'PLDD-UP: Potato Leaf Disease Dataset from Uttar Pradesh, India (Mendeley Data '
                  '3j4nfkvp2n, version 1, DOI 10.17632/3j4nfkvp2n.1), CC BY 4.0',
        'use': 'CNN pretraining only; never used for validation, testing or model selection on project data',
        'archives': [{'name': a.name, 'sha256': sha256(a), 'bytes': a.stat().st_size} for a in archives],
        'project_manifest_sha256': sha256(args.manifest), 'project_images_compared': len(project),
        'dhash_threshold': args.dhash_distance, 'mirrored_dhash_checked': True,
        'images_found': len(records),
        'status_counts': dict(Counter(r['status'] for r in records)),
        'kept_per_class': dict(Counter(r['label'] for r in kept)),
        'nearest_project_distance_histogram': {str(k): v for k, v in sorted(Counter(distances).items()) if k <= 12},
        'closest_pairs': sorted(({'external': f"{Path(r['archive']).name}:{r['member']}",
                                  'project': r['nearest_project_path'],
                                  'distance': r['nearest_project_distance']} for r in valid),
                                key=lambda p: p['distance'])[:25],
        'cache': {'path': str(cache / 'images.npy'), 'shape': [len(kept), 3, 256, 256],
                  'sha256': sha256(cache / 'images.npy')},
    }
    write_json(out / 'audit.json', audit)
    print(json.dumps({k: audit[k] for k in ('images_found', 'status_counts', 'kept_per_class')}, indent=2),
          flush=True)


def load_external(report):
    report = Path(report)
    audit = json.loads((report / 'audit.json').read_text(encoding='utf-8'))
    cache = Path(audit['cache']['path'])
    if sha256(cache) != audit['cache']['sha256']:
        raise ValueError('External image cache has changed')
    with (report / 'manifest.csv').open(newline='', encoding='utf-8') as stream:
        rows = [r for r in csv.DictReader(stream) if r['status'] == 'kept']
    rows.sort(key=lambda r: int(r['cache_index']))
    images = np.load(cache, mmap_mode='c')
    if images.shape[0] != len(rows):
        raise ValueError('External cache and manifest disagree')
    return rows, images, audit


def run_pretrain(args):
    import torch
    from . import cnn
    from .baseline import configure_torch, environment_report, select_device
    out, report = Path(args.out), Path(args.report)
    cnn.check_new_paths(out, report)
    configure_torch()
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = select_device(args.device)
    rows, images, audit = load_external(args.external)
    labels = np.array([PLDD_CLASSES.index(r['label']) for r in rows])
    # A small seeded, stratified hold-out monitors pretraining. It is external data only.
    rng = np.random.default_rng(args.seed)
    holdout = np.zeros(len(rows), dtype=bool)
    for c in range(len(PLDD_CLASSES)):
        members = np.flatnonzero(labels == c)
        holdout[rng.choice(members, size=max(1, int(round(len(members) * args.holdout))), replace=False)] = True
    if args.limit:
        keep = np.concatenate([np.flatnonzero((labels == c) & s)[:args.limit]
                               for c in range(len(PLDD_CLASSES)) for s in (~holdout, holdout)])
        mask = np.zeros(len(rows), dtype=bool)
        mask[keep] = True
    else:
        mask = np.ones(len(rows), dtype=bool)
    train_index = np.flatnonzero(mask & ~holdout)
    hold_index = np.flatnonzero(mask & holdout)
    train_images = torch.from_numpy(np.ascontiguousarray(images[train_index])) if args.limit else \
        _IndexedImages(images, train_index)
    hold_images = torch.from_numpy(np.ascontiguousarray(images[hold_index]))
    train_labels = torch.from_numpy(labels[train_index])
    hold_labels = torch.from_numpy(labels[hold_index])
    print(f'Pretraining on {len(train_index)} external images, monitoring {len(hold_index)} held out', flush=True)
    mean, std = cnn.channel_statistics(train_images)
    options = cnn.options_from_args(args)
    started = time.perf_counter()
    model, best, history, weights = cnn.train_model(
        train_images, train_labels, hold_images, hold_labels, device, mean=mean, std=std,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        dropout=cnn.DEFAULTS['dropout'], patience=args.patience, seed=args.seed,
        class_names=PLDD_CLASSES, **options)
    seconds = time.perf_counter() - started
    log_probs = cnn.predict(model, hold_images, mean, std, device, tta=options['tta'])
    predictions = [PLDD_CLASSES[i] for i in log_probs.argmax(1).tolist()]
    hold_rows = [{'path': f"{rows[i]['archive']}:{rows[i]['member']}", 'label': rows[i]['label']}
                 for i in hold_index]
    metadata = cnn.model_metadata(
        model=model, kind='custom_cnn_pretraining', variant=args.variant, options=options, args=args,
        mean=mean, std=std, best=best, history=history, weights=weights, training_seconds=seconds,
        environment=environment_report(), class_names=PLDD_CLASSES,
        extra={'training_data': {'source': audit['source'], 'external_audit': str(Path(args.external)),
                                 'cache_sha256': audit['cache']['sha256'],
                                 'training_images': len(train_index), 'holdout_images': len(hold_index)},
               'project_images_used': 0})
    metrics = cnn.save_run(out, report, model, metadata, hold_rows, predictions, history, PLDD_CLASSES)
    print(json.dumps({'saved_model': str(out), 'report': str(report), 'selected_epoch': best['epoch'],
                      'holdout_accuracy': metrics['accuracy'], 'holdout_macro_f1': metrics['macro_f1']},
                     indent=2), flush=True)


class _IndexedImages:
    """Index a memory-mapped image array through a subset of rows without copying it into RAM."""

    def __init__(self, images, index):
        self.images, self.index = images, index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        import torch
        if isinstance(item, slice):
            return torch.from_numpy(np.ascontiguousarray(self.images[self.index[item]]))
        return torch.from_numpy(np.array(self.images[self.index[int(item)]]))
