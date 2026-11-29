"""Reusable, checked image inference for the saved v1 and v5 model bundles."""
import io
import json
import threading
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageOps

from .baseline import PREPROCESSING, WEIGHTS, configure_torch, feature_extractor, select_device
from .download import CLASSES, sha256

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = {
    1: 'InceptionV3 + SVM',
    2: 'Balanced InceptionV3 + SVM',
    3: 'InceptionV3 + ResNet-50 ensemble',
    4: 'InceptionV3 + ResNet-50 + ConvNeXt-Tiny',
    5: 'ConvNeXt-Tiny + SVM',
}


def decode_image(content):
    source = io.BytesIO(content) if isinstance(content, bytes) else content
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def model_catalog(root=PROJECT_ROOT):
    catalog = []
    for version, name in MODEL_NAMES.items():
        path = Path(root) / 'runs' / f'baseline-v{version}'
        record = {'version': version, 'name': name, 'path': str(path),
                  'ready': False, 'status': 'Model files needed', 'metrics': {}, 'signature': ''}
        report = Path(root) / 'reports' / f'baseline-v{version}' / 'metrics.json'
        try:
            record['metrics'] = json.loads(report.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            pass
        try:
            metadata_path = path / 'metadata.json'
            metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
            schema = metadata.get('schema_version')
            if schema == 1:
                filenames = ['feature_extractor.pt', 'svm.joblib']
            elif schema == 5:
                filenames = list(metadata['artifact_sha256'])
                required = {'classifier.joblib', *[f'{name}.pt' for name in metadata['backbones']]}
                if not required <= set(filenames):
                    raise ValueError('Incomplete artifact manifest')
            else:
                record['status'] = 'Prediction integration needed'
                catalog.append(record)
                continue
            if not filenames or any(Path(name).name != name for name in filenames):
                raise ValueError('Invalid artifact filenames')
            stats = [(name, (path/name).stat().st_size, (path/name).stat().st_mtime_ns)
                     for name in filenames]
            record.update(ready=True, status='Ready to test',
                          signature=json.dumps([sha256(metadata_path), stats]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        catalog.append(record)
    return catalog


def validation_samples(root=PROJECT_ROOT):
    import csv
    manifest = Path(root) / 'reports' / 'data-v1' / 'manifest.csv'
    if not manifest.exists():
        return []
    with manifest.open(newline='', encoding='utf-8') as stream:
        return [row for row in csv.DictReader(stream)
                if row['split'] == 'val' and (Path(root)/'data/raw'/row['path']).is_file()]


class ImagePredictor:
    def __init__(self, model_path, requested_device='auto'):
        configure_torch()
        self.root = Path(model_path)
        self.metadata = json.loads((self.root/'metadata.json').read_text(encoding='utf-8'))
        self.version = self.metadata.get('schema_version')
        self.device = select_device(requested_device)
        self.lock = threading.RLock()
        if self.metadata.get('class_order') != list(CLASSES):
            raise ValueError('Unsupported class-label order')
        if self.version == 1:
            if self.metadata['preprocessing'] != PREPROCESSING:
                raise ValueError('Unsupported preprocessing configuration')
            hashes = {'feature_extractor.pt': self.metadata['feature_extractor_sha256'],
                      'svm.joblib': self.metadata['svm_sha256']}
        elif self.version == 5:
            hashes = self.metadata['artifact_sha256']
            required = {'classifier.joblib', *[f'{name}.pt' for name in self.metadata['backbones']]}
            if not required <= set(hashes):
                raise ValueError('Incomplete model artifact manifest')
        else:
            raise ValueError('This model version needs prediction integration')
        for filename, expected in hashes.items():
            if Path(filename).name != filename or sha256(self.root/filename) != expected:
                raise ValueError(f'Model artifact verification failed: {filename}')
        if self.version == 1:
            self.extractor = feature_extractor(self.device, self.root/'feature_extractor.pt')
            self.classifier = joblib.load(self.root/'svm.joblib')
        else:
            from . import v5
            self.extractors = {}
            for name, settings in self.metadata['backbones'].items():
                if (name not in v5.BACKBONES or settings['weights'] != str(v5.BACKBONES[name][1])
                        or settings['transform'] != str(v5.BACKBONES[name][1].transforms())):
                    raise ValueError('Unsupported feature-extractor configuration')
                self.extractors[name] = v5.build_extractor(name, self.root/f'{name}.pt').to(self.device)
            self.classifier = joblib.load(self.root/'classifier.joblib')

    def predict(self, image):
        image = ImageOps.exif_transpose(image).convert('RGB')
        with self.lock, torch.inference_mode():
            if self.version == 1:
                tensor = WEIGHTS.transforms()(image).unsqueeze(0).to(self.device)
                features = self.extractor(tensor).cpu().numpy()
                prediction = self.classifier.predict(features)
            else:
                from . import v5
                features = {}
                for name, extractor in self.extractors.items():
                    transform = v5.BACKBONES[name][1].transforms()
                    batch = torch.stack([transform(image), transform(ImageOps.mirror(image))])
                    features[name] = extractor(batch.to(self.device)).mean(0, keepdim=True).cpu().numpy()
                bundle = self.classifier
                if bundle['mode'] == 'single':
                    member = bundle['members'][0]
                    prediction = member['model'].predict(v5.fuse(features, member['representation']))
                else:
                    probability = v5.voted_probabilities(bundle['members'], features, bundle['weights'])
                    prediction = np.array(CLASSES)[probability.argmax(axis=1)]
                    if bundle['mode'] == 'cascade':
                        experts = [model.predict(v5.fuse(features, 'quad')) for model in bundle['experts']]
                        prediction = v5.apply_specialists(probability, experts, bundle['thresholds'])
            category = str(prediction[0])
            if category not in CLASSES:
                raise ValueError('Model returned an unknown category')
            return category
