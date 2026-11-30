"""Fetch published inference artifacts, verifying hashes before model loading."""
import json
import os
import tempfile
import threading
from pathlib import Path
from urllib.request import Request, urlopen

from .download import sha256

_LOCK = threading.RLock()


def published_models(root):
    path = Path(root) / 'cloud-models.json'
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))['models']


def ensure_model(root, version):
    """Reuse local bundles; otherwise install the repository-pinned release bundle."""
    root = Path(root)
    target = root / 'runs' / f'baseline-v{version}'
    with _LOCK:
        if (target / 'metadata.json').is_file():
            metadata = json.loads((target / 'metadata.json').read_text(encoding='utf-8'))
            hashes = metadata.get('artifact_sha256') or {
                'feature_extractor.pt': metadata.get('feature_extractor_sha256'),
                'svm.joblib': metadata.get('svm_sha256'),
            }
            if hashes and all(Path(name).name == name and (target / name).is_file()
                              and sha256(target / name) == digest for name, digest in hashes.items()):
                return target
        entry = published_models(root).get(str(version))
        if not entry:
            raise ValueError(f'No published bundle for V{version}')
        target.mkdir(parents=True, exist_ok=True)
        cache = root / 'runs' / 'cloud-artifacts'
        cache.mkdir(parents=True, exist_ok=True)
        for name, artifact in entry['artifacts'].items():
            if Path(name).name != name:
                raise ValueError('Invalid artifact filename')
            expected = artifact['sha256']
            cached = cache / expected
            if not cached.is_file() or sha256(cached) != expected:
                fd, temporary = tempfile.mkstemp(dir=cache, suffix='.part')
                try:
                    request = Request(artifact['url'], headers={'User-Agent': 'PotatoLeafLab/1.0'})
                    with os.fdopen(fd, 'wb') as output, urlopen(request, timeout=120) as response:
                        while chunk := response.read(1024 * 1024):
                            output.write(chunk)
                    if sha256(temporary) != expected:
                        raise ValueError(f'Download verification failed: {name}')
                    os.replace(temporary, cached)
                finally:
                    Path(temporary).unlink(missing_ok=True)
            destination = target / name
            if destination.exists():
                destination.unlink()
            try:
                os.link(cached, destination)
            except OSError:
                import shutil
                shutil.copyfile(cached, destination)
        # Metadata is the completion marker; never expose an incomplete download.
        temporary_metadata = target / 'metadata.json.part'
        temporary_metadata.write_text(json.dumps(entry['metadata'], indent=2), encoding='utf-8')
        os.replace(temporary_metadata, target / 'metadata.json')
        return target
