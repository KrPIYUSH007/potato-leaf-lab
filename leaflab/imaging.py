"""Lightweight image helpers (NumPy and Pillow only) shared by the CNN and external-data workers.

Kept free of PyTorch and scikit-learn so multiprocessing workers start quickly and use little memory.
"""
import hashlib
import io
import zipfile

import numpy as np
from PIL import Image, ImageOps

CACHE_SIZE = 256


def resize_array(image, size=CACHE_SIZE):
    """EXIF-correct, convert to RGB, resize shorter edge and center-crop to size x size (uint8 CHW)."""
    image = ImageOps.exif_transpose(image).convert('RGB')
    scale = size / min(image.size)
    target = (max(size, round(image.width * scale)), max(size, round(image.height * scale)))
    image = image.resize(target, Image.Resampling.BILINEAR)
    left, top = (image.width - size) // 2, (image.height - size) // 2
    image = image.crop((left, top, left + size, top + size))
    return np.asarray(image, dtype=np.uint8).transpose(2, 0, 1).copy()


def difference_hash(image):
    """Same 64-bit dHash as leaflab.prepare.difference_hash (checked by a test)."""
    values = np.asarray(image.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
    return int(''.join('1' if b else '0' for b in (values[:, 1:] > values[:, :-1]).flat), 2)


_OPEN = {}


def process_archive_image(item):
    """Worker: decode one zip member, hash it and return its cache array (or an error)."""
    archive, member, label = item
    if archive not in _OPEN:
        _OPEN[archive] = zipfile.ZipFile(archive)
    data = _OPEN[archive].read(member)
    try:
        with Image.open(io.BytesIO(data)) as original:
            image = ImageOps.exif_transpose(original).convert('RGB')
            image.load()
            if min(image.size) < 16:
                raise ValueError('Image is smaller than 16 pixels')
            pixels = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
            dhash = difference_hash(image)
            mirror = difference_hash(ImageOps.mirror(image))
            array = resize_array(image)
    except (OSError, ValueError) as exc:
        return {'archive': archive, 'member': member, 'label': label, 'error': str(exc)}
    return {'archive': archive, 'member': member, 'label': label,
            'file_sha256': hashlib.sha256(data).hexdigest(), 'pixel_sha256': pixels,
            'dhash': dhash, 'mirror_dhash': mirror, 'array': array}
