"""Grad-CAM for the CNN ensemble's class probability, aligned across TTA views."""
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from . import cnn
from .imaging import resize_array
from .download import CLASSES


def explain(ensemble, image, category):
    if category not in CLASSES:
        raise ValueError('Unknown category')
    target = list(CLASSES).index(category)
    array = resize_array(image)
    # Match eval_transform: center crop 256 -> 224. Display that crop, not a
    # stretched heatmap on portions of the original the model never saw.
    cropped = cnn.eval_transform()(torch.from_numpy(array)).unsqueeze(0).to(ensemble.device)
    contributions = []
    with ensemble.lock, torch.enable_grad():
        for model, metadata in ensemble.models:
            model.eval()
            processing = metadata['preprocessing']
            batch = cnn.normalize(cropped, processing['mean'], processing['std'])
            flips = [None, 3, 2] if cnn.bundle_tta(metadata) else [None]
            views = []
            for axis in flips:
                captured = []
                handle = model.features.register_forward_hook(lambda module, args, output: captured.append(output))
                try:
                    x = (batch.flip(axis) if axis else batch).detach().requires_grad_(True)
                    score = model(x).softmax(1)[0, target] / (len(flips)*len(ensemble.models))
                    activation = captured[0]
                    gradient, = torch.autograd.grad(score, activation)
                    cam = (gradient.mean((2, 3), keepdim=True)*activation).sum(1, keepdim=True)
                    cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
                    if axis:
                        cam = cam.flip(axis)
                    views.append(cam.detach())
                finally:
                    handle.remove()
            contributions.append(torch.stack(views).sum(0))
    heat = torch.stack(contributions).sum(0).relu()[0, 0].cpu().numpy()
    peak = float(heat.max())
    heat = heat / peak if peak > 0 else np.zeros_like(heat)
    original = cropped[0].byte().cpu().numpy().transpose(1, 2, 0)
    # Low evidence remains close to the original; strong evidence becomes warm.
    color = np.stack([np.ones_like(heat), 1-heat, np.zeros_like(heat)], axis=-1)*255
    alpha = (.6*heat)[..., None]
    overlay = np.clip(original*(1-alpha)+color*alpha, 0, 255).astype(np.uint8)
    output = Image.fromarray(overlay)
    return {'crop': Image.fromarray(original), 'overlay': output, 'heatmap': heat,
            'category': category, 'has_signal': peak > 0, 'models': len(ensemble.models)}
