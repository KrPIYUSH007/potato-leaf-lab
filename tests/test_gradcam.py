import threading
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from leaflab.cnn import LeafCNN, configure_torch
from leaflab.gradcam import explain


def test_gradcam_preserves_predictions_and_cleans_hooks():
    configure_torch()
    torch.manual_seed(42)
    model = LeafCNN(filters=(4, 8, 8, 8)).eval()
    ensemble = SimpleNamespace(device=torch.device('cpu'), lock=threading.RLock(),
                              models=[(model, {'preprocessing': {'mean': [.5]*3, 'std': [.25]*3},
                                               'evaluation': {'tta': True}})])
    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (280, 400, 3), dtype=np.uint8))
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.randn(1, 3, 224, 224)
    before = model(x).detach()
    result = explain(ensemble, image, 'fungi')
    assert result['heatmap'].shape == (224, 224)
    assert np.isfinite(result['heatmap']).all()
    assert 0 <= result['heatmap'].min() <= result['heatmap'].max() <= 1
    assert result['crop'].size == result['overlay'].size == (224, 224)
    assert not model.features._forward_hooks
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in weights.items())
    assert torch.equal(before, model(x).detach())
