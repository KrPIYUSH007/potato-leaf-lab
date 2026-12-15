import gc
import weakref

import pytest

from leaflab.resources import TransientPredictor


@pytest.mark.parametrize('fails', [False, True])
def test_transient_model_is_released_after_request(fails):
    references = []

    class Model:
        def __init__(self):
            references.append(weakref.ref(self))

        def predict(self, image):
            if fails:
                raise ValueError('prediction failed')
            return 'healthy'

    handle = TransientPredictor(Model)
    if fails:
        with pytest.raises(ValueError):
            handle.predict(None)
    else:
        assert handle.predict(None) == 'healthy'
        assert handle.predict(None) == 'healthy'
        assert len(references) == 2
    gc.collect()
    assert all(reference() is None for reference in references)


def test_multibackbone_prediction_loads_one_network_at_a_time(monkeypatch, tmp_path):
    import json
    import torch
    from PIL import Image
    from leaflab import inference, v5
    from leaflab.download import CLASSES
    from leaflab.rebuild import BUNDLE_FORMAT

    settings = {name: {'weights': str(v5.BACKBONES[name][1]),
                       'transform': str(v5.BACKBONES[name][1].transforms())}
                for name in ('inception', 'resnet50', 'convnext')}
    artifacts = {name: 'verified' for name in ['classifier.joblib', *[f'{n}.pt' for n in settings]]}
    (tmp_path/'metadata.json').write_text(json.dumps({
        'schema_version': 4, 'bundle_format': BUNDLE_FORMAT, 'class_order': list(CLASSES),
        'artifact_sha256': artifacts, 'backbones': settings}))
    monkeypatch.setattr(inference, 'sha256', lambda path: 'verified')
    monkeypatch.setattr(inference.joblib, 'load', lambda path: {})
    monkeypatch.setattr(inference, 'predict_features', lambda bundle, features: ['healthy'])
    alive = []

    class Extractor:
        def to(self, device):
            return self

        def __call__(self, batch):
            assert len(batch) == 1
            return torch.ones((1, 4))

    def build(*args):
        assert all(ref() is None for ref in alive)
        model = Extractor()
        alive.append(weakref.ref(model))
        return model

    monkeypatch.setattr(v5, 'build_extractor', build)
    predictor = inference.ImagePredictor(tmp_path, 'cpu')
    assert not alive  # Loading metadata/classifier must not load networks.
    assert predictor.predict(Image.new('RGB', (256, 256))) == 'healthy'
    assert len(alive) == 3 and all(ref() is None for ref in alive)
