"""Session isolation and history retention for the platform."""
from leaflab.platform_ui import remember_result


def test_history_retains_latest_rows_without_sharing_sessions():
    first, second = {}, {}
    for i in range(205):
        remember_result(first, f'leaf-{i}.jpg', 'Compare models',
                        [{'model': 'V5', 'category': 'healthy', 'seconds': .125}])
    remember_result(second, 'other.jpg', 'Smart check',
                    [{'category': 'fungi', 'seconds': .5, 'status': 'uncertain',
                      'decided_by': 'V5', 'cnn_confidence': .4}])
    assert len(first['analysis_history']) == 200
    assert first['analysis_history'][0]['Image'] == 'leaf-5.jpg'
    assert len(second['analysis_history']) == 1
    assert second['analysis_history'][0]['Status'] == 'uncertain'
    assert second['analysis_history'][0]['CNN confidence'] == .4


def test_custom_cnn_can_be_compared_with_all_five_versions(monkeypatch):
    import io
    from pathlib import Path
    from PIL import Image
    from streamlit.testing.v1 import AppTest
    from leaflab import cloud, fallback, inference

    class FakeCNN:
        def __init__(self, *args):
            pass

        def probabilities(self, image):
            return {'healthy': .8, 'fungi': .2}

    class FakeSVM:
        def __init__(self, *args):
            pass

        def predict(self, image):
            return 'fungi'

    monkeypatch.setattr(fallback, 'CNNEnsemble', FakeCNN)
    monkeypatch.setattr(inference, 'ImagePredictor', FakeSVM)
    monkeypatch.setattr(cloud, 'ensure_cnn_model', lambda *args: None)
    monkeypatch.setattr(cloud, 'ensure_model', lambda *args: None)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'), default_timeout=60).run()
    image = io.BytesIO()
    Image.new('RGB', (32, 32), 'green').save(image, format='PNG')
    app.session_state['sample_image'] = {'bytes': image.getvalue(), 'name': 'leaf.png', 'label': None}
    app.radio(key='mode').set_value('Compare models').run()
    assert len(app.multiselect(key='selected_models').options) == 6
    app.multiselect(key='selected_models').set_value([1, 2, 3, 4, 5, 'cnn']).run()
    app.button(key='analyse').click().run()
    assert not app.exception
    results = app.session_state['predictions']
    assert len(results) == 6
    assert results[-1]['model'] == 'Custom CNN'
    assert results[-1]['category'] == 'healthy'
    assert app.session_state['analysis_history'][-1]['Model'] == 'Custom CNN'
