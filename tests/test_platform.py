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
