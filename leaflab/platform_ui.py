"""Platform views and browser-session history; no images are persisted."""
import csv
import io
import json
from datetime import datetime, timezone

import pandas as pd
import streamlit as st


def remember_result(state, image_name, mode, results):
    """Record each completed analysis once; widget reruns do not add entries."""
    rows = state.setdefault('analysis_history', [])
    timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    for result in results:
        rows.append({'Time (UTC)': timestamp, 'Image': image_name, 'Mode': mode,
                     'Model': result.get('model', result.get('decided_by', 'CNN')),
                     'Prediction': result['category'], 'Status': result.get('status', 'Not assessed'),
                     'CNN confidence': result.get('cnn_confidence'),
                     'Time (s)': round(result['seconds'], 3)})
    state['analysis_history'] = rows[-200:]


def dashboard(root, available, smart_ready):
    st.subheader('Project dashboard')
    st.write('One workspace for checking potato leaves and explaining the research behind the results.')
    a, b, c, d = st.columns(4)
    a.metric('Leaf categories', '7')
    b.metric('Prepared images', '3,015')
    c.metric('SVM versions available', str(len(available)))
    d.metric('Smart check', 'Available' if smart_ready else 'Unavailable')
    left, right = st.columns([1.3, 1], gap='large')
    with left, st.container(border=True):
        st.subheader('Start with a leaf photo')
        st.write('1. Open **Check a leaf** and upload a clear potato leaf image.\n'
                 '2. Use **Smart check** for a guided answer, or compare individual models.\n'
                 '3. Review uncertainty and download your result. Find earlier checks in **Session history**.')
        st.caption('Use good light, keep the leaf in focus and avoid a distant view of the whole plant. '
                   'The app does not verify that a photo contains a potato leaf.')
    with right, st.container(border=True):
        st.subheader('How the platform decides')
        config = json.loads((root/'reports/fallback/config.json').read_text(encoding='utf-8')) if (root/'reports/fallback/config.json').is_file() else {'threshold': .7}
        st.write(f'Three custom CNN models vote together. When their confidence is below {config["threshold"]:.0%}, '
                 'V5 provides a second opinion. Low-confidence cases are flagged for checking.')
        st.caption('Confidence is a model score, not a guarantee that the diagnosis is correct.')
    st.subheader('Measured performance')
    for label, relative in [('Custom CNN ensemble · final test', 'reports/cnn-final-test/metrics.json'),
                            ('V5 · final test', 'reports/v5-final-test/metrics.json'),
                            ('Smart check · historical 50% threshold', 'reports/fallback/test_metrics.json')]:
        try:
            metric = json.loads((root/relative).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        with st.container(border=True):
            title, accuracy, f1 = st.columns([2, 1, 1])
            title.write(label)
            accuracy.metric('Accuracy', f'{metric["accuracy"]:.2%}')
            f1.metric('Macro-F1', f'{metric["macro_f1"]:.2%}')
    st.caption('450 test images. Smart check results shown used the old 50% threshold; the current 70% rule has not been evaluated. Smart check was designed after the individual test results were known; '
               'its score needs confirmation on new images. The CNN–V5 accuracy gap is not statistically conclusive.')


def history():
    st.subheader('Session history')
    st.caption('Only this browser session. Photos are not saved to a history database. '
               'The latest 200 prediction rows are retained; a new session can clear them.')
    rows = st.session_state.get('analysis_history', [])
    if not rows:
        st.info('No completed checks yet. Analyse a leaf to add a result here.')
        return
    st.dataframe(pd.DataFrame(list(reversed(rows))), hide_index=True, width='stretch')
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    st.download_button('Export session history', output.getvalue(), 'leaf_session_history.csv', 'text/csv')
    if st.button('Clear session history'):
        st.session_state['analysis_history'] = []
        st.rerun()


def guide():
    st.subheader('Understand your result')
    st.write('The model assigns one of seven dataset categories. These are broad labels, '
             'not laboratory confirmation of a particular disease.')
    descriptions = {
        'Bacteria': 'A category for leaves labeled with bacterial symptoms.',
        'Fungi': 'A broad fungal-symptom category; it can be confused with pest damage.',
        'Healthy': 'The image resembles healthy examples. This does not rule out hidden disease.',
        'Nematode': 'Root-related damage can resemble other stresses in a leaf image. Confirm using roots or expert assessment.',
        'Pest': 'The leaf resembles examples labeled with pest damage.',
        'Phytophthora': 'A separate dataset category for Phytophthora-related symptoms.',
        'Virus': 'The leaf resembles examples labeled with viral symptoms.',
    }
    for name, description in descriptions.items():
        with st.expander(name):
            st.write(description)
    st.subheader('What do the numbers mean?')
    st.write('**Accuracy:** the fraction of images assigned the correct label. '
             '**Macro-F1:** a score that gives each category equal importance, including categories with few images. '
             '**Validation:** images used to choose settings. **Test:** held-out images used to evaluate the locked model.')
    st.info('For an uncertain result, take another clear photo and have the plant checked. '
            'Treatment decisions need a confirmed diagnosis.')
    st.caption('Research prototype · built from the Mendeley potato leaf dataset and PLDD-UP pretraining. '
               'Research details and attribution are in the project documentation.')
