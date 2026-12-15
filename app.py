"""Local Streamlit interface for testing the project's saved leaf classifiers."""
import csv
import hashlib
import io
import json
import time

import pandas as pd
import streamlit as st
import torch
from PIL import UnidentifiedImageError

from leaflab.inference import (PROJECT_ROOT, ImagePredictor, decode_image,
                               model_catalog, validation_reference, validation_samples)
from leaflab.cloud import ensure_cnn_model, ensure_model, published_cnn_models, published_models
from leaflab.fallback import NEMATODE_ADVICE, CNNEnsemble, decide, load_config, nematode_alert
from leaflab.platform_ui import dashboard, guide, history, remember_result
from leaflab.resources import MODEL_LOCK, TransientPredictor

st.set_page_config(page_title='Potato Leaf Lab', page_icon='🌿', layout='wide')
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;500;600;700&display=swap');
html, body, [data-testid="stApp"] {font-family:'Source Sans 3',sans-serif;}
.block-container {max-width:1220px;padding-top:2.5rem;padding-bottom:2rem;}
h1 {letter-spacing:-0.045em;font-weight:700!important;}
h2,h3 {letter-spacing:-0.025em;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px;}
[data-testid="stFileUploader"] {border-radius:12px;}
.eyebrow {font-size:.8rem;font-weight:700;color:#51715c;letter-spacing:.12em;text-transform:uppercase;}
.result-label {font-size:.85rem;color:#637267;margin-bottom:.1rem;}
.result-category {font-size:2rem;font-weight:700;color:#224b35;letter-spacing:-.03em;}
.ready-pill {display:inline-block;background:#e3efdf;border:1px solid #cfdfc9;color:#34583d;
padding:.35rem .8rem;border-radius:999px;font-size:.9rem;}
</style>''', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False, max_entries=1)
def load_predictor(path, device, signature, version):
    def create():
        if str(version) in published_models(PROJECT_ROOT):
            ensure_model(PROJECT_ROOT, version)
        return ImagePredictor(path, device)
    return TransientPredictor(create)



@st.cache_resource(show_spinner=False, max_entries=1)
def load_cnn_ensemble(relative_paths, device, signature):
    with MODEL_LOCK:
        for path in relative_paths:
            ensure_cnn_model(PROJECT_ROOT, path)
        return CNNEnsemble([str(PROJECT_ROOT/path) for path in relative_paths], device)


def cnn_signature(relative_paths):
    published = published_cnn_models(PROJECT_ROOT)
    return json.dumps([published[path]['artifacts'] if path in published
                       else (PROJECT_ROOT/path/'metadata.json').read_text(encoding='utf-8')
                       for path in relative_paths], sort_keys=True)


STATUS_TEXT = {
    'confident': ('success', 'Confident result: the CNN is {confidence:.0%} sure.'),
    'agreed': ('warning', 'Please double-check: the CNN was only {confidence:.0%} sure. '
                          'V5 gave the same answer, but low-confidence photos are often hard cases.'),
    'uncertain': ('error', 'Uncertain: the models disagree. The CNN says {cnn} ({confidence:.0%} sure) and '
                           'V5 says {v5}. Showing {decided_by}\'s answer, the more reliable model for that '
                           'category on validation. Please have this leaf checked.'),
}


def render_cnn_explanation(image, category, device, config, key):
    st.markdown('**Explain the CNN prediction**')
    st.caption(f'Grad-CAM for CNN category: {category.title()}. This explains the CNN only, '
               'including when Smart check displays a different V5 answer.')
    if st.button('Explain CNN prediction', key=f'gradcam_{key}'):
        try:
            from leaflab.gradcam import explain
            paths = tuple(config['cnn_models'])
            with st.spinner('Calculating Grad-CAM across the CNN ensemble and image views…'):
                ensemble = load_cnn_ensemble(paths, device, cnn_signature(paths))
                explanation = explain(ensemble, image, category)
            left, right = st.columns(2)
            left.image(explanation['crop'], caption='Exact crop analyzed by the CNN', width='stretch')
            right.image(explanation['overlay'], caption=f'Grad-CAM · {category.title()}', width='stretch')
            if not explanation['has_signal']:
                st.info('No positive Grad-CAM signal was found for this category.')
            st.caption('Warm regions contributed to the selected CNN category. Maps combine all three '
                       'models and align their original/horizontal/vertical views. Heatmap intensity '
                       'is relative, not probability or confirmed disease location. Background patterns '
                       'may influence the model. The full uploaded photo is cropped before prediction.')
            output = io.BytesIO()
            explanation['overlay'].save(output, format='PNG')
            st.download_button('Download Grad-CAM', output.getvalue(), f'cnn_{category}_gradcam.png',
                               'image/png', key=f'gradcam_download_{key}')
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            st.error(f'Explanation could not run: {error}')


def render_smart_check(image, image_name, sample_label, device, config, v5_entry):
    st.caption(f'The custom CNN answers when it is at least {config["threshold"]:.0%} sure. '
               'Otherwise V5 gives a second opinion and the result is flagged for checking.')
    paths = tuple(config['cnn_models'])
    signature = cnn_signature(paths)
    fingerprint = hashlib.sha256(image_bytes or b'').hexdigest()
    smart_key = json.dumps([fingerprint, device, signature, v5_entry['signature'], config['threshold']])
    if st.session_state.get('smart_key') != smart_key:
        st.session_state.pop('smart_result', None)
    if st.button('Analyse leaf', type='primary', width='stretch', key='analyse_smart', disabled=image is None):
        started = time.perf_counter()
        try:
            with st.spinner('Running the CNN (downloads about 14 MB on first use)…'):
                probabilities = load_cnn_ensemble(paths, device, signature).probabilities(image)

            def second_opinion():
                with st.spinner('CNN unsure: asking V5…'):
                    predictor = load_predictor(v5_entry['path'], device, v5_entry['signature'], 5)
                    return predictor.predict(image)

            decision = decide(probabilities, second_opinion, config)
            decision.update(probabilities=probabilities, seconds=time.perf_counter()-started)
            st.session_state.update(smart_result=decision, smart_error=None, smart_key=smart_key)
            remember_result(st.session_state, image_name, 'Smart check', [decision])
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            st.session_state.update(smart_result=None, smart_error=f'Smart check could not run: {error}',
                                    smart_key=smart_key)
    if st.session_state.get('smart_key') != smart_key:
        return
    if st.session_state.get('smart_error'):
        st.error(st.session_state['smart_error'])
    result = st.session_state.get('smart_result')
    if not result:
        return
    st.divider()
    st.markdown('<div class="result-label">Predicted category</div>'
                f'<div class="result-category">{result["category"].title()}</div>', unsafe_allow_html=True)
    kind, template = STATUS_TEXT[result['status']]
    getattr(st, kind)(template.format(confidence=result['cnn_confidence'], cnn=result['cnn_category'].title(),
                                      v5=(result['v5_category'] or '').title(), decided_by=result['decided_by']))
    alert = nematode_alert(result)
    if alert:
        st.info(alert, icon='🪱')
    if sample_label:
        if result['category'] == sample_label:
            st.caption(f'Correct for this validation sample (dataset label: {sample_label.title()}).')
        else:
            st.caption(f'Incorrect for this validation sample. Dataset label: {sample_label.title()}.')
    top = sorted(result['probabilities'].items(), key=lambda item: -item[1])[:3]
    st.markdown('**CNN confidence by category (top 3)**')
    st.dataframe(pd.DataFrame([{'Category': c.title(), 'Probability': 100*p} for c, p in top]),
                 hide_index=True, width='stretch',
                 column_config={'Probability': st.column_config.ProgressColumn(
                     format='%.1f%%', min_value=0, max_value=100)})
    st.caption(f'Decided by {result["decided_by"]} · V5 consulted: '
               f'{"yes" if result["v5_category"] else "no"} · '
               f'Processing time {result["seconds"]:.2f} s (includes model loading when needed)')
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['image', 'final_category', 'status', 'decided_by', 'cnn_category', 'cnn_confidence',
                     'v5_category', 'threshold', 'dataset_label', 'matches_dataset_label'])
    writer.writerow([image_name, result['category'], result['status'], result['decided_by'],
                     result['cnn_category'], f'{result["cnn_confidence"]:.4f}', result['v5_category'] or '',
                     result['threshold'], sample_label or '',
                     result['category'] == sample_label if sample_label else ''])
    st.download_button('Download result', output.getvalue(), 'leaf_smart_check.csv', mime='text/csv',
                       key='download_smart')
    render_cnn_explanation(image, result['cnn_category'], device, config, 'smart')


catalog = model_catalog()
published = published_models(PROJECT_ROOT)
for model in catalog:
    if not model['ready'] and str(model['version']) in published:
        model.update(ready=True, status='Downloads on first use',
                     signature=json.dumps(published[str(model['version'])]['artifacts'], sort_keys=True))
by_version = {model['version']: model for model in catalog}
available = [model['version'] for model in catalog if model['ready']]
fallback_config = load_config(PROJECT_ROOT)
cnn_ready = bool(fallback_config and all(
    path in published_cnn_models(PROJECT_ROOT)
    or ((PROJECT_ROOT/path/'metadata.json').is_file() and (PROJECT_ROOT/path/'model.pt').is_file())
    for path in fallback_config['cnn_models']))
smart_ready = cnn_ready and 5 in available
comparison_models = dict(by_version)
if cnn_ready:
    try:
        cnn_metrics = json.loads((PROJECT_ROOT/'reports/cnn-final-ensemble-val/metrics.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        cnn_metrics = {}
    comparison_models['cnn'] = {
        'name': 'Three-model CNN ensemble', 'ready': True,
        'signature': cnn_signature(tuple(fallback_config['cnn_models'])),
        'metrics': cnn_metrics, 'status': 'Ready / downloads on first use',
        'score_source': 'Recorded CNN validation'}
comparison_options = available + (['cnn'] if cnn_ready else [])


def comparison_label(version):
    return 'Custom CNN' if version == 'cnn' else f'V{version}'
title, status = st.columns([4, 1], vertical_alignment='center')
with title:
    st.markdown('<div class="eyebrow">Potato Leaf Lab</div>', unsafe_allow_html=True)
    st.title('Your potato leaf workspace')
    st.write('Check a leaf, review your results and explore the models behind them.')
with status:
    st.markdown(f'<span class="ready-pill">{len(comparison_options)} models available</span>', unsafe_allow_html=True)

dashboard_tab, test_tab, comparison_tab, history_tab, guide_tab = st.tabs(
    ['Overview', 'Check a leaf', 'Model lab', 'Session history', 'Leaf guide'])
with dashboard_tab:
    dashboard(PROJECT_ROOT, available, smart_ready)
with test_tab:
    image_column, result_column = st.columns([1.1, 1], gap='large')
    image_bytes, image_name, sample_label = None, '', None
    with image_column:
        with st.container(border=True):
            st.subheader('Your leaf photo')
            uploaded = st.file_uploader('Upload image', type=['jpg', 'jpeg', 'png', 'webp'],
                                        label_visibility='collapsed', key='uploaded_image')
            preview = st.container()
            samples = validation_samples()
            if samples:
                with st.expander('Try a validation sample'):
                    categories = sorted({row['label'] for row in samples})
                    category = st.selectbox('Category', categories,
                                            format_func=str.title, key='sample_category')
                    examples = [row for row in samples if row['label'] == category]
                    selected_sample = st.selectbox('Example', [row['path'] for row in examples],
                                                   format_func=lambda path: path.split('/')[-1],
                                                   key='sample_path')
                    if st.button('Use selected sample', key='use_sample'):
                        path = PROJECT_ROOT/'data/raw'/selected_sample
                        st.session_state['sample_image'] = {
                            'bytes': path.read_bytes(), 'name': path.name, 'label': category}
                    if uploaded is not None:
                        st.caption('Clear the uploaded photo to switch to a sample.')
            if uploaded is not None:
                image_bytes, image_name = uploaded.getvalue(), uploaded.name
            elif 'sample_image' in st.session_state:
                sample = st.session_state['sample_image']
                image_bytes, image_name, sample_label = sample['bytes'], sample['name'], sample['label']
            image = None
            if image_bytes:
                try:
                    image = decode_image(image_bytes)
                    reference = validation_reference(image_bytes)
                    if reference:
                        sample_label = reference['label']
                    preview.image(image, caption=image_name, width='stretch')
                    if sample_label:
                        preview.caption(f'Validation sample · Dataset label: {sample_label.title()}')
                except (OSError, ValueError, UnidentifiedImageError):
                    preview.error('Could not open this image. Use a JPG, PNG or WebP under 20 MB and 20 megapixels.')
            else:
                preview.info('Choose a photo above to begin.')
    with result_column:
        with st.container(border=True):
            st.subheader('Analyse your leaf')
            modes = (['Smart check'] if smart_ready else []) + ['Compare models']
            mode = st.radio('Mode', modes, horizontal=True, key='mode', label_visibility='collapsed')
            with st.expander('Processing options'):
                device_options = ['Auto', 'CPU'] + (['GPU'] if torch.cuda.is_available() else [])
                device_label = st.selectbox('Processor', device_options, key='processor')
                st.caption('Auto uses the GPU when available.')
            device = {'Auto': 'auto', 'CPU': 'cpu', 'GPU': 'cuda'}[device_label]
            if mode == 'Smart check':
                render_smart_check(image, image_name, sample_label, device, fallback_config, by_version[5])
            else:
                if published:
                    st.caption('Saved models download on first use. The first prediction can take longer.')
                selected = st.multiselect('Models to test', comparison_options,
                                          default=[5] if 5 in available else available[-1:],
                                          format_func=lambda v: f'{comparison_label(v)} · {comparison_models[v]["name"]}',
                                          key='selected_models')
                if not available:
                    st.warning('No runnable model bundles were found. Add the saved model files to this project.')
                fingerprint = hashlib.sha256(image_bytes or b'').hexdigest()
                result_key = json.dumps([fingerprint, selected, device,
                                         [comparison_models[v]['signature'] for v in selected]])
                if st.session_state.get('result_key') != result_key:
                    st.session_state.pop('predictions', None)
                if st.button('Analyse leaf', type='primary', width='stretch', key='analyse',
                             disabled=image is None or not selected):
                    results, errors = [], []
                    for version in selected:
                        entry = comparison_models[version]
                        label = comparison_label(version)
                        with st.spinner(f'Running {label}…'):
                            started = time.perf_counter()
                            try:
                                if version == 'cnn':
                                    probabilities = load_cnn_ensemble(tuple(fallback_config['cnn_models']), device,
                                                                      entry['signature']).probabilities(image)
                                    category = max(probabilities, key=probabilities.get)
                                else:
                                    predictor = load_predictor(entry['path'], device, entry['signature'], version)
                                    category = predictor.predict(image)
                                results.append({'model': label, 'category': category,
                                                'seconds': time.perf_counter()-started})
                            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                                errors.append(f'{label} could not run: {error}')
                    st.session_state.update(predictions=results, prediction_errors=errors,
                                            result_key=result_key)
                    if results:
                        remember_result(st.session_state, image_name, 'Compare models', results)
                for error in st.session_state.get('prediction_errors', []) if st.session_state.get('result_key') == result_key else []:
                    st.error(error)
                results = st.session_state.get('predictions', [])
                if len(results) > 2:
                    st.divider()
                    st.subheader('Predictions')
                    comparison = []
                    for row in results:
                        item = {'Model': row['model'], 'Prediction': row['category'].title(),
                                'Time (s)': row['seconds']}
                        if sample_label:
                            item['Dataset check'] = 'Correct' if row['category'] == sample_label else 'Incorrect'
                        comparison.append(item)
                    if sample_label:
                        st.write(f'Dataset label for this validation photo: **{sample_label.title()}**')
                    st.dataframe(pd.DataFrame(comparison),
                                 hide_index=True, width='stretch',
                                 column_config={'Time (s)': st.column_config.NumberColumn(format='%.2f')})
                else:
                    for result in results:
                        st.divider()
                        st.markdown(f'**{result["model"]} prediction**')
                        st.markdown('<div class="result-label">Predicted category</div>'
                                    f'<div class="result-category">{result["category"].title()}</div>',
                                    unsafe_allow_html=True)
                        st.caption(f'Processing time · {result["seconds"]:.2f} seconds')
                        if sample_label:
                            if result['category'] == sample_label:
                                st.success('Correct for this validation sample')
                            else:
                                st.warning(f'Incorrect for this validation sample. Dataset label: {sample_label.title()}.')
                nematode_models = [row['model'] for row in results if row['category'] == 'nematode']
                if nematode_models:
                    st.info(f'{", ".join(nematode_models)} predicted nematode. ' + NEMATODE_ADVICE, icon='🪱')
                if results:
                    st.caption('Processing time includes model loading when needed.')
                    output = io.StringIO()
                    writer = csv.writer(output)
                    writer.writerow(['image', 'model', 'predicted_category', 'processing_seconds',
                                     'dataset_label', 'matches_dataset_label'])
                    writer.writerows([image_name, row['model'], row['category'], f'{row["seconds"]:.4f}',
                                      sample_label or '', row['category'] == sample_label if sample_label else '']
                                     for row in results)
                    st.download_button('Download predictions', output.getvalue(), 'leaf_predictions.csv',
                                       mime='text/csv', key='download_predictions')
                    cnn_result = next((row for row in results if row['model'] == 'Custom CNN'), None)
                    if cnn_result:
                        render_cnn_explanation(image, cnn_result['category'], device, fallback_config, 'compare')
        missing = [f'V{entry["version"]}' for entry in catalog if not entry['ready']]
        if missing:
            st.caption(f'Model files or prediction integration are needed for {", ".join(missing)}.')

with comparison_tab:
    st.subheader('SVM versions and custom CNN · one validation set')
    st.write('Recorded performance on 453 validation images. Validation scores are optimistic because '
             'settings were chosen on them; see the final test results below.')
    records = []
    for version, model in comparison_models.items():
        metrics = model['metrics']
        records.append({'Version': comparison_label(version), 'Model': model['name'],
                        'Accuracy (%)': 100*metrics['accuracy'] if 'accuracy' in metrics else None,
                        'Macro-F1 (%)': 100*metrics['macro_f1'] if 'macro_f1' in metrics else None,
                        'Live testing': model['status'],
                        'Score source': model.get('score_source', 'Recorded validation')})
    st.dataframe(pd.DataFrame(records), hide_index=True, width='stretch',
                 column_config={'Accuracy (%)': st.column_config.NumberColumn(format='%.2f'),
                                'Macro-F1 (%)': st.column_config.NumberColumn(format='%.2f')})
    st.caption('Local rebuild scores are shown when their runnable bundles are available. '
               'Earlier teammate results are preserved in the project reports.')

    st.subheader('Category reliability · validation precision')
    st.write('Among the validation photos a model predicted as a category, what percentage '
             'actually belonged to that category? For example, CNN Pest precision of 82.95% '
             'means 82.95% of its Pest predictions were correct. All models use the same '
             '453-image validation set.')
    precision_rows = []
    for category in ['bacteria', 'fungi', 'healthy', 'nematode', 'pest', 'phytophthora', 'virus']:
        row = {'Predicted category': category.title()}
        for version, model in comparison_models.items():
            value = model['metrics'].get('classification_report', {}).get(category, {}).get('precision')
            row[comparison_label(version)] = 100*value if value is not None else None
        precision_rows.append(row)
    precision_table = pd.DataFrame(precision_rows)
    st.dataframe(precision_table, hide_index=True, width='stretch',
                 column_config={comparison_label(v): st.column_config.NumberColumn(format='%.2f%%')
                                for v in comparison_models})
    st.download_button('Download category precision', precision_table.to_csv(index=False),
                       'validation_category_precision_percent.csv', 'text/csv', key='download_precision')
    st.caption('Percentages are historical validation precision, not confidence for a new photo '
               'or final test accuracy. Missing report values are left blank.')
    st.info('Smart check uses only the Custom CNN and V5 values. Below 50% CNN confidence, '
            'if they disagree, it compares each model’s precision for the category that model '
            'predicted. The higher value wins; the answer is still marked uncertain. '
            'For example: CNN Pest 82.95% versus V5 Virus 90.48% → show Virus. '
            'An exact tie keeps the CNN answer.')
    st.caption('Small-sample caution: V1’s 100% Nematode precision came from only two '
               'Nematode predictions, both correct. It detected only 2 of the 9 actual '
               'Nematode validation images, so that 100% does not mean it is best at detecting Nematode.')

    st.subheader('Final test results')
    st.write('CNN and V5 were evaluated on 450 held-out images after locking each model. '
             'Smart check is a later combined-system estimate.')
    test_rows = []
    for label, report in [('Smart check (CNN + V5 fallback)', 'reports/fallback/test_metrics.json'),
                          ('Custom CNN, three-model ensemble', 'reports/cnn-final-test/metrics.json'),
                          ('V5 · ConvNeXt-Tiny + SVM', 'reports/v5-final-test/metrics.json')]:
        try:
            metrics = json.loads((PROJECT_ROOT/report).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        test_rows.append({'Model': label, 'Accuracy (%)': 100*metrics['accuracy'],
                          'Macro-F1 (%)': 100*metrics['macro_f1'],
                          'Correct': f'{round(metrics["accuracy"]*metrics["images"])}/{metrics["images"]}'})
    if test_rows:
        st.dataframe(pd.DataFrame(test_rows), hide_index=True, width='stretch',
                     column_config={'Accuracy (%)': st.column_config.NumberColumn(format='%.2f'),
                                    'Macro-F1 (%)': st.column_config.NumberColumn(format='%.2f')})
        st.caption('The Smart check settings were chosen on validation data only, but its test score was measured '
                   "after both models' test scores were known, so treat it as an estimate. "
                   'V1–V4 were not evaluated on test.')

with history_tab:
    history()

with guide_tab:
    guide()
