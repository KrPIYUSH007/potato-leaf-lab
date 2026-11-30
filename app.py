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
from leaflab.cloud import ensure_model, published_models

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
    if str(version) in published_models(PROJECT_ROOT):
        ensure_model(PROJECT_ROOT, version)
    return ImagePredictor(path, device)


catalog = model_catalog()
published = published_models(PROJECT_ROOT)
for model in catalog:
    if not model['ready'] and str(model['version']) in published:
        model.update(ready=True, status='Downloads on first use',
                     signature=json.dumps(published[str(model['version'])]['artifacts'], sort_keys=True))
by_version = {model['version']: model for model in catalog}
available = [model['version'] for model in catalog if model['ready']]
title, status = st.columns([4, 1], vertical_alignment='center')
with title:
    st.markdown('<div class="eyebrow">Potato Leaf Lab</div>', unsafe_allow_html=True)
    st.title('Test a leaf image')
    st.write('Upload a potato leaf photo or try a validation sample.')
with status:
    st.markdown(f'<span class="ready-pill">{len(available)} models available</span>', unsafe_allow_html=True)

test_tab, comparison_tab = st.tabs(['Test models', 'Compare versions'])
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
                    preview.error('This file could not be read as an image. Try another JPG, PNG or WebP.')
            else:
                preview.info('Choose a photo above to begin.')
    with result_column:
        with st.container(border=True):
            st.subheader('Choose your models')
            if published:
                st.caption('Saved models download on first use. The first prediction can take longer.')
            selected = st.multiselect('Models to test', available,
                                      default=[5] if 5 in available else available[-1:],
                                      format_func=lambda v: f'V{v} · {by_version[v]["name"]}',
                                      key='selected_models')
            with st.expander('Processing options'):
                device_options = ['Auto', 'CPU'] + (['GPU'] if torch.cuda.is_available() else [])
                device_label = st.selectbox('Processor', device_options, key='processor')
                st.caption('Auto uses the GPU when available.')
            device = {'Auto': 'auto', 'CPU': 'cpu', 'GPU': 'cuda'}[device_label]
            if not available:
                st.warning('No runnable model bundles were found. Add the saved model files to this project.')
            fingerprint = hashlib.sha256(image_bytes or b'').hexdigest()
            result_key = json.dumps([fingerprint, selected, device,
                                     [by_version[v]['signature'] for v in selected]])
            if st.session_state.get('result_key') != result_key:
                st.session_state.pop('predictions', None)
            if st.button('Analyse leaf', type='primary', width='stretch', key='analyse',
                         disabled=image is None or not selected):
                results, errors = [], []
                for version in selected:
                    entry = by_version[version]
                    with st.spinner(f'Running V{version}…'):
                        started = time.perf_counter()
                        try:
                            predictor = load_predictor(entry['path'], device, entry['signature'], version)
                            category = predictor.predict(image)
                            results.append({'model': f'V{version}', 'category': category,
                                            'seconds': time.perf_counter()-started})
                        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                            errors.append(f'V{version} could not run: {error}')
                st.session_state.update(predictions=results, prediction_errors=errors,
                                        result_key=result_key)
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
        missing = [f'V{entry["version"]}' for entry in catalog if not entry['ready']]
        if missing:
            st.caption(f'Model files or prediction integration are needed for {", ".join(missing)}.')

with comparison_tab:
    st.subheader('Five versions, one validation set')
    st.write('Recorded performance on 453 validation images. Final test evaluation is pending.')
    records = []
    for model in catalog:
        metrics = model['metrics']
        records.append({'Version': f'V{model["version"]}', 'Model': model['name'],
                        'Accuracy (%)': 100*metrics['accuracy'] if 'accuracy' in metrics else None,
                        'Macro-F1 (%)': 100*metrics['macro_f1'] if 'macro_f1' in metrics else None,
                        'Live testing': model['status'],
                        'Score source': model.get('score_source', 'Recorded validation')})
    st.dataframe(pd.DataFrame(records), hide_index=True, width='stretch',
                 column_config={'Accuracy (%)': st.column_config.NumberColumn(format='%.2f'),
                                'Macro-F1 (%)': st.column_config.NumberColumn(format='%.2f')})
    st.caption('Local rebuild scores are shown when their runnable bundles are available. '
               'Earlier teammate results are preserved in the project reports.')
