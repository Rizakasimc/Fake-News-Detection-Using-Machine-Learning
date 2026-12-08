import os
import re
import difflib
import html
import joblib
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import shap
from xgboost import XGBClassifier

st.set_page_config(page_title='Fake News Detection', page_icon='📰', layout='wide', initial_sidebar_state='expanded')

st.markdown('''<style>
.stApp {background:#fff;} .block-container {max-width:1000px;padding-top:2rem;padding-bottom:2rem;}
h1 {color:#1e3a5f;text-align:center;font-weight:750;} h2,h3 {color:#1e293b;}
.subtitle{text-align:center;color:#64748b;margin-bottom:28px;}
section[data-testid="stSidebar"]{background:#f1f5f9;border-right:1px solid #e2e8f0;}
.side-card{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:13px;margin:8px 0;color:#334155;font-size:14px;}
.result{padding:24px;border-radius:12px;text-align:center;margin:15px 0;}
.result h2{font-size:28px;font-weight:800;margin:6px 0 12px;}
.fake{background:#fee2e2;border:1px solid #fecaca;color:#991b1b;} .fake h2{color:#991b1b;}
.real{background:#dcfce7;border:1px solid #bbf7d0;color:#166534;} .real h2{color:#166534;}
.stButton>button[kind="primary"]{background:#2563eb;color:white;border-radius:9px;min-height:48px;font-weight:700;}
</style>''', unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'model_files')

@st.cache_resource
def load_artifacts():
    model_path = os.path.join(MODEL_DIR, 'xgboost_model.json')
    vectorizer_path = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
    for path in (model_path, vectorizer_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f'Missing required file: {path}')
    model = XGBClassifier()
    model.load_model(model_path)
    vectorizer = joblib.load(vectorizer_path)
    if not hasattr(vectorizer, 'transform') or not hasattr(vectorizer, 'get_feature_names_out'):
        raise TypeError('The saved vectorizer is not a fitted TF-IDF vectorizer.')
    feature_names = vectorizer.get_feature_names_out()
    expected = model.get_booster().num_features()
    if expected != len(feature_names):
        raise ValueError(f'Model expects {expected} features, but vectorizer has {len(feature_names)}.')
    return model, vectorizer, feature_names

try:
    model, vectorizer, feature_names = load_artifacts()
except Exception as error:
    st.error('Could not load the model/vectorizer. Place both files inside the model_files folder.')
    st.exception(error)
    st.stop()

# IMPORTANT: These must be the labels used in the original training notebook.
# Change these ONLY after checking the dataset label encoding.
CLASS_NAMES = {0: 'FAKE NEWS', 1: 'REAL NEWS'}

# IMPORTANT: This preprocessing must be IDENTICAL to the training notebook.
# The default is conservative: TF-IDF handles lowercasing and tokenization if configured.
# If the notebook trained on pre-cleaned text, replace this function with its exact cleaning function.
def preprocess_text(text):
    text = str(text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# Examples are demonstrations of dataset labels, not independently verified facts.
SAMPLE_ARTICLES = {
    'Paste my own article': '',
    'Real News Sample': (
        'WASHINGTON (Reuters) - U.S. Republican presidential candidate Donald Trump '
        'on Monday rejected criticism from his own party over his allegations of bias '
        'against a Hispanic judge. Trump said he believed he was being treated unfairly '
        'by the judge overseeing lawsuits involving Trump University. Democratic '
        'candidate Hillary Clinton criticized his comments, and Republican leaders '
        'also expressed concern about his campaign rhetoric.'
    ),
    'Fake News Sample': (
        'Our former U.N. ambassador, John Bolton, is a ridiculous conspiracy theorist. '
        'He suggested on Fox News that Russian hacking of political organizations '
        'could have been a false flag operation by the Obama administration. '
        'The article criticizes this theory and describes it as an unsupported accusation.'
    ),
}

with st.sidebar:
    st.markdown('### 📰 News Detector')
    st.caption('Fake News Detection Dashboard')
    st.divider()
    st.markdown('**SYSTEM OVERVIEW**')
    st.markdown('''<div class="side-card"><b>Prediction Model</b><br>XGBoost Classifier</div>
    <div class="side-card"><b>Feature Extraction</b><br>TF-IDF Vectorizer</div>
    <div class="side-card"><b>Explainable AI</b><br>SHAP Waterfall</div>''', unsafe_allow_html=True)
    st.divider()
    st.markdown('**MODEL INFORMATION**')
    st.metric('Vocabulary Features', f'{len(feature_names):,}')
    st.metric('Classification Classes', 2)
    st.caption('Expected mapping: Class 0 = Fake, Class 1 = Real')
    st.divider()
    st.markdown('**CURRENT ANALYSIS**')
    if 'last_prediction' in st.session_state:
        previous = st.session_state['last_prediction']
        st.metric('Last Prediction', previous['label'])
        st.metric('Predicted-class Probability', f"{previous['probability']:.2%}")
    else:
        st.info('No article analyzed yet.')
    st.divider()
    st.caption('Academic Project | XGBoost + SHAP')

st.title('📰 Fake News Detection System')
st.markdown('<p class="subtitle">Machine Learning using XGBoost with Explainable AI (SHAP)</p>', unsafe_allow_html=True)
st.subheader('Enter News Article')

sample_choice = st.selectbox('Optional sample article', list(SAMPLE_ARTICLES))
if st.session_state.get('sample_choice') != sample_choice:
    st.session_state['sample_choice'] = sample_choice
    st.session_state['article_input'] = SAMPLE_ARTICLES[sample_choice]

news_text = st.text_area('Paste the complete news article below', height=230,
                         placeholder='Enter or paste the full news article here...', key='article_input')
st.caption(f'Word count: {len(news_text.split())}')

# A reference article is required to detect edits. Comparing against an
# explicitly saved baseline is different from determining factual truth.
ref_col, clear_col = st.columns([3, 1])
with ref_col:
    if st.button('Save this as original article', use_container_width=True):
        if news_text.strip():
            st.session_state['reference_article'] = news_text
            st.success('Original article saved. Edit the text above and click Detect News.')
        else:
            st.warning('Enter the original article first.')
with clear_col:
    if st.button('Clear original', use_container_width=True):
        st.session_state.pop('reference_article', None)
        st.info('Saved original cleared.')
if st.session_state.get('reference_article'):
    st.caption('Original article saved for comparison. Changes will be highlighted after detection.')

def show_edits(original, edited):
    # Whitespace-insensitive word comparison; preserves case and punctuation.
    a = re.findall(r"\w+|[^\w\s]", original, flags=re.UNICODE)
    b = re.findall(r"\w+|[^\w\s]", edited, flags=re.UNICODE)
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    changes = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == 'equal':
            continue
        changes.append((op, ' '.join(a[i1:i2]), ' '.join(b[j1:j2])))
    if not changes:
        st.success('No word or punctuation changes detected against the saved original.')
        return
    st.warning(f'{len(changes)} edit group(s) detected relative to the saved original. This does not establish that the edited text is false.')
    for op, old, new in changes[:30]:
        if op == 'replace':
            st.write(f'Changed: **{old}** → **{new}**')
        elif op == 'delete':
            st.write(f'Removed: **{old}**')
        elif op == 'insert':
            st.write(f'Added: **{new}**')
    if len(changes) > 30:
        st.caption(f'{len(changes) - 30} additional edit groups not displayed.')

detect = st.button('Detect News', type='primary', use_container_width=True)

if detect:
    if not news_text.strip():
        st.warning('Please enter a news article.')
        st.stop()
    cleaned = preprocess_text(news_text)
    features = vectorizer.transform([cleaned])
    if features.nnz == 0:
        st.warning('No vocabulary recognized by the trained vectorizer. Try a longer English article.')
        st.stop()
    try:
        prediction = int(model.predict(features)[0])
        probabilities = np.asarray(model.predict_proba(features)[0], dtype=float)
        classes = np.asarray(model.classes_, dtype=int)
        if set(classes.tolist()) != {0, 1}:
            raise ValueError(f'Unexpected model classes: {classes.tolist()}. Verify label mapping.')
        by_class = dict(zip(classes.tolist(), probabilities.tolist()))
        fake_probability = float(by_class[0])
        real_probability = float(by_class[1])
        if prediction not in CLASS_NAMES:
            raise ValueError(f'Unexpected prediction class: {prediction}')
    except Exception as error:
        st.error('Prediction failed. Check that the saved model matches the TF-IDF vectorizer.')
        st.exception(error)
        st.stop()

    result_label = CLASS_NAMES[prediction]
    selected_probability = by_class[prediction]
    st.session_state['last_prediction'] = {'label': result_label, 'probability': selected_probability}

    st.divider()
    st.subheader('Prediction Result')
    css_class = 'fake' if prediction == 0 else 'real'
    st.markdown(f'<div class="result {css_class}"><h2>{result_label}</h2>'
                '<p>Classification based on patterns learned from the training dataset.</p></div>',
                unsafe_allow_html=True)
    st.subheader('Prediction Probabilities')
    col1, col2 = st.columns(2)
    with col1:
        st.metric('Fake News', f'{fake_probability:.2%}')
        st.progress(min(1.0, max(0.0, fake_probability)))
    with col2:
        st.metric('Real News', f'{real_probability:.2%}')
        st.progress(min(1.0, max(0.0, real_probability)))
    st.caption('These are model probability estimates, not independently verified truth scores.')

    reference = st.session_state.get('reference_article')
    if reference:
        st.divider()
        st.subheader('Original vs Edited Article')
        show_edits(reference, news_text)
        if reference != news_text:
            original_features = vectorizer.transform([preprocess_text(reference)])
            if original_features.nnz:
                original_class = int(model.predict(original_features)[0])
                original_probs = np.asarray(model.predict_proba(original_features)[0], dtype=float)
                original_map = dict(zip(classes.tolist(), original_probs.tolist()))
                left, right = st.columns(2)
                with left:
                    st.metric('Original ML prediction', CLASS_NAMES[original_class],
                              f"Real probability: {original_map[1]:.1%}")
                with right:
                    st.metric('Edited ML prediction', result_label,
                              f"Real probability: {real_probability:.1%}")
                if original_class == prediction:
                    st.info('The ML prediction did not change. The edit detector still identified the modification. This is expected for some single-word edits.')
            else:
                st.caption('Original article has no recognized TF-IDF vocabulary; its ML prediction is unavailable.')
        else:
            st.caption('Current article is identical to the saved original.')

    with st.expander('Prediction diagnostics'):
        st.write('Raw predicted class:', prediction)
        st.write('Class order:', classes.tolist())
        st.write('Raw probabilities:', probabilities.tolist())
        st.write('Recognized vocabulary terms:', int(features.nnz))
        st.write('Vectorizer lowercase setting:', getattr(vectorizer, 'lowercase', 'N/A'))
        st.info('If the predicted class meaning or cleaning differs from the training notebook, the results will be misleading.')

    st.divider()
    st.subheader('Explainable AI (SHAP)')
    st.write('SHAP estimates how the article’s TF-IDF features affect this prediction.')
    try:
        with st.spinner('Generating SHAP explanation...'):
            explainer = shap.TreeExplainer(model)
            # Sparse input avoids materializing a huge TF-IDF matrix.
            # SHAP compatibility varies by version; one-row dense fallback below.
            try:
                sv = explainer(features)
            except (TypeError, ValueError, AttributeError):
                sv = explainer(features.toarray())
            values = np.asarray(sv.values)
            base = np.asarray(sv.base_values)
            if values.ndim == 3:
                # Binary-class SHAP output: choose class 1 (REAL).
                class_one_idx = list(classes).index(1)
                selected_values = values[0, :, class_one_idx]
                base_value = float(base[0, class_one_idx] if base.ndim == 2 else base[class_one_idx])
            elif values.ndim == 2:
                selected_values = values[0]
                base_value = float(base.reshape(-1)[0])
            else:
                raise ValueError(f'Unsupported SHAP values shape: {values.shape}')
            if len(selected_values) != len(feature_names):
                raise ValueError('SHAP feature count does not match the vectorizer.')
            explanation = shap.Explanation(
                values=selected_values,
                base_values=base_value,
                data=features.toarray()[0],
                feature_names=feature_names.tolist()
            )
            plt.close('all')
            shap.plots.waterfall(explanation, max_display=12, show=False)
            fig = plt.gcf()
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
            st.caption('For the binary XGBoost class-1 output: red pushes toward class 1 (Real); blue pushes toward class 0 (Fake). The units are usually raw log-odds.')
    except Exception as error:
        st.warning('Prediction succeeded, but the SHAP plot could not be displayed.')
        st.exception(error)

st.divider()
st.info('This model identifies statistical writing patterns, not factual truth. Verify important claims against reliable independent sources. Predictions on new websites can be wrong.')
