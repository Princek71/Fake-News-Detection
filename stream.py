# Streamlit Fake News Detection UI


import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import PassiveAggressiveClassifier, LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# -------------------------
# Utilities & preprocessing
# -------------------------

@st.cache_data
def ensure_nltk():
    try:
        nltk.data.find('tokenizers/punkt')
    except Exception:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/stopwords')
    except Exception:
        nltk.download('stopwords')

ensure_nltk()
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words('english'))


def preprocess_text_series(text_series):
    # Lowercase, tokenize, remove stopwords, join back
    cleaned = (
        text_series.fillna("")
        .str.lower()
        .apply(lambda x: word_tokenize(x))
        .apply(lambda toks: [w for w in toks if w.isalpha() and w not in stop_words])
        .apply(lambda toks: " ".join(toks))
    )
    return cleaned


# -------------------------
# Load and prepare dataset
# -------------------------

@st.cache_data
def load_and_prepare(true_path, fake_path):
    true_df = pd.read_csv(true_path)
    false_df = pd.read_csv(fake_path)
    true_df['label'] = 1
    false_df['label'] = 0
    data = pd.concat([true_df, false_df], ignore_index=True)

    # Basic sanity: create a single text field combining title + text
    data['title'] = data['title'].astype(str)
    data['text'] = data['text'].astype(str)
    data['combined'] = data['title'] + ' ' + data['text']

    data['cleaned'] = preprocess_text_series(data['combined'])
    return data


# -------------------------
# Train models
# -------------------------

@st.cache_data
def train_models(data, test_size=0.2, random_state=42, max_features=5000):
    vectorizer = TfidfVectorizer(max_features=max_features)
    X = vectorizer.fit_transform(data['cleaned'])
    y = data['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    models = {}

    # Multinomial Naive Bayes
    mnb = MultinomialNB()
    mnb.fit(X_train, y_train)
    models['MultinomialNB'] = mnb

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    models['LogisticRegression'] = lr

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100)
    rf.fit(X_train, y_train)
    models['RandomForest'] = rf

    # Passive Aggressive
    pa = PassiveAggressiveClassifier(max_iter=1000)
    pa.fit(X_train, y_train)
    models['PassiveAggressive'] = pa

    # Decision Tree
    dt = DecisionTreeClassifier()
    dt.fit(X_train, y_train)
    models['DecisionTree'] = dt

    # Evaluate and store metrics
    metrics = {}
    for name, model in models.items():
        y_pred = model.predict(X_test)
        metrics[name] = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'confusion': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, zero_division=0)
        }

    return vectorizer, models, metrics


# -------------------------
# Streamlit UI
# -------------------------

st.set_page_config(page_title="Fake News Detection", layout='wide')
st.title("📰 Fake News Detection")
st.markdown(
    "This app trains several classical ML models on the `True.csv` and `Fake.csv` dataset and lets you compare them and test new headlines/articles."
)

# Sidebar: dataset upload or use default
st.sidebar.header("Dataset / Training")
use_uploaded = st.sidebar.checkbox("Upload CSVs (optional)")

true_file = None
fake_file = None

if use_uploaded:
    true_file = st.sidebar.file_uploader("Upload True.csv", type=['csv'])
    fake_file = st.sidebar.file_uploader("Upload Fake.csv", type=['csv'])

if use_uploaded and (true_file is None or fake_file is None):
    st.sidebar.info("Upload both True.csv and Fake.csv to train with your files, or uncheck the upload option to use sample files present in the project folder.")

# Training controls
max_features = st.sidebar.number_input("TF-IDF max features", min_value=1000, max_value=20000, value=5000, step=500)
test_size = st.sidebar.slider("Test set proportion", 0.05, 0.5, 0.2)
random_state = st.sidebar.number_input("Random seed", value=42)
train_now = st.sidebar.button("Train / Retrain models")

# Load dataset
if use_uploaded and true_file is not None and fake_file is not None:
    data = load_and_prepare(true_file, fake_file)
else:
    st.sidebar.info("Using True.csv and Fake.csv from working directory. If you don't have them, upload via the sidebar.")
    try:
        data = load_and_prepare('True.csv', 'Fake.csv')
    except Exception as e:
        st.error("Could not find default True.csv or Fake.csv in the working directory. Please upload files via the sidebar.")
        st.stop()

st.sidebar.write(f"Dataset loaded — {data.shape[0]} rows")

# Train or load models
if 'models_state' not in st.session_state:
    st.session_state['models_state'] = None

if train_now or st.session_state['models_state'] is None:
    with st.spinner('Training models — this may take ~10-60 seconds depending on your machine...'):
        vectorizer, models, metrics = train_models(data, test_size=test_size, random_state=random_state, max_features=max_features)
        st.session_state['models_state'] = {
            'vectorizer': vectorizer,
            'models': models,
            'metrics': metrics
        }
        st.success('Training finished and models cached in session.')
else:
    vectorizer = st.session_state['models_state']['vectorizer']
    models = st.session_state['models_state']['models']
    metrics = st.session_state['models_state']['metrics']

# Show metrics
st.header('Model comparison')
col1, col2 = st.columns([2, 1])
with col1:
    selected_metrics = st.multiselect('Select metrics to plot', ['accuracy', 'precision', 'recall', 'f1'], default=['accuracy', 'f1'])

    results_df = pd.DataFrame({
        m: {alg: metrics[alg][m] for alg in metrics.keys()} for m in selected_metrics
    })
    # results_df transpose for nicer plotting
    results_df = results_df.T

    st.dataframe(results_df.style.format(precision=3))

    # Plot
    fig, ax = plt.subplots(figsize=(8, 4))
    results_df.plot(kind='bar', ax=ax)
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1)
    st.pyplot(fig)

with col2:
    st.write('**Per-model metrics**')
    chosen = st.selectbox('Choose model to inspect', list(metrics.keys()))
    st.write(f"**{chosen}**")
    st.write(f"Accuracy: {metrics[chosen]['accuracy']:.3f}")
    st.write(f"Precision: {metrics[chosen]['precision']:.3f}")
    st.write(f"Recall: {metrics[chosen]['recall']:.3f}")
    st.write(f"F1 Score: {metrics[chosen]['f1']:.3f}")

    st.write('Confusion matrix:')
    cm = metrics[chosen]['confusion']
    fig2, ax2 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', ax=ax2, cmap='Blues')
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('Actual')
    ax2.set_xticklabels(['Fake', 'True'])
    ax2.set_yticklabels(['Fake', 'True'])
    st.pyplot(fig2)

# -------------------------
# Prediction interface
# -------------------------
st.header('Try it: Predict a headline or article')
model_choice = st.selectbox('Choose model for prediction', list(models.keys()))
user_title = st.text_input('Title (short)')
user_text = st.text_area('Article/body (optional)')

if st.button('Predict'):
    if user_title.strip() == '' and user_text.strip() == '':
        st.error('Please enter a title or some article text to predict.')
    else:
        combined = (user_title + ' ' + user_text).strip()
        # Preprocess similarly
        cleaned = " ".join([w for w in word_tokenize(combined.lower()) if w.isalpha() and w not in stop_words])
        vec = vectorizer.transform([cleaned])
        model = models[model_choice]
        pred = model.predict(vec)[0]
        proba = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(vec)[0].max()
        elif hasattr(model, 'decision_function'):
            try:
                val = model.decision_function(vec)
                proba = float(1 / (1 + np.exp(-val.max())))
            except Exception:
                proba = None

        label_text = 'True/Real' if pred == 1 else 'Fake'
        st.markdown(f"### Prediction: **{label_text}**")
        if proba is not None:
            st.write(f"Confidence (approx): {proba:.3f}")

# -------------------------
# Save / Download models
# -------------------------
st.header('Export')
if st.button('Download vectorizer + selected model as .joblib'):
    sel = model_choice
    model_to_save = models[sel]
    joblib.dump({'vectorizer': vectorizer, 'model': model_to_save}, 'saved_model.joblib')
    with open('saved_model.joblib', 'rb') as f:
        st.download_button('Download saved_model.joblib', data=f, file_name='saved_model.joblib')

st.markdown('---')
st.write('Notes:')
st.write('- Place `True.csv` and `Fake.csv` (popular Kaggle dataset format) in the same folder as this script, or upload via the sidebar.')
st.write('- You can retrain models with different TF-IDF max features or test size using the sidebar settings.')
st.write('- This UI uses classical ML models; for production you would want a more robust pipeline and avoid leaking labels, do stratified splits, hyperparameter tuning, and more careful preprocessing.')

st.write('Made for an NLP course project. Good luck!')
