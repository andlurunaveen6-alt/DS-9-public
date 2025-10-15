# -*- coding: utf-8 -*-
"""
Fake News Detection Streamlit App
Run this file with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
import warnings
warnings.filterwarnings('ignore')

# --- Download NLTK data ---
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

download_nltk_data()

# --- Streamlit page setup ---
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

# --- Custom CSS ---
st.markdown("""
<style>
.big-font {
    font-size: 24px !important;
    font-weight: bold;
}
.fake-news {
    background-color: #ffebee;
    padding: 20px;
    border-radius: 10px;
    border-left: 5px solid #f44336;
}
.real-news {
    background-color: #e8f5e9;
    padding: 20px;
    border-radius: 10px;
    border-left: 5px solid #4caf50;
}
</style>
""", unsafe_allow_html=True)

# --- Fake News Detector Class ---
class FakeNewsDetector:
    def __init__(self):
        self.models = {}
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def preprocess_text(self, text):
        if pd.isna(text):
            return ""
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(w) for w in tokens if w not in self.stop_words and len(w) > 2]
        return ' '.join(tokens)

    def create_dataset(self, num_samples=2000):
        real_news = [
            "Scientists discover new species of deep-sea fish in Pacific Ocean",
            "Government announces new infrastructure development plan",
            "Stock market shows steady growth in technology sector",
            "Local community raises funds for new hospital wing",
            "Research team publishes findings on renewable energy efficiency"
        ]
        fake_news = [
            "BREAKING: Aliens confirmed to have visited Earth last week!!!",
            "SHOCKING: Celebrity reveals government mind control secrets",
            "You won't BELIEVE what this politician said about vaccines!!!",
            "EXPOSED: Conspiracy to hide cure for all diseases",
            "MIRACLE: Man grows third arm after drinking magic potion"
        ]

        data = []
        for _ in range(num_samples // 2):
            data.append({'text': np.random.choice(real_news) + " " + np.random.choice(real_news), 'label': 0})
            data.append({'text': np.random.choice(fake_news) + " " + np.random.choice(fake_news), 'label': 1})

        return pd.DataFrame(data)

    def train_models(self, X_train, y_train):
        self.models['Logistic Regression'] = LogisticRegression(max_iter=1000, random_state=42)
        self.models['Logistic Regression'].fit(X_train, y_train)

        self.models['Naive Bayes'] = MultinomialNB()
        self.models['Naive Bayes'].fit(X_train, y_train)

        self.models['Random Forest'] = RandomForestClassifier(n_estimators=100, random_state=42)
        self.models['Random Forest'].fit(X_train, y_train)

    def predict_news(self, text, model_name='Logistic Regression'):
        cleaned = self.preprocess_text(text)
        vectorized = self.vectorizer.transform([cleaned])
        model = self.models[model_name]
        pred = model.predict(vectorized)[0]
        probs = model.predict_proba(vectorized)[0]
        return {
            'prediction': 'Fake' if pred == 1 else 'Real',
            'confidence': max(probs) * 100,
            'real_probability': probs[0] * 100,
            'fake_probability': probs[1] * 100
        }

# --- Session state setup ---
if 'detector' not in st.session_state:
    st.session_state.detector = None
    st.session_state.trained = False

# --- Header ---
st.title("📰 Fake News Detection System")
st.markdown("Detect fake news using AI-powered machine learning models")

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Settings")
    dataset_size = st.slider("Training Dataset Size", 500, 5000, 2000, step=500)
    model_choice = st.selectbox("Select Model", ["Logistic Regression", "Naive Bayes", "Random Forest"])

    if st.button("🚀 Train Models", type="primary"):
        with st.spinner("Training models..."):
            detector = FakeNewsDetector()
            df = detector.create_dataset(num_samples=dataset_size)
            df['cleaned_text'] = df['text'].apply(detector.preprocess_text)

            X = df['cleaned_text']
            y = df['label']
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            X_train_vec = detector.vectorizer.fit_transform(X_train)
            X_test_vec = detector.vectorizer.transform(X_test)

            detector.train_models(X_train_vec, y_train)

            st.session_state.detector = detector
            st.session_state.X_test_vec = X_test_vec
            st.session_state.y_test = y_test
            st.session_state.trained = True
            st.success("✅ Models trained successfully!")

# --- Main content ---
if st.session_state.trained:
    detector = st.session_state.detector
    st.header("📊 Model Performance")

    cols = st.columns(3)
    for idx, (name, model) in enumerate(detector.models.items()):
        y_pred = model.predict(st.session_state.X_test_vec)
        acc = accuracy_score(st.session_state.y_test, y_pred)
        with cols[idx]:
            st.metric(name, f"{acc*100:.2f}%", "Accuracy")

    st.subheader("Confusion Matrix")
    y_pred = detector.models[model_choice].predict(st.session_state.X_test_vec)
    cm = confusion_matrix(st.session_state.y_test, y_pred)
    fig = go.Figure(data=go.Heatmap(z=cm, x=['Real', 'Fake'], y=['Real', 'Fake'], text=cm, texttemplate='%{text}', colorscale='Blues'))
    fig.update_layout(title=f'{model_choice} - Confusion Matrix')
    st.plotly_chart(fig, use_container_width=True)

    st.header("🔍 Check Your News")
    user_input = st.text_area("Enter news article:", height=150)

    if st.button("Analyze News"):
        if user_input.strip():
            result = detector.predict_news(user_input, model_choice)
            if result['prediction'] == 'Fake':
                st.markdown(f"<div class='fake-news'><h2>🚨 FAKE NEWS DETECTED</h2><p><b>Confidence:</b> {result['confidence']:.2f}%</p></div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='real-news'><h2>✅ LIKELY REAL NEWS</h2><p><b>Confidence:</b> {result['confidence']:.2f}%</p></div>", unsafe_allow_html=True)
        else:
            st.warning("Please enter some text to analyze.")
else:
    st.info("👈 Please train the models using the sidebar to get started!")

st.markdown("---")
st.markdown("Built with ❤️ using Streamlit and scikit-learn")
