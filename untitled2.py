"""
Fake News Detection Streamlit App
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

download_nltk_data()

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")

# Custom CSS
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

class FakeNewsDetector:
    def __init__(self):
        self.models = {}
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        text = text.lower()
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        text = re.sub(r'\S+@\S+', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                 if word not in self.stop_words and len(word) > 2]
        
        return ' '.join(tokens)
    
    def create_dataset(self, num_samples=2000):
        """Create synthetic dataset"""
        real_news = [
            "Scientists discover new species of deep-sea fish in Pacific Ocean",
            "Government announces new infrastructure development plan",
            "Stock market shows steady growth in technology sector",
            "Local community raises funds for new hospital wing",
            "Research team publishes findings on renewable energy efficiency",
            "International summit addresses climate change policies",
            "University launches scholarship program for underprivileged students",
            "City council approves budget for public transportation improvements",
            "Study reveals benefits of Mediterranean diet for heart health",
            "Company announces quarterly earnings exceeding expectations",
            "New archaeological findings shed light on ancient civilization",
            "Central bank adjusts interest rates to control inflation",
            "Medical researchers develop improved treatment for diabetes",
            "Environmental agency reports improvement in air quality",
            "Tech company releases new smartphone with advanced features"
        ]
        
        fake_news = [
            "BREAKING: Aliens confirmed to have visited Earth last week!!!",
            "SHOCKING: Celebrity reveals government mind control secrets",
            "You won't BELIEVE what this politician said about vaccines!!!",
            "EXPOSED: Conspiracy to hide cure for all diseases",
            "URGENT: Share this or face 10 years bad luck",
            "MIRACLE: Man grows third arm after drinking magic potion",
            "SCANDAL: Famous actor caught in time travel incident",
            "WARNING: Government planning to ban all social media tomorrow",
            "REVEALED: Secret underground city discovered beneath major capital",
            "BOMBSHELL: Scientists admit gravity is just a theory",
            "UNBELIEVABLE: Drinking bleach cures all known illnesses!!!",
            "SHOCKING TRUTH: Moon landing was filmed in Hollywood studio",
            "BREAKING: Billionaire caught communicating with lizard people",
            "ALERT: 5G towers causing brain damage worldwide!!!",
            "EXPOSED: Vaccines contain microchips for tracking citizens"
        ]
        
        data = []
        for _ in range(num_samples // 2):
            data.append({
                'text': np.random.choice(real_news) + " " + np.random.choice(real_news),
                'label': 0
            })
            data.append({
                'text': np.random.choice(fake_news) + " " + np.random.choice(fake_news),
                'label': 1
            })
        
        return pd.DataFrame(data)
    
    def train_models(self, X_train, y_train):
        """Train classification models"""
        self.models['Logistic Regression'] = LogisticRegression(max_iter=1000, random_state=42)
        self.models['Logistic Regression'].fit(X_train, y_train)
        
        self.models['Naive Bayes'] = MultinomialNB()
        self.models['Naive Bayes'].fit(X_train, y_train)
        
        self.models['Random Forest'] = RandomForestClassifier(n_estimators=100, random_state=42)
        self.models['Random Forest'].fit(X_train, y_train)
    
    def predict_news(self, text, model_name='Logistic Regression'):
        """Predict if news is fake or real"""
        cleaned_text = self.preprocess_text(text)
        text_vectorized = self.vectorizer.transform([cleaned_text])
        
        model = self.models[model_name]
        prediction = model.predict(text_vectorized)[0]
        probability = model.predict_proba(text_vectorized)[0]
        
        return {
            'prediction': 'Fake' if prediction == 1 else 'Real',
            'confidence': max(probability) * 100,
            'real_probability': probability[0] * 100,
            'fake_probability': probability[1] * 100
        }

# Initialize session state
if 'detector' not in st.session_state:
    st.session_state.detector = None
    st.session_state.trained = False

# Header
st.title("📰 Fake News Detection System")
st.markdown("Detect fake news using AI-powered machine learning models")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    
    dataset_size = st.slider("Training Dataset Size", 500, 5000, 2000, step=500)
    
    model_choice = st.selectbox(
        "Select Model",
        ["Logistic Regression", "Naive Bayes", "Random Forest"]
    )
    
    st.markdown("---")
    
    if st.button("🚀 Train Models", type="primary", use_container_width=True):
        with st.spinner("Training models... This may take a moment."):
            # Create detector
            detector = FakeNewsDetector()
            
            # Create dataset
            progress_bar = st.progress(0)
            st.write("Creating dataset...")
            df = detector.create_dataset(num_samples=dataset_size)
            progress_bar.progress(25)
            
            # Preprocess
            st.write("Preprocessing text...")
            df['cleaned_text'] = df['text'].apply(detector.preprocess_text)
            progress_bar.progress(50)
            
            # Split and vectorize
            st.write("Vectorizing text...")
            X = df['cleaned_text']
            y = df['label']
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            X_train_vec = detector.vectorizer.fit_transform(X_train)
            X_test_vec = detector.vectorizer.transform(X_test)
            progress_bar.progress(75)
            
            # Train models
            st.write("Training models...")
            detector.train_models(X_train_vec, y_train)
            progress_bar.progress(100)
            
            # Store in session state
            st.session_state.detector = detector
            st.session_state.X_test_vec = X_test_vec
            st.session_state.y_test = y_test
            st.session_state.trained = True
            
            st.success("✅ Models trained successfully!")
    
    st.markdown("---")
    st.markdown("### 📊 Model Info")
    if st.session_state.trained:
        st.success("✓ Models Ready")
    else:
        st.warning("⚠ Not Trained")

# Main content
if st.session_state.trained:
    detector = st.session_state.detector
    
    # Performance metrics
    st.header("📊 Model Performance")
    
    col1, col2, col3 = st.columns(3)
    
    for idx, (name, model) in enumerate(detector.models.items()):
        y_pred = model.predict(st.session_state.X_test_vec)
        accuracy = accuracy_score(st.session_state.y_test, y_pred)
        
        with [col1, col2, col3][idx]:
            st.metric(name, f"{accuracy*100:.2f}%", "Accuracy")
    
    # Confusion matrix
    st.subheader("Confusion Matrix")
    
    model = detector.models[model_choice]
    y_pred = model.predict(st.session_state.X_test_vec)
    cm = confusion_matrix(st.session_state.y_test, y_pred)
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Real', 'Fake'],
        y=['Real', 'Fake'],
        text=cm,
        texttemplate='%{text}',
        colorscale='Blues',
        showscale=True
    ))
    
    fig.update_layout(
        title=f'{model_choice} - Confusion Matrix',
        xaxis_title='Predicted',
        yaxis_title='Actual',
        height=400
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # News checker
    st.header("🔍 Check Your News")
    
    tab1, tab2 = st.tabs(["📝 Text Input", "📋 Example Articles"])
    
    with tab1:
        user_input = st.text_area(
            "Enter news article or headline:",
            height=150,
            placeholder="Paste your news article here..."
        )
        
        if st.button("Analyze News", type="primary"):
            if user_input.strip():
                result = detector.predict_news(user_input, model_choice)
                
                # Display result
                if result['prediction'] == 'Fake':
                    st.markdown(f"""
                    <div class="fake-news">
                        <h2>🚨 FAKE NEWS DETECTED</h2>
                        <p><b>Confidence:</b> {result['confidence']:.2f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="real-news">
                        <h2>✅ LIKELY REAL NEWS</h2>
                        <p><b>Confidence:</b> {result['confidence']:.2f}%</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Probability gauge
                col1, col2 = st.columns(2)
                
                with col1:
                    fig_real = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=result['real_probability'],
                        title={'text': "Real News Probability"},
                        gauge={'axis': {'range': [0, 100]},
                               'bar': {'color': "green"},
                               'threshold': {
                                   'line': {'color': "red", 'width': 4},
                                   'thickness': 0.75,
                                   'value': 50
                               }}
                    ))
                    fig_real.update_layout(height=300)
                    st.plotly_chart(fig_real, use_container_width=True)
                
                with col2:
                    fig_fake = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=result['fake_probability'],
                        title={'text': "Fake News Probability"},
                        gauge={'axis': {'range': [0, 100]},
                               'bar': {'color': "red"},
                               'threshold': {
                                   'line': {'color': "green", 'width': 4},
                                   'thickness': 0.75,
                                   'value': 50
                               }}
                    ))
                    fig_fake.update_layout(height=300)
                    st.plotly_chart(fig_fake, use_container_width=True)
            else:
                st.warning("Please enter some text to analyze.")
    
    with tab2:
        st.subheader("Try these example articles:")
        
        examples = {
            "Real News 1": "Government announces new infrastructure development plan to improve public transportation and create thousands of jobs across the country.",
            "Real News 2": "Scientists publish peer-reviewed research findings on the effects of climate change on marine ecosystems.",
            "Fake News 1": "SHOCKING!!! Celebrity reveals that aliens are secretly controlling all world governments and this proves everything!!!",
            "Fake News 2": "URGENT: Share this immediately! Miracle cure discovered that eliminates all diseases in 24 hours!"
        }
        
        for title, article in examples.items():
            with st.expander(title):
                st.write(article)
                if st.button(f"Analyze '{title}'", key=title):
                    result = detector.predict_news(article, model_choice)
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Prediction", result['prediction'])
                    with col2:
                        st.metric("Confidence", f"{result['confidence']:.2f}%")
                    with col3:
                        st.metric("Real Prob", f"{result['real_probability']:.2f}%")
    
    # Warning indicators
    st.header("⚠️ Fake News Warning Signs")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.info("**🔴 EXCESSIVE CAPS**\nOveruse of capital letters and exclamation marks")
    
    with col2:
        st.info("**🔴 Sensational Language**\nWords like SHOCKING, BREAKING, URGENT")
    
    with col3:
        st.info("**🔴 Lack of Sources**\nNo credible references or citations")

else:
    # Welcome screen
    st.info("👈 Please train the models using the sidebar to get started!")
    
    st.markdown("""
    ## How it works:
    
    1. **Train Models**: Click the button in the sidebar to train AI models
    2. **Choose Model**: Select your preferred classification algorithm
    3. **Check News**: Enter any news article or headline
    4. **Get Results**: Receive instant analysis with confidence scores
    
    ## Features:
    - ✅ Multiple ML algorithms (Logistic Regression, Naive Bayes, Random Forest)
    - ✅ Real-time text preprocessing and analysis
    - ✅ Confidence scores and probability metrics
    - ✅ Visual confusion matrices
    - ✅ Interactive examples
    
    ## Warning Signs of Fake News:
    - Sensational or clickbait headlines
    - Excessive use of capital letters and exclamation marks
    - Lack of credible sources or author information
    - Emotional manipulation tactics
    - Claims that seem too good (or bad) to be true
    """)
    
    st.warning("⚠️ **Disclaimer**: This tool is for educational purposes. Always verify news from multiple credible sources before drawing conclusions.")

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit and scikit-learn")

# Note: Install required packages before running:
# pip install streamlit pandas numpy plotly scikit-learn nltk
