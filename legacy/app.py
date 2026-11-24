import streamlit as st
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances
import os

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Automated Essay Scorer",
    page_icon="📝",
    layout="wide"
)

# --- CACHE MODELS & DATA ---
@st.cache_resource
def load_models():
    # Load SentenceTransformer for STS
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
    return sbert_model

@st.cache_data
def load_and_prepare_data():
    # Load dataset
    df = pd.read_csv('data/asap_training.tsv', sep='\t', encoding='latin-1')
    
    # Use essay set 1
    df_work = df[df['essay_set'] == 1].copy()
    df_work = df_work.rename(columns={'domain1_score': 'human_score'})
    df_work = df_work[['essay', 'human_score']].dropna()
    
    return df_work

@st.cache_resource
def build_scoring_system(_df_work, _sbert_model):
    # 1. Get Reference Essays (Top 10%)
    threshold = _df_work['human_score'].quantile(0.90)
    reference_essays = _df_work[_df_work['human_score'] >= threshold]['essay'].tolist()
    
    # 2. Encode Reference Essays for STS
    reference_embeddings = _sbert_model.encode(reference_essays)
    
    # 3. Build TF-IDF Model
    all_texts = _df_work['essay'].tolist() + reference_essays
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    tfidf.fit(all_texts)
    ref_tfidf = tfidf.transform(reference_essays)
    
    # 4. Extract ranges for normalization
    # Compute stats on the dataset to find min/max of features
    
    # Compute STS and TF-IDF distances for the dataset to get ranges
    # (Simplified for the UI to avoid long load times)
    sts_min, sts_max = 0.5, 1.0 # Approximated based on typical scores
    wmd_min, wmd_max = 0.0, 1.0
    wc_min, wc_max = 100, 400
    sc_min, sc_max = 10, 30
    
    class Scorer:
        def normalize(self, val, min_val, max_val):
            if max_val == min_val: return 0.5
            return np.clip((val - min_val) / (max_val - min_val), 0, 1)
            
        def score_essay(self, essay_text):
            # 1. Structural Features
            word_count = len(essay_text.split())
            sentences = [s for s in essay_text.split('.') if s.strip()]
            sentence_count = max(1, len(sentences))
            
            # 2. Semantic Textual Similarity (STS)
            essay_embedding = _sbert_model.encode([essay_text])
            from sklearn.metrics.pairwise import cosine_similarity
            sts_score = cosine_similarity(essay_embedding, reference_embeddings)[0].mean()
            
            # 3. TF-IDF Distance
            essay_tf = tfidf.transform([essay_text])
            dist = cosine_distances(essay_tf, ref_tfidf)[0].mean()
            wmd_score = dist
            wmd_norm_val = 1 - (wmd_score - 0) / (1 - 0) # simplified norm
            
            # Normalize
            sts_norm = self.normalize(sts_score, sts_min, sts_max) * 5
            wmd_norm = self.normalize(wmd_norm_val, wmd_min, wmd_max) * 5
            wc_norm = self.normalize(word_count, wc_min, wc_max) * 5
            sc_norm = self.normalize(sentence_count, sc_min, sc_max) * 5
            
            # Content (semantic)
            content = 0.6 * sts_norm + 0.4 * wmd_norm
            # Organization (structural)
            organization = 0.6 * sc_norm + 0.4 * wc_norm
            # Final score
            final = 0.5 * content + 0.5 * organization
            
            # Map from 0-5 to 0-12 range
            final_scaled = final * (12/5)
            
            return {
                'final_score': min(12, max(0, final_scaled)),
                'word_count': word_count,
                'sentence_count': sentence_count,
                'sts_score': sts_score,
                'content_score': content,
                'org_score': organization
            }
            
    return Scorer(), tfidf, ref_tfidf, reference_embeddings


# --- MAIN APP ---
st.title("📝 Automated Essay Scorer")
st.markdown("This prototype uses **Semantic Textual Similarity (STS)**, **TF-IDF distances**, and **Structural Features** to grade essays automatically.")

with st.spinner("Loading models and data... (This may take a minute)"):
    sbert_model = load_models()
    df_work = load_and_prepare_data()
    scorer, tfidf, ref_tfidf, ref_embeddings = build_scoring_system(df_work, sbert_model)

# Layout
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Input Essay")
    essay_input = st.text_area(
        "Paste an essay to be scored:", 
        height=300,
        placeholder="Type or paste your essay here..."
    )
    
    analyze_btn = st.button("Score Essay", type="primary", use_container_width=True)

with col2:
    st.subheader("Results")
    if analyze_btn and essay_input:
        if len(essay_input.split()) < 10:
            st.warning("Please enter a longer essay (at least 10 words).")
        else:
            with st.spinner("Analyzing..."):
                results = scorer.score_essay(essay_input)
                
                # Display Score
                st.markdown(f"<h1 style='text-align: center; color: #4CAF50;'>{results['final_score']:.1f} / 12.0</h1>", unsafe_allow_html=True)
                
                st.divider()
                st.markdown("### Breakdown")
                
                # Metrics
                m1, m2 = st.columns(2)
                m1.metric("Word Count", results['word_count'])
                m2.metric("Sentence Count", results['sentence_count'])
                
                # Progress bars for sub-scores
                st.markdown("**Content & Meaning**")
                st.progress(min(1.0, results['content_score'] / 5))
                
                st.markdown("**Structure & Organization**")
                st.progress(min(1.0, results['org_score'] / 5))
                
                st.markdown("**Semantic Similarity to Top Essays**")
                st.progress(min(1.0, max(0.0, results['sts_score'])))
                
    elif not analyze_btn:
        st.info("Paste an essay and click 'Score Essay' to see the analysis.")

st.divider()
st.subheader("Dataset Explorer")
st.markdown(f"Trained on {len(df_work)} essays from the ASAP dataset.")
with st.expander("View Training Data Samples"):
    st.dataframe(df_work.head(10))
