# Cell 2: Load ASAP Dataset
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, mean_squared_error
from scipy.stats import pearsonr, spearmanr
import warnings
import time
import json

warnings.filterwarnings('ignore')
sns.set_style("whitegrid")

print("Loading ASAP dataset...")

# Load data
df = pd.read_csv('data/asap_training.tsv', sep='\t', encoding='latin-1')

print(f"✅ Loaded {len(df)} essays")
print(f"Columns: {df.columns.tolist()}")

# Display first few rows
print("\nFirst 3 rows:")
df.head(3)

# Cell 3: Explore the data
print("="*70)
print("📊 DATA EXPLORATION")
print("="*70)

# Basic info
print(f"\nDataset shape: {df.shape}")
print(f"Essay sets: {df['essay_set'].unique()}")
print(f"Score range: {df['domain1_score'].min()} - {df['domain1_score'].max()}")

# Score distribution
print("\nScore distribution:")
print(df['domain1_score'].value_counts().sort_index())

# Sample essay
print("\n📝 Sample essay:")
print(df['essay'].iloc[0][:300] + "...")

# Cell 4: Prepare data - use essay set 1 for simplicity
print("Preparing data...")

# Select essay set 1 only (you can change this)
df_work = df[df['essay_set'] == 1].copy()

# Rename columns for convenience
df_work = df_work.rename(columns={
    'domain1_score': 'human_score'
})

# Select needed columns
df_work = df_work[['essay', 'human_score']].copy()

# Remove any missing values
df_work = df_work.dropna()

print(f"✅ Working with {len(df_work)} essays from essay set 1")
print(f"Score range: {df_work['human_score'].min():.0f} - {df_work['human_score'].max():.0f}")

# For faster testing, sample 100 essays (remove this line to use all)
# df_work = df_work.sample(100, random_state=42).reset_index(drop=True)
# print(f"📦 Sampled {len(df_work)} essays for faster processing")

# Cell 5: Calculate Semantic Textual Similarity (STS)
from sentence_transformers import SentenceTransformer

print("="*70)
print("📚 CALCULATING SEMANTIC SIMILARITY (STS)")
print("="*70)

# Initialize SBERT model
print("Loading SBERT model...")
sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ Model loaded")

# Get top-scoring essays as references
threshold = df_work['human_score'].quantile(0.90)  # Top 10%
reference_essays = df_work[df_work['human_score'] >= threshold]['essay'].tolist()
print(f"\n📖 Using {len(reference_essays)} reference essays (score >= {threshold:.1f})")

# Encode reference essays
print("Encoding reference essays...")
reference_embeddings = sbert_model.encode(reference_essays, show_progress_bar=True)

# Calculate STS for each essay
print("\nCalculating similarity scores...")
sts_scores = []

for essay in df_work['essay']:
    essay_embedding = sbert_model.encode([essay])
    
    # Cosine similarity with all references
    from sklearn.metrics.pairwise import cosine_similarity
    similarities = cosine_similarity(essay_embedding, reference_embeddings)[0]
    
    # Average similarity
    avg_similarity = similarities.mean()
    sts_scores.append(avg_similarity)

df_work['sts_score'] = sts_scores

print(f"✅ STS calculated")
print(f"   Range: {df_work['sts_score'].min():.3f} - {df_work['sts_score'].max():.3f}")
print(f"   Correlation with human score: {df_work['sts_score'].corr(df_work['human_score']):.3f}")

# Cell 6: Calculate Text Distance (TF-IDF Cosine Distance)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances

print("="*70)
print("📏 CALCULATING TEXT DISTANCE (TF-IDF)")
print("="*70)

# Build TF-IDF model on all essays + references
print("Building TF-IDF model...")
all_texts = df_work['essay'].tolist() + reference_essays
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
tfidf_matrix = tfidf.fit_transform(all_texts)

# Split back into essay and reference matrices
essay_tfidf = tfidf_matrix[:len(df_work)]
ref_tfidf = tfidf_matrix[len(df_work):]
print("✅ TF-IDF model built")

# Calculate cosine distance from each essay to references
print("\nCalculating distance scores...")
dist_matrix = cosine_distances(essay_tfidf, ref_tfidf)  # shape: (n_essays, n_refs)
wmd_scores = dist_matrix.mean(axis=1).tolist()  # Average distance to all refs

df_work['wmd_score'] = wmd_scores

# Normalize (invert so higher is better, matching original WMD logic)
df_work['wmd_norm'] = 1 - (df_work['wmd_score'] - df_work['wmd_score'].min()) / \
                           (df_work['wmd_score'].max() - df_work['wmd_score'].min())

print(f"✅ WMD calculated")
print(f"   Range: {df_work['wmd_score'].min():.3f} - {df_work['wmd_score'].max():.3f}")
print(f"   Correlation with human score: {df_work['wmd_norm'].corr(df_work['human_score']):.3f}")

# Cell 7: Calculate Structural Features
print("="*70)
print("📊 CALCULATING STRUCTURAL FEATURES")
print("="*70)

# Word count
df_work['word_count'] = df_work['essay'].apply(lambda x: len(x.split()))

# Sentence count
df_work['sentence_count'] = df_work['essay'].apply(
    lambda x: len([s for s in x.split('.') if s.strip()])
)

# Average sentence length
df_work['avg_sentence_length'] = df_work['word_count'] / df_work['sentence_count']

print("✅ Structural features calculated:")
print(f"   Word count range: {df_work['word_count'].min():.0f} - {df_work['word_count'].max():.0f}")
print(f"   Sentence count range: {df_work['sentence_count'].min():.0f} - {df_work['sentence_count'].max():.0f}")
print(f"   Word count correlation: {df_work['word_count'].corr(df_work['human_score']):.3f}")

# Display summary
print("\n📋 Feature Summary:")
df_work[['human_score', 'sts_score', 'wmd_norm', 'word_count', 'sentence_count']].describe()

# Cell 8: Build Prototype Scoring System
print("="*70)
print("🔨 BUILDING PROTOTYPE SCORER")
print("="*70)

class PrototypeScorer:
    def __init__(self):
        self.fitted = False
        
    def fit(self, df):
        """Learn normalization ranges"""
        self.sts_range = (df['sts_score'].min(), df['sts_score'].max())
        self.wmd_range = (df['wmd_norm'].min(), df['wmd_norm'].max())
        self.wc_range = (df['word_count'].min(), df['word_count'].max())
        self.sc_range = (df['sentence_count'].min(), df['sentence_count'].max())
        self.fitted = True
        
    def normalize(self, val, min_val, max_val):
        """Normalize to 0-1"""
        if max_val == min_val:
            return 0.5
        return np.clip((val - min_val) / (max_val - min_val), 0, 1)
    
    def predict(self, df):
        """Predict scores"""
        if not self.fitted:
            raise ValueError("Call fit() first")
        
        scores = []
        for _, row in df.iterrows():
            # Normalize features
            sts_norm = self.normalize(row['sts_score'], *self.sts_range) * 5
            wmd_norm_score = self.normalize(row['wmd_norm'], *self.wmd_range) * 5
            wc_norm = self.normalize(row['word_count'], *self.wc_range) * 5
            sc_norm = self.normalize(row['sentence_count'], *self.sc_range) * 5
            
            # Content (semantic)
            content = 0.6 * sts_norm + 0.4 * wmd_norm_score
            
            # Organization (structural)
            organization = 0.6 * sc_norm + 0.4 * wc_norm
            
            # Final score
            final = 0.5 * content + 0.5 * organization
            scores.append(final)
        
        return np.array(scores)

# Train prototype
prototype = PrototypeScorer()
prototype.fit(df_work)

# Predict
df_work['prototype_score'] = prototype.predict(df_work)

print("✅ Prototype scorer trained and applied")


# Cell 9: Evaluate Prototype Performance
print("="*70)
print("📈 PROTOTYPE PERFORMANCE")
print("="*70)

def calculate_metrics(y_true, y_pred):
    """Calculate all metrics"""
    y_pred_rounded = np.round(y_pred).astype(int)
    y_true = y_true.astype(int)
    
    qwk = cohen_kappa_score(y_true, y_pred_rounded, weights='quadratic')
    pearson, _ = pearsonr(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    
    return {'QWK': qwk, 'Pearson': pearson, 'MAE': mae}

prototype_metrics = calculate_metrics(
    df_work['human_score'].values,
    df_work['prototype_score'].values
)

print("Prototype System:")
print(f"  QWK:      {prototype_metrics['QWK']:.4f}")
print(f"  Pearson:  {prototype_metrics['Pearson']:.4f}")
print(f"  MAE:      {prototype_metrics['MAE']:.4f}")

# Visualization
plt.figure(figsize=(10, 6))
plt.scatter(df_work['human_score'], df_work['prototype_score'], alpha=0.6, edgecolors='k')
plt.plot([0, 12], [0, 12], 'r--', label='Perfect prediction')
plt.xlabel('Human Score')
plt.ylabel('Prototype Score')
plt.title(f'Prototype System (QWK: {prototype_metrics["QWK"]:.3f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('results/prototype_performance.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Saved visualization to results/prototype_performance.png")


