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