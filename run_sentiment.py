"""Score every unique review once (same code notebook 03 calls). Resumable."""
import sys, pandas as pd
sys.path.insert(0, ".")
from src import config, data_prep, sentiment
reviews = pd.concat([data_prep.read_reviews(s) for s in config.SNAPSHOTS], ignore_index=True)
print("review rows", len(reviews), "unique", reviews["id"].nunique())
sentiment.score_unique_reviews(reviews, config.PROCESSED / "review_scores.parquet")
print("done")
