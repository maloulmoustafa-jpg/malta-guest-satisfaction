"""
sentiment.py: language detection, VADER scoring and listing aggregation (Proposal 5.4).

Inside Airbnb review files are cumulative, so the 2026 file repeats most of the
2025 reviews. Each unique review is scored once, then aggregated separately for
each snapshot using that snapshot's own review file. Review text is never saved.
"""
import html
import re

import numpy as np
import pandas as pd

from . import config

_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


def clean_text(text) -> str:
    """Remove HTML line breaks and tags, unescape entities, collapse spaces."""
    if not isinstance(text, str):
        return ""
    t = html.unescape(_TAG.sub(" ", text.replace("<br/>", " ").replace("<br>", " ")))
    return _SPACE.sub(" ", t).strip()


def detect_language(texts: pd.Series) -> pd.Series:
    """Language code per review with langid, a fast offline classifier.

    Very short texts are unreliable, so reviews under 3 words are marked 'short'
    and not scored.
    """
    import langid
    out = []
    for t in texts:
        if len(t.split()) < 3:
            out.append("short")
        else:
            out.append(langid.classify(t)[0])
    return pd.Series(out, index=texts.index)


def vader_scores(texts: pd.Series) -> pd.Series:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    return texts.map(lambda t: sia.polarity_scores(t)["compound"])


def score_unique_reviews(reviews: pd.DataFrame, cache_path, batch=config.SENTIMENT_BATCH) -> pd.DataFrame:
    """Score each unique review once, in batches saved to disk.

    Batching lets a slow laptop stop and resume (Risks 9.1). The saved table
    holds ids, language and score only, never the review text.
    """
    unique = reviews.drop_duplicates("id")[["id", "comments"]].reset_index(drop=True)
    done = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame(columns=["id", "lang", "compound"])
    todo = unique[~unique["id"].isin(done["id"])]
    for start in range(0, len(todo), batch):
        part = todo.iloc[start:start + batch].copy()
        text = part["comments"].map(clean_text)
        part["lang"] = detect_language(text)
        part["compound"] = np.nan
        en = part["lang"] == "en"
        part.loc[en, "compound"] = vader_scores(text[en]).to_numpy()
        done = pd.concat([done, part[["id", "lang", "compound"]]], ignore_index=True)
        done.to_parquet(cache_path, index=False)
        print(f"scored {min(start + batch, len(todo)):,} of {len(todo):,}")
    # Keep only reviews present in the current snapshots, so a cache left by an
    # earlier snapshot choice never enters the reported shares or charts.
    kept = done[done["id"].isin(unique["id"])].reset_index(drop=True)
    if len(kept) < len(done):
        print(f"removed {len(done) - len(kept):,} cached reviews not in the current snapshots")
        kept.to_parquet(cache_path, index=False)
    return kept


def aggregate_listing_sentiment(reviews: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Per listing and snapshot: English review count, mean, spread and negative share."""
    r = reviews[["snapshot", "listing_id", "id"]].merge(scores, on="id", how="left")
    r["is_en"] = r["lang"].eq("en")
    total = r.groupby(["snapshot", "listing_id"]).size().rename("n_reviews_file")
    en = r[r["is_en"]]
    agg = en.groupby(["snapshot", "listing_id"])["compound"].agg(
        n_reviews_en="size", sentiment_mean="mean", sentiment_std="std",
        sentiment_neg_share=lambda s: (s <= config.NEGATIVE_COMPOUND).mean())
    out = pd.concat([total, agg], axis=1).reset_index()
    out["n_reviews_en"] = out["n_reviews_en"].fillna(0).astype(int)
    out["english_share"] = out["n_reviews_en"] / out["n_reviews_file"]
    return out.rename(columns={"listing_id": "id"})
