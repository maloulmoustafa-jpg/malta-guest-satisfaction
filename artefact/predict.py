"""
predict.py: the dissertation artefact (Proposal 4, Outline of the Testable Artefact).

Takes one listing's attributes (and sentiment scores, if the saved model uses
them) and returns a predicted overall rating out of 5 with its SHAP explanation.
Tested on unseen listings and on invalid inputs (see test_predict.py).

The main model uses the feature set that won the H2 test in notebook 08. When it
uses sentiment, the bundle also holds an attributes only model, which is used
automatically for a listing with no review sentiment (a new listing, the cold
start case), so every valid listing can be scored.

The explanation starts from the SHAP base value, which is the model's average
prediction on its training listings. That is not the same as the market average
rating, which is reported separately. The base value plus the contributions
equals the model's raw prediction. If the raw prediction falls outside 1 to 5
it is clipped, and the clipping adjustment is reported so the numbers still add up.

Usage from Python:
    from artefact.predict import predict
    result = predict({"price_capped": 120, "accommodates": 4, ...})

Usage from the command line, run from the project folder:
    python artefact/predict.py artefact/example_listing.json
    python artefact/predict.py artefact/example_weak_listing.json
    python artefact/predict.py artefact/example_invalid_listing.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "models" / "final_model.joblib"

# Plausible ranges. Values outside them are rejected rather than predicted.
RANGES = {
    "price_capped": (1, 1000),
    "accommodates": (1, 16),
    "bedrooms": (0, 20),
    "beds": (0, 40),
    "bathrooms_num": (0, 20),
    "amenities_count": (0, 300),
    "minimum_nights_capped": (1, 365),
    "host_tenure_years": (0, 30),
    "calculated_host_listings_count": (1, 2000),
    "latitude": (35.75, 36.10),      # Malta, Gozo and Comino
    "longitude": (14.15, 14.60),
    "sentiment_mean": (-1, 1),
    "sentiment_std": (0, 2),
    "sentiment_neg_share": (0, 1),
}
BINARY = ["bathroom_shared", "host_is_superhost_bin", "host_identity_verified", "host_has_profile_pic"]
# Fields that must be present and not empty, if the model uses them; the rest
# may be missing and are imputed exactly as in training.
REQUIRED_NOT_NULL = ["price_capped", "accommodates", "room_type", "sentiment_mean", "latitude", "longitude"]


SENTIMENT_FIELDS = ["sentiment_mean", "sentiment_std", "sentiment_neg_share"]


class InputError(ValueError):
    """Raised when a listing cannot be scored safely."""


_bundle_cache = {}


def load_bundle(path: Path = BUNDLE_PATH) -> dict:
    """Load the saved model bundle once and reuse it."""
    key = str(path)
    if key not in _bundle_cache:
        if not Path(path).exists():
            raise FileNotFoundError(f"No trained model at {path}. Run notebook 08 first.")
        _bundle_cache[key] = joblib.load(path)
    return _bundle_cache[key]


def _as_frame(listing) -> pd.DataFrame:
    if isinstance(listing, dict):
        return pd.DataFrame([listing])
    if isinstance(listing, pd.DataFrame):
        if len(listing) != 1:
            raise InputError("Pass exactly one listing at a time.")
        return listing.copy()
    raise InputError("A listing must be a dict or a one row DataFrame.")


def choose_model(listing, bundle: dict) -> dict:
    """Return the part of the bundle to use: the main model, or the attributes
    only fallback when the listing has no review sentiment at all."""
    df = _as_frame(listing)
    uses_sentiment = "sentiment_mean" in bundle["numeric"]
    no_sentiment = all(c not in df.columns or df[c].isna().all() for c in SENTIMENT_FIELDS)
    if uses_sentiment and no_sentiment and bundle.get("fallback"):
        return bundle["fallback"]
    return bundle


def validate(listing, bundle: dict) -> pd.DataFrame:
    """Check structure, types and ranges, and return a one row DataFrame
    with columns in training order."""
    df = _as_frame(listing)

    numeric, categorical = bundle["numeric"], bundle["categorical"]
    missing = [c for c in numeric + categorical if c not in df.columns]
    if missing:
        raise InputError(f"Missing fields: {missing}")

    used = set(numeric + categorical)
    empty = [c for c in REQUIRED_NOT_NULL if c in used and df[c].isna().any()]
    if empty:
        raise InputError(f"These fields cannot be empty: {empty}")

    for c in numeric:
        raw = df[c]
        if raw.map(lambda v: isinstance(v, (str, bool))).any():
            raise InputError(f"{c} must be a number, got {raw.iloc[0]!r}")
        df[c] = pd.to_numeric(raw, errors="coerce").astype(float)

    for c, (lo, hi) in RANGES.items():
        if c in used:
            v = df[c].dropna()
            if ((v < lo) | (v > hi)).any():
                raise InputError(f"{c} = {v.iloc[0]} is outside the valid range {lo} to {hi}")
    for c in BINARY:
        if c in used:
            v = df[c].dropna()
            if not v.isin([0, 1]).all():
                raise InputError(f"{c} must be 0 or 1")
    for c in categorical:
        if df[c].notna().any() and not isinstance(df[c].iloc[0], str):
            raise InputError(f"{c} must be text")

    return df[numeric + categorical]


def _group_name(column: str, categorical: list, corr_map: dict) -> str:
    for c in categorical:
        if column.startswith(c + "_"):
            return c
    return corr_map.get(column, column)


def predict(listing, bundle_path: Path = BUNDLE_PATH, top_n: int = 8) -> dict:
    """Predict the overall rating and explain it.

    Returns the predicted rating (kept within 1 to 5), the SHAP base value (the
    model's average prediction on its training listings), the market average
    rating, any clipping adjustment, and the top_n grouped contributions.
    When the main model is used, it also returns the offer based estimate from
    the attributes only model, the rating the listing's details alone would lead
    one to expect, and the difference that review sentiment makes to it. A
    listing estimated well below its offer based estimate points a host to
    service and reviews, one with a low offer based estimate to the offer itself.
    """
    import shap
    full = load_bundle(bundle_path)
    bundle = choose_model(listing, full)
    X = validate(listing, bundle)
    pipe = bundle["pipeline"]
    raw_pred = float(pipe.predict(X)[0])

    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    if hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(Xt, check_additivity=False)[0]
    else:
        explainer = shap.LinearExplainer(model, bundle["background"])
        values = explainer.shap_values(Xt)[0]
    base = float(np.ravel(explainer.expected_value)[0])

    contributions = pd.Series(values, index=Xt.columns)
    grouped = contributions.groupby(lambda c: _group_name(c, bundle["categorical"], bundle["corr_map"])).sum()
    grouped = grouped.reindex(grouped.abs().sort_values(ascending=False).index)

    clipped = float(np.clip(raw_pred, 1, 5))
    offer = None
    if bundle is full and full.get("fallback"):
        fallback = full["fallback"]
        offer = float(np.clip(fallback["pipeline"].predict(validate(listing, fallback))[0], 1, 5))
    return {
        "predicted_rating": round(clipped, 3),
        "model": bundle["model_name"],
        "feature_set": bundle["feature_set"],
        "cold_start_fallback": bundle is not full,
        "base_value": round(base, 3),
        "base_value_meaning": "average prediction of this model on its training listings",
        "market_average_rating": round(float(full.get("market_mean", float("nan"))), 3),
        "raw_prediction": round(raw_pred, 3),
        "clipping_adjustment": round(clipped - raw_pred, 3),
        "offer_based_estimate": None if offer is None else round(offer, 3),
        "difference_from_offer": None if offer is None else round(clipped - offer, 3),
        "explanation": [{"feature": k, "contribution": round(float(v), 4)} for k, v in grouped.head(top_n).items()],
        "all_contributions_sum": round(float(contributions.sum()), 4),
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python artefact/predict.py listing.json")
        sys.exit(1)
    try:
        listing = json.loads(Path(sys.argv[1]).read_text())
        result = predict(listing)
        explanation = result.pop("explanation")
        text = json.dumps(result, indent=2)[:-2]
        rows = ",\n".join("    " + json.dumps(e) for e in explanation)
        print(text + ',\n  "explanation": [\n' + rows + "\n  ]\n}")
    except InputError as err:
        print(f"Invalid listing: {err}")
        sys.exit(2)
    except FileNotFoundError:
        print(f"File not found: {sys.argv[1]}. Run from the project folder, for example "
              "python artefact/predict.py artefact/example_listing.json")
        sys.exit(1)
