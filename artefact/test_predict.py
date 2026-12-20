"""
Tests for the artefact (Proposal 4: "tested on unseen and invalid inputs").

Run from the project folder:   python -m pytest artefact -q
The unseen listings are held out by notebook 08 before the final model is
fitted, and stored in the bundle under 'holdout'.
"""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from artefact.predict import InputError, load_bundle, predict  # noqa: E402

BUNDLE = load_bundle()
HOLDOUT = BUNDLE["holdout"]
USES_SENTIMENT = "sentiment_mean" in BUNDLE["numeric"]


def _listing(i=0):
    return HOLDOUT.iloc[i].to_dict()


# ── Unseen listings ───────────────────────────────────────────
def test_unseen_listing_returns_rating_in_range():
    assert 1 <= predict(_listing(0))["predicted_rating"] <= 5


def test_unseen_listings_are_not_in_training_data():
    assert not set(HOLDOUT["id"]) & set(BUNDLE["train_ids"])


def test_explanation_has_named_contributions():
    result = predict(_listing(1))
    assert len(result["explanation"]) > 0
    assert all(math.isfinite(e["contribution"]) for e in result["explanation"])


def test_holdout_error_is_reported():
    errors = [abs(predict(_listing(i))["predicted_rating"] - y)
              for i, y in enumerate(BUNDLE["holdout_target"][:25])]
    assert all(math.isfinite(e) for e in errors)


def test_missing_optional_value_is_imputed():
    listing = _listing(2)
    listing["host_tenure_years"] = None
    assert 1 <= predict(listing)["predicted_rating"] <= 5


@pytest.mark.skipif(not USES_SENTIMENT, reason="saved model uses attributes only")
def test_listing_without_reviews_uses_cold_start_fallback():
    listing = _listing(3)
    for c in ("sentiment_mean", "sentiment_std", "sentiment_neg_share"):
        listing.pop(c, None)
    result = predict(listing)
    assert result["cold_start_fallback"] is True
    assert 1 <= result["predicted_rating"] <= 5
    assert result["offer_based_estimate"] is None
    full = predict(_listing(3))
    assert full["cold_start_fallback"] is False
    assert 1 <= full["offer_based_estimate"] <= 5
    assert abs(full["predicted_rating"] - full["offer_based_estimate"] - full["difference_from_offer"]) < 0.002


def test_explanation_adds_up_to_the_prediction():
    result = predict(_listing(4), top_n=100)
    assert abs(result["base_value"] + result["all_contributions_sum"] - result["raw_prediction"]) < 0.01
    assert abs(result["raw_prediction"] + result["clipping_adjustment"] - result["predicted_rating"]) < 0.002


# ── Invalid inputs ────────────────────────────────────────────
def test_missing_field_is_rejected():
    listing = _listing(0)
    listing.pop("price_capped")
    with pytest.raises(InputError, match="Missing fields"):
        predict(listing)


def test_empty_required_field_is_rejected():
    listing = _listing(0)
    listing["price_capped"] = None
    with pytest.raises(InputError, match="cannot be empty"):
        predict(listing)


def test_text_in_numeric_field_is_rejected():
    listing = _listing(0)
    listing["accommodates"] = "four"
    with pytest.raises(InputError, match="must be a number"):
        predict(listing)


def test_negative_price_is_rejected():
    listing = _listing(0)
    listing["price_capped"] = -50
    with pytest.raises(InputError, match="outside the valid range"):
        predict(listing)


def test_location_outside_malta_is_rejected():
    listing = _listing(0)
    listing["latitude"] = 41.9   # Rome
    with pytest.raises(InputError, match="outside the valid range"):
        predict(listing)


@pytest.mark.skipif(not USES_SENTIMENT, reason="saved model uses attributes only")
def test_sentiment_outside_vader_scale_is_rejected():
    listing = _listing(0)
    listing["sentiment_mean"] = 1.7
    with pytest.raises(InputError, match="outside the valid range"):
        predict(listing)


def test_non_binary_flag_is_rejected():
    listing = _listing(0)
    listing["host_identity_verified"] = 3
    with pytest.raises(InputError, match="must be 0 or 1"):
        predict(listing)


def test_wrong_input_type_is_rejected():
    with pytest.raises(InputError):
        predict(["not", "a", "listing"])
