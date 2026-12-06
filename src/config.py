"""
config.py: every path, threshold and setting in one place.

Each value is linked to the proposal (Maloul_2515705_7CS075_Research_Proposal)
so the Design chapter can quote it and a reader can change it in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
MODELS = ROOT / "models"
CACHE = TABLES / "cache"   # finished results saved so a rerun can read them back
for _p in (PROCESSED, TABLES, FIGURES, MODELS, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# ── Snapshots (Proposal 6, Required Resources) ────────────────
# September 2025 against September 2026: same season, one year apart, three months
# after the 2026 short let rules began (15 June). The June 2026 snapshot (RAW / "2026-06")
# was replaced because it came only two weeks after the rules and in a different season.
SNAPSHOTS = {
    "2025-09": {"date": "2025-09-26", "folder": RAW / "2025-09"},
    "2026-09": {"date": "2026-09-21", "folder": RAW / "2026-09"},
}
SNAPSHOT_KEYS = list(SNAPSHOTS)
LOCALITY_REFERENCE = RAW / "2026-09" / "listings_summary.csv"  # cleaned locality names

# ── Reproducibility ───────────────────────────────────────────
SEED = 42

# ── Development switch ────────────────────────────────────────
# True while code is being developed: notebooks 05 to 08 use a small sample and
# budget. Set to False and rerun 05 to 08 before reporting any result.
FAST_MODE = False
FAST_N_LISTINGS = 3000

# ── Target and sample (Proposal 2, Aims; 5.3 and 5.4) ─────────
TARGET = "review_scores_rating"             # overall rating out of 5
SECOND_TARGET = "sentiment_mean"            # predicted from attributes only
MIN_ENGLISH_REVIEWS = 3                     # main threshold
RECHECK_ENGLISH_REVIEWS = 10                # robustness recheck
GROUP_COL = "id"                            # listing id, used to group folds

# ── Leakage (Proposal 5.3): parts of the overall rating ───────
LEAKAGE_COLUMNS = [
    "review_scores_accuracy", "review_scores_cleanliness", "review_scores_checkin",
    "review_scores_communication", "review_scores_location", "review_scores_value",
]
# Fields empty for every listing in the 2026 exports (checked in notebook 01)
SNAPSHOT_GAP_COLUMNS = [
    "host_since", "host_response_time", "host_response_rate",
    "host_acceptance_rate", "instant_bookable",
]
# Superhost status partly restates the rating (Gunter, 2018): refit without it
SENSITIVITY_DROP = ["host_is_superhost_bin"]

# ── Cleaning caps (Proposal 5.3) ──────────────────────────────
PRICE_CAP = 1000          # euro per night, fixed cap so extreme quotes do not dominate Ridge
MIN_NIGHTS_CAP = 365      # nights; Airbnb allows up to 1,125
TOP_LOCALITIES = 15       # other localities grouped as "Other"
TOP_PROPERTY_TYPES = 8

# ── Sentiment (Proposal 5.4) ──────────────────────────────────
NEGATIVE_COMPOUND = -0.05  # VADER's own negative cut off (Hutto and Gilbert, 2014)
SENTIMENT_BATCH = 20000    # reviews per batch, so a slow laptop can resume

# ── Validation and tests (Proposal 5.5) ───────────────────────
N_FOLDS = 5
N_REPEATS = 3
INNER_FOLDS = 3
N_ITER = 20
ALPHA = 0.05
RATING_BANDS = [(0.0, 4.5, "below 4.5"), (4.5, 4.75, "4.5 to 4.75"), (4.75, 5.01, "4.75 and above")]

# ── Explanation and stability (Proposal 5.6, H3) ──────────────
CORR_THRESHOLD = 0.7
SHAP_SAMPLE = 2000
STABILITY_TOP_K = 5
STABILITY_MIN_OVERLAP = 3

# Robustness checks (notebook 07) use one repeat of 5 folds: they are secondary
# analyses, while the hypothesis tests in notebook 05 keep all three repeats.
ROBUST_REPEATS = 1
RF_TREES = 200

FEATURE_SETS = ["attributes", "sentiment", "combined"]
MODEL_NAMES = ["ridge", "random_forest", "xgboost"]

if FAST_MODE:
    N_REPEATS_RUN, N_ITER_RUN, INNER_FOLDS_RUN, SHAP_SAMPLE_RUN, ROBUST_REPEATS_RUN = 1, 4, 2, 500, 1
else:
    N_REPEATS_RUN, N_ITER_RUN, INNER_FOLDS_RUN, SHAP_SAMPLE_RUN, ROBUST_REPEATS_RUN = N_REPEATS, N_ITER, INNER_FOLDS, SHAP_SAMPLE, ROBUST_REPEATS
