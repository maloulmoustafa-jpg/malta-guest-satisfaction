"""
features.py: the three feature sets of the ablation design (Proposal 5.1).

Every model is built on listing attributes, on sentiment and on both, with the
same rows and the same folds, so differences come from the features alone.

Only host controlled attributes and location are used. Airbnb's category ratings
are never used (config.LEAKAGE_COLUMNS), and anything recorded after the stay
(review counts, reviews per month, occupancy) is left out because the host does
not set it before booking.
"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

ATTRIBUTE_NUMERIC = [
    # the offer
    "price_capped", "accommodates", "bedrooms", "beds", "bathrooms_num",
    "bathroom_shared", "amenities_count", "minimum_nights_capped",
    # the host
    "host_is_superhost_bin", "host_identity_verified", "host_has_profile_pic",
    "host_tenure_years", "calculated_host_listings_count",
    # location
    "latitude", "longitude",
]
# Response rate and time, acceptance rate and instant booking are not used:
# the September 2026 export has no values for them (config.SNAPSHOT_GAP_COLUMNS).
ATTRIBUTE_CATEGORICAL = ["room_type", "property_type_grouped", "region_grouped"]

SENTIMENT_NUMERIC = ["sentiment_mean", "sentiment_std", "sentiment_neg_share"]


def amenity_columns(df):
    """Binary amenity flags built in data_prep (prefix 'amen_')."""
    return sorted(c for c in df.columns if c.startswith("amen_"))


def get_feature_set(name: str, df, drop=()):
    """Return (numeric, categorical) column lists for one feature set.

    name : 'attributes', 'sentiment' or 'combined'
    drop : columns to remove, e.g. config.SENSITIVITY_DROP for the superhost refit
    """
    attr_num = ATTRIBUTE_NUMERIC + amenity_columns(df)
    if name == "attributes":
        num, cat = attr_num, ATTRIBUTE_CATEGORICAL
    elif name == "sentiment":
        num, cat = SENTIMENT_NUMERIC, []
    elif name == "combined":
        num, cat = attr_num + SENTIMENT_NUMERIC, ATTRIBUTE_CATEGORICAL
    else:
        raise ValueError(f"Unknown feature set: {name}")

    num = [c for c in num if c not in drop]
    cat = [c for c in cat if c not in drop]
    leaked = [c for c in num + cat if c in config.LEAKAGE_COLUMNS or c == config.TARGET]
    assert not leaked, f"Leakage columns in feature set {name}: {leaked}"
    gaps = [c for c in num + cat if c in config.SNAPSHOT_GAP_COLUMNS]
    assert not gaps, f"Columns missing from one snapshot in feature set {name}: {gaps}"
    return num, cat


def build_preprocessor(numeric, categorical):
    """Median imputation and scaling for numbers, one hot coding for categories.

    Fitted inside each training fold by the model pipeline, so nothing from the
    test fold reaches the preprocessing.
    """
    transformers = [("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]), numeric)]
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
        ]), categorical))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def _short(step):
    """Short readable name for one preparation step."""
    name = type(step).__name__
    if name == "SimpleImputer":
        return f"fill {step.strategy}" if step.strategy != "constant" else f"fill '{step.fill_value}'"
    if name == "StandardScaler":
        return "scale (mean 0, sd 1)"
    if name == "OneHotEncoder":
        return f"one hot (rare levels merged)"
    return name


def describe_pipeline(pipe, numeric=None, categorical=None):
    """Plain table of every preparation step and the model, readable in any viewer.

    Works for a ColumnTransformer on its own or a Pipeline of preparation plus model.
    Output column counts are shown once the object has been fitted.
    """
    import pandas as pd
    from sklearn.pipeline import Pipeline
    prep = pipe.named_steps["prep"] if isinstance(pipe, Pipeline) else pipe
    model = pipe.named_steps.get("model") if isinstance(pipe, Pipeline) else None
    fitted = hasattr(prep, "transformers_")
    rows = []
    for name, branch, cols in (prep.transformers_ if fitted else prep.transformers):
        if name == "remainder":
            continue
        steps = branch.steps if hasattr(branch, "steps") else [(name, branch)]
        out = len(branch.get_feature_names_out(cols)) if fitted else None
        label = {"num": "numbers", "cat": "categories"}.get(name, name)
        rows.append({"part": f"preparation, {label}", "input columns": len(cols),
                     "steps in order": ", then ".join(_short(st) for _, st in steps), "output columns": out if out is not None else "set when fitted"})
    if model is not None:
        rows.append({"part": "model", "input columns": sum(r["output columns"] for r in rows if isinstance(r["output columns"], int)) or "all prepared columns",
                     "steps in order": type(model).__name__, "output columns": 1})
    return pd.DataFrame(rows).set_index("part")
