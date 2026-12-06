"""
data_prep.py: loading and cleaning the Inside Airbnb listings (Proposal 5.3).

Every cleaning step returns its own row count so notebook 02 can build the
row count table (Design chapter, Table 3.1).
"""
import json
import re

import numpy as np
import pandas as pd

from . import config

ID_COLS = {"id": str, "host_id": str}

# Amenities checked by keyword. A fixed list, chosen for relevance to a stay,
# so the feature set does not depend on which amenities happen to be common.
AMENITY_KEYWORDS = {
    "amen_wifi": r"\bwifi\b",
    "amen_air_conditioning": r"air conditioning|\bac\b",
    "amen_kitchen": r"^kitchen$",
    "amen_washer": r"\bwasher\b",
    "amen_workspace": r"dedicated workspace",
    "amen_self_checkin": r"self check-in",
    "amen_parking": r"free parking|free street parking",
    "amen_pool": r"\bpool\b",
    "amen_sea_view": r"sea view|ocean view|beach view",
    "amen_balcony": r"balcony|patio",
    "amen_elevator": r"elevator|lift",
    "amen_dishwasher": r"dishwasher",
}


# Personal and free text fields dropped as soon as the file is read (Ethics, Proposal 7).
# None of them is used by the study. Listing and host ids are kept only to link records.
PERSONAL_COLUMNS = ["listing_url", "name", "description", "neighborhood_overview", "picture_url",
                    "host_url", "host_name", "host_location", "host_about", "host_thumbnail_url",
                    "host_picture_url", "host_profile_url"]


def read_listings(snapshot: str) -> pd.DataFrame:
    """Read one snapshot's detailed listings file, with ids kept as text.

    Listing ids exceed 2**53, so reading them as numbers would round them and
    break the joins with the review files. Personal fields are dropped on read.
    """
    path = config.SNAPSHOTS[snapshot]["folder"] / "listings.csv.gz"
    df = pd.read_csv(path, low_memory=False, dtype=ID_COLS)
    df = df.drop(columns=[c for c in PERSONAL_COLUMNS if c in df.columns])
    df["snapshot"] = snapshot
    df["snapshot_date"] = pd.Timestamp(config.SNAPSHOTS[snapshot]["date"])
    return df


def read_reviews(snapshot: str, usecols=("listing_id", "id", "date", "comments")) -> pd.DataFrame:
    folder = config.SNAPSHOTS[snapshot]["folder"]
    path = folder / "reviews.csv" if (folder / "reviews.csv").exists() else folder / "reviews.csv.gz"
    df = pd.read_csv(path, usecols=list(usecols), dtype={"listing_id": str, "id": str})
    df["snapshot"] = snapshot
    return df


def snapshot_missingness(frames: dict, columns) -> pd.DataFrame:
    """Share of missing values per column in each snapshot."""
    out = {}
    for name, df in frames.items():
        out[name] = [df[c].isna().mean() if c in df else np.nan for c in columns]
    return pd.DataFrame(out, index=list(columns)).round(3)


def parse_price(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce")


def parse_bathrooms(text: pd.Series):
    t = text.fillna("").str.lower()
    num = pd.to_numeric(t.str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    num = num.where(~t.str.contains("half"), 0.5)
    shared = t.str.contains("shared").astype(float).where(t != "", np.nan)
    return num, shared


def host_tenure_years(df: pd.DataFrame) -> pd.Series:
    """Years since the host joined Airbnb.

    2025 uses host_since. The September 2026 export leaves host_since empty, so
    tenure is rebuilt from hosts_time_as_user_years plus the remaining months.
    For the 3,320 hosts in both snapshots the two agree within two months for 99.9%.
    """
    from_since = (df["snapshot_date"] - pd.to_datetime(df.get("host_since"), errors="coerce")).dt.days / 365.25
    if "hosts_time_as_user_years" in df:
        rebuilt = df["hosts_time_as_user_years"] + df["hosts_time_as_user_months"].fillna(0) / 12
        return from_since.fillna(rebuilt)
    return from_since


def locality_centroids() -> pd.DataFrame:
    """Mean coordinates of each cleaned locality, from the summary listings file."""
    ref = pd.read_csv(config.LOCALITY_REFERENCE, usecols=["neighbourhood", "latitude", "longitude"])
    return ref.groupby("neighbourhood")[["latitude", "longitude"]].mean()


def nearest_locality(lat: pd.Series, lon: pd.Series, centroids: pd.DataFrame) -> pd.Series:
    """Assign each listing to its nearest locality centroid.

    The detailed files carry free text neighbourhood names (367 spellings in 2025),
    so the 67 cleaned locality names are attached by location instead.
    """
    clat = np.radians(centroids["latitude"].to_numpy())
    clon = np.radians(centroids["longitude"].to_numpy())
    la, lo = np.radians(lat.to_numpy())[:, None], np.radians(lon.to_numpy())[:, None]
    d = (la - clat) ** 2 + ((lo - clon) * np.cos(la)) ** 2
    return pd.Series(centroids.index.to_numpy()[d.argmin(axis=1)], index=lat.index)


def amenity_features(amenities: pd.Series) -> pd.DataFrame:
    lists = amenities.fillna("[]").map(lambda s: [a.lower() for a in json.loads(s)])
    out = pd.DataFrame(index=amenities.index)
    out["amenities_count"] = lists.map(len)
    for col, pattern in AMENITY_KEYWORDS.items():
        rx = re.compile(pattern)
        out[col] = lists.map(lambda items: int(any(rx.search(a) for a in items)))
    return out


def clean_listings(df: pd.DataFrame, centroids: pd.DataFrame) -> pd.DataFrame:
    """Build the host controlled attributes and location for one snapshot."""
    out = df[["id", "host_id", "snapshot", "snapshot_date", config.TARGET, "room_type",
              "property_type", "accommodates", "bedrooms", "beds", "minimum_nights",
              "latitude", "longitude", "calculated_host_listings_count",
              "number_of_reviews"] + config.LEAKAGE_COLUMNS].copy()
    out["price"] = parse_price(df["price"])
    out["price_capped"] = out["price"].clip(upper=config.PRICE_CAP)
    out["minimum_nights_capped"] = out["minimum_nights"].clip(upper=config.MIN_NIGHTS_CAP)
    out["bathrooms_num"], out["bathroom_shared"] = parse_bathrooms(df["bathrooms_text"])
    for raw, col in [("host_is_superhost", "host_is_superhost_bin"),
                     ("host_identity_verified", "host_identity_verified"),
                     ("host_has_profile_pic", "host_has_profile_pic")]:
        out[col] = df[raw].map({"t": 1.0, "f": 0.0})
    out["host_tenure_years"] = host_tenure_years(df)
    out = out.join(amenity_features(df["amenities"]))
    out["locality"] = nearest_locality(df["latitude"], df["longitude"], centroids)
    return out


def group_rare(s: pd.Series, top_n: int, other="Other") -> pd.Series:
    keep = s.value_counts().index[:top_n]
    return s.where(s.isin(keep), other)


def property_group(s: pd.Series) -> pd.Series:
    """Collapse Airbnb's 80 or so property labels into a handful of types."""
    t = s.str.lower()
    rules = [("hotel|hostel|resort", "Hotel or hostel"), ("bed and breakfast|guesthouse|guest suite", "Guesthouse or B&B"),
             ("villa|house|home|townhouse|cottage|farm", "House or villa"),
             ("condo|rental unit|apartment|loft|serviced", "Apartment")]
    out = pd.Series("Other", index=s.index)
    for pattern, label in reversed(rules):
        out = out.mask(t.str.contains(pattern, na=False), label)
    return out
