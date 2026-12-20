"""Notebooks 00 to 04: numbered steps, plain explanations and an end summary in each.

Every step has a header, an "In simple words" paragraph that a 10 year old or a business reader can follow,
and a "Technical note" that names the method and justifies the choice. Findings after each output and the
end summaries are written from the actual run (nb_findings.py).
"""
import re

import nbformat as nbf

try:
    from nb_findings import F
except ImportError:
    F = {}


def _fill(t):
    for k, v in F.items():
        t = t.replace("{{" + k + "}}", v)
    return re.sub(r"\{\{[a-z0-9_]+\}\}", "_Written after the run._", t)


def md(t):
    return nbf.v4.new_markdown_cell(_fill(t).strip())


def code(t):
    return nbf.v4.new_code_cell(t.strip())


def step(n, title, simple, tech):
    return md(f"## Step {n}. {title}\n\n**In simple words.** {simple}\n\n**Technical note.** {tech}")


def found(key):
    return md("{{" + key + "}}")


SETUP = """import sys, warnings
from pathlib import Path
PROJECT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "config.py").exists()), None)
if PROJECT is None:
    raise FileNotFoundError(f"The project folder was not found from {Path.cwd()}. Open this notebook from the notebooks "
                            "folder inside 3_Project_code/project, the folder that also holds src, data and results.")
sys.path.insert(0, str(PROJECT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from src import config, data_prep, sentiment, features, evaluation, explain, style
style.apply()
print("FAST_MODE =", config.FAST_MODE)"""


def setup_step(n=1):
    return [step(n, "Load the tools",
                 "The first step opens the toolbox before any work starts. It holds the code and the settings every notebook shares.",
                 "Imports the libraries and the project package `src`, where all paths, thresholds and cleaning functions "
                 "live, so every notebook prepares the data in exactly the same way."), code(SETUP), found("setup")]


def intro(title, purpose, objectives, steps, link):
    obj = "\n".join(f"{i}. {o}" for i, o in enumerate(objectives, 1))
    st = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    return md(f"# {title}\n\n**What this notebook is for.** {purpose}\n\n### Objectives\n\n{obj}\n\n"
              f"### Steps in this notebook\n\n{st}\n\n**Link to the study.** {link}")


B = {}

# ══════════════════════════════════════════════════════════════════════
B["00_project_setup"] = [
    md("""# Explainable Prediction of Guest Satisfaction in Malta's Short Let Market

## Combining Review Sentiment and Listing Attributes to Predict and Explain Airbnb Ratings

---

### Project Overview

**Student.** Mustafa Robert Maloul, 2515705 <br>
**Module.** 7CS077 Dissertation, University of Wolverhampton <br>
**Purpose.** A computer model that guesses a Malta listing's star rating from what the host offers and what guests
write, explains each guess, and checks whether the reasons stayed the same after the 2026 short let rules.

---

### Table of Contents

| Notebook | What happens there |
|---|---|
| 00 Project setup | The business problem, the questions, the hypotheses and the tools |
| 01 Initial Data Analysis | Checking the data can be trusted |
| 02 Exploratory Data Analysis | Looking for patterns between listings and ratings |
| 03 Sentiment analysis | Scoring how happy each English review sounds |
| 04 Feature engineering and preprocessing | Getting the data ready for the models |
| 05 Modelling and ablation | Testing H1 and H2 |
| 06 and 06b SHAP | Testing H3 and comparing models |
| 07 and 07b Robustness | Checking the results hold in other setups |
| 08 Artefact | Building and testing the prediction tool |"""),
    md("""## Part A. The Business Problem

### A1. Core challenge

**In simple words.** Guests choose places to stay partly by their star rating. In Malta almost every listing has
between 4.5 and 5 stars, so it is hard for a host to know what makes one listing better than another.

* **Lost bookings.** A small drop in stars moves a listing down the search results, even when it still looks "good".
* **Too many reviews to read.** There are hundreds of thousands of reviews, far too many for anyone to read.
* **New rules.** Malta's new short let rules began on 15 June 2026, and nobody yet knows if guests now care about
  different things.

### A2. Who cares about this

* **Hosts and property managers** want to know which changes will improve their rating.
* **The platform** wants to spot listings that may give guests a poor stay.
* **Tourism policy makers** want to know what makes guests happy as the market adjusts to new rules.

### A3. Business impact

* **Hosts** can spend money and effort on the changes that matter most.
* **The platform** can help weak listings early, before guests have bad stays.
* **Policy makers** can see whether guest priorities change after the new rules."""),
    md("""## Part B. How the Study Works

### B1. The main task

**In simple words.** The computer looks at thousands of listings and learns how their details and reviews link to
their star rating. Then it guesses the rating of listings it has not seen, and the study checks how close the guesses are.

**Technical note.** This is a regression task, because the rating is a number on a scale rather than a category.
Three models are compared, Ridge regression (a simple straight line model), Random Forest and XGBoost (both built from
many decision trees). Each model is trained on listing attributes only, sentiment only and both, using the same rows,
which is called an ablation design.

### B2. How the guesses are judged

| Measure | In simple words | Technical note |
|---|---|---|
| RMSE | How far off the guesses are, with big misses counting extra | Root mean squared error, the main measure |
| MAE | How far off a typical guess is, in stars | Mean absolute error |
| R squared | How much of the difference between listings the model explains | 1 means everything, 0 means nothing |
| Error by rating band | How well the model does on weak, middle and strong listings | Stops good results on 5 star listings hiding poor results elsewhere |

### B3. Fair testing

**In simple words.** The model is always tested on listings it did not learn from, like a quiz with new questions.
This is repeated many times with different splits, and only differences that are too big to be luck are trusted.

**Technical note.** Five fold cross validation repeated three times, grouped so a listing never appears in both the
training and the test part, with model settings tuned inside each training part. Differences are tested with the
corrected resampled t test (Nadeau and Bengio, 2003) at the 5% level.

### B4. Explaining the guesses

**In simple words.** For every guess, the model shows which details pushed the rating up or down.

**Technical note.** SHAP values (Lundberg and Lee, 2017), with features that move together grouped into one."""),
    md("""## Part C. Formal Hypotheses

### H1. Listing details can predict the rating

> * H₀. A model using listing details is no better than always guessing the average rating.
> * H₁. A model using listing details makes significantly smaller errors than the average.

**In simple words.** Can price, size, amenities and host information say anything about the stars?

### H2. Adding what guests write makes the guesses better

> * H₀. Using reviews and listing details together is no better than listing details alone.
> * H₁. Using both makes significantly smaller errors than listing details alone.

**In simple words.** Do reviews add something that listing details miss?

### H3. The most important reasons stay the same across the two years

> * H₀. Fewer than three of the top five reasons are the same in September 2025 and September 2026.
> * H₁. At least three of the top five reasons are the same.

**In simple words.** Did the new rules change what makes guests happy?

### Hypothesis testing plan

| Hypothesis | Comparison | Test | Success if |
|---|---|---|---|
| H1 | Listing details vs the average | Corrected resampled t test | p < 0.05 for each model |
| H2 | Both vs listing details | Corrected resampled t test | p < 0.05 for each model |
| H3 | Top 5 reasons, 2025 vs 2026 | Top 5 overlap of SHAP rankings | 3 or more shared |"""),
    md("""## Part D. Target Variable and Data

### D1. Target

**In simple words.** The value the models try to guess is the overall star rating out of 5 shown on each listing.

**Technical note.** `review_scores_rating`. For one check in notebook 07 the rating is also turned into a yes or no
question, above or below the middle (median) rating.

### D2. Data sources

| File | Used? | Reason |
|---|---|---|
| `listings.csv.gz` (detailed) | Yes | Listing details and the rating |
| `reviews.csv` / `reviews.csv.gz` | Yes | Review text for sentiment scores |
| `listings_summary.csv` | Yes | The 67 cleaned place names |
| `calendar.csv.gz` | No | It shows future availability, mixes bookings with dates hosts blocked, and is partly caused by ratings |

The data comes from Inside Airbnb for 26 September 2025 and 21 September 2026, the same time of year one year apart."""),
    *setup_step(1),
    step(2, "Record the software versions",
         "This step records which version of each tool was used, like noting the edition of a recipe book.",
         "Saves `environment_versions.csv`, because results can change slightly between library versions."),
    code("""import platform, sklearn, xgboost, shap, scipy, langid, vaderSentiment
versions = pd.DataFrame({"package": ["python", "pandas", "numpy", "scikit-learn", "xgboost", "shap", "scipy", "langid", "vaderSentiment"],
    "version": [platform.python_version(), pd.__version__, np.__version__, sklearn.__version__, xgboost.__version__,
                shap.__version__, scipy.__version__, getattr(langid, "__version__", "1.1.6"), "3.3.2"]})
versions.to_csv(config.TABLES / "environment_versions.csv", index=False)
versions"""),
    found("versions"),
    step(3, "Save the fixed rules",
         "This step records every rule before any results are seen, so nobody can change the rules later to get a nicer answer.",
         "Copies every threshold from `config.py` into `proposal_settings.csv`. Each value was fixed in the proposal."),
    code("""settings = {k: getattr(config, k) for k in ["SEED", "TARGET", "MIN_ENGLISH_REVIEWS", "RECHECK_ENGLISH_REVIEWS",
    "PRICE_CAP", "MIN_NIGHTS_CAP", "RF_TREES", "ROBUST_REPEATS", "NEGATIVE_COMPOUND", "N_FOLDS", "N_REPEATS", "INNER_FOLDS", "N_ITER", "ALPHA",
    "CORR_THRESHOLD", "SHAP_SAMPLE", "STABILITY_TOP_K", "STABILITY_MIN_OVERLAP"]}
pd.Series(settings, name="value").to_frame().to_csv(config.TABLES / "proposal_settings.csv")
pd.Series(settings, name="value").to_frame()"""),
    found("settings"),
    md("""## Notebook Summary

{{sum00}}"""),
]

# ══════════════════════════════════════════════════════════════════════
B["01_data_ingestion"] = [
    intro("01 Initial Data Analysis (IDA)",
          "Before any answer can be trusted, this notebook checks that the data itself is correct, complete and usable.",
          ["Load both snapshots and confirm they cover the same season.",
           "Find numbers stored as text, identifiers that could break, duplicates and missing values.",
           "Explain why each gap exists and decide how to treat it.",
           "Check the shape of every number column, including skewness and normality, to choose suitable tests.",
           "Check that values are consistent and mean the same thing in both years.",
           "Check the review files can be linked to listings."],
          ["Load the tools", "Load the listings", "Check data types", "Compare columns across years",
           "List every column by type and role",
           "Check listing ids", "Look for duplicates", "Measure missing values", "Explain missing ratings",
           "Explain fields empty in 2026", "Rebuild host experience", "Check missing prices",
           "Check for impossible values", "Check the shape of the rating", "Check the shape of the number columns",
           "Check columns that hardly change", "Check that price means the same in both years", "Count categories",
           "Check the review files", "Check dates and counts agree", "Save the combined data"],
          "Objective 2 (prepare the data)."),
    *setup_step(1),
    step(2, "Load the listings",
         "This step opens the two lists of Malta listings, one from September 2025 and one from September 2026.",
         "Reads the detailed listings file of each snapshot with listing and host ids kept as text. Host names, profile "
         "links, photos and free text descriptions are dropped as soon as the file is read (`data_prep.PERSONAL_COLUMNS`), "
         "as stated in the ethics form. None of them is used by the study."),
    code("""listings = {s: data_prep.read_listings(s) for s in config.SNAPSHOTS}
for s, df in listings.items():
    print(f"{s}: {df.shape[0]:,} listings x {df.shape[1]} columns, scraped {df['last_scraped'].min()} to {df['last_scraped'].max()}")
a, b = listings[config.SNAPSHOT_KEYS[0]], listings[config.SNAPSHOT_KEYS[1]]
print("Personal columns left after reading:", [c for c in data_prep.PERSONAL_COLUMNS if c in a.columns or c in b.columns])
a.head(3).T.head(30)"""),
    found("load"),
    step(3, "Check data types",
         "Some numbers are written like words, for example a price with a dollar sign. The computer cannot add those up "
         "until they are turned back into numbers.",
         "Counts the data type of every column and shows sample values of text coded fields that are parsed later in "
         "`data_prep.py`."),
    code("""print("Data types (2025):", a.dtypes.astype(str).value_counts().to_dict())
print("Data types (2026):", b.dtypes.astype(str).value_counts().to_dict())
text_coded = ["price", "bathrooms_text", "amenities", "host_since", "host_is_superhost", "host_identity_verified",
              "host_has_profile_pic", "host_response_rate", "instant_bookable"]
pd.DataFrame({c: [a[c].dropna().astype(str).iloc[0][:60] if a[c].notna().any() else "all empty",
                  b[c].dropna().astype(str).iloc[0][:60] if b[c].notna().any() else "all empty"] for c in text_coded},
             index=config.SNAPSHOT_KEYS).T"""),
    found("dtypes"),
    step(4, "Compare columns across years",
         "This step checks that both years have the same columns. If a column only exists in one year, the computer could learn to "
         "spot the year instead of learning what guests like.",
         "Lists columns present in only one snapshot."),
    code("""only_a, only_b = sorted(set(a.columns) - set(b.columns)), sorted(set(b.columns) - set(a.columns))
print("Only in 2025:", only_a)
print("Only in 2026:", only_b)"""),
    found("columns"),
    step(5, "List every column by type and role",
         "Before cleaning anything, this step sorts every column into a kind (a number, a count, a yes or no answer, a "
         "category, a date, text and so on) and says what the study does with it. The kind decides how gaps are filled and "
         "how categories are turned into numbers later.",
         "Each raw column is given a data type (continuous number, whole number count, binary, nominal category with no "
         "natural order, ordinal category with a natural order, number stored as text, list or JSON, date, identifier, empty) "
         "and a role (model input source, target, excluded with the reason). Types are assigned by explicit rules below "
         "rather than by pandas dtypes alone, since prices and rates arrive as text and flags arrive as `t` and `f`. Saved "
         "to `ida_column_types.csv`."),
    code("""cols = sorted(set(a.columns) | set(b.columns))
both = pd.concat([a, b], ignore_index=True)
IDS = {"id", "host_id", "scrape_id", "host_profile_id", "region_id"}
DATES = {"last_scraped", "calendar_last_scraped", "last_searched", "first_review", "last_review", "host_since",
         "price_quote_checkin_date", "price_quote_checkout_date", "snapshot_date"}
BINARY = {"host_is_superhost", "host_has_profile_pic", "host_identity_verified", "has_availability", "instant_bookable"}
NOMINAL = {"room_type", "property_type", "neighbourhood", "host_neighbourhood", "region_name", "source", "snapshot"}
ORDINAL = {"host_response_time"}  # within an hour < within a few hours < within a day < a few days or more
AS_TEXT = {"price", "host_response_rate", "host_acceptance_rate", "bathrooms_text"}
LISTS = {"amenities", "price_quote_raw", "host_verifications"}
SOURCES = {"accommodates", "bedrooms", "beds", "bathrooms_text", "amenities", "minimum_nights", "price", "host_is_superhost",
           "host_identity_verified", "host_has_profile_pic", "host_since", "hosts_time_as_user_years",
           "hosts_time_as_user_months", "calculated_host_listings_count", "latitude", "longitude", "room_type", "property_type"}
POST_STAY = ("availability", "number_of_reviews", "reviews_per_month", "estimated_", "first_review", "last_review")

def kind(c):
    x = both[c].dropna()
    if x.empty: return "empty"
    if c in IDS: return "identifier"
    if c in DATES: return "date"
    if c in BINARY: return "binary (t or f)"
    if c in ORDINAL: return "ordinal category"
    if c in NOMINAL: return "nominal category"
    if c in AS_TEXT: return "number stored as text"
    if c in LISTS: return "list or JSON"
    return "count (whole numbers)" if np.allclose(x, np.round(x)) else "continuous number"

def role(c):
    if c == config.TARGET: return "target"
    if c in config.LEAKAGE_COLUMNS: return "excluded, category score given with the rating"
    if c in config.SNAPSHOT_GAP_COLUMNS: return "excluded, empty in 2026"
    if c in SOURCES: return "model input source"
    if c.startswith(POST_STAY): return "excluded, recorded after stays"
    if both[c].isna().all(): return "excluded, empty"
    return "not used, duplicate, technical or not set by the host"

types = pd.DataFrame({"column": cols})
types["type"] = types["column"].map(kind)
types["role"] = types["column"].map(role)
types["distinct values"] = [both[c].nunique() for c in cols]
types["share missing"] = [both[c].isna().mean() for c in cols]
types.to_csv(config.TABLES / "ida_column_types.csv", index=False)
print(f"{len(cols)} columns in total (after dropping personal fields)")
display(pd.crosstab(types["type"], types["role"], margins=True, margins_name="total"))
types[types.role.isin(["model input source", "target"])].round(3)"""),
    found("column_types"),
    step(6, "Check listing ids",
         "Every listing has a long id number, like a passport number. If the computer rounds it, reviews get attached "
         "to the wrong listing.",
         "Counts ids above 2^53, the largest whole number a standard decimal can store exactly, and how many change when "
         "read as numbers. Spreadsheet programs round such ids, so the original CSV files are used."),
    code("""big = a["id"].astype(int) > 2**53
rounded = a.loc[big, "id"].astype(float).astype("int64").astype(str) != a.loc[big, "id"]
print(f"Ids above 2^53 (2025): {big.sum():,} of {len(a):,}")
print(f"Of those, ids that change when read as numbers: {rounded.sum():,}")
print("Example:", a.loc[big, "id"].iloc[0], "->", f"{float(a.loc[big, 'id'].iloc[0]):.0f}")"""),
    found("ids"),
    step(7, "Look for duplicates",
         "This step checks that nothing is counted twice, and how many listings appear in both years.",
         "Checks duplicated rows and ids within each snapshot and the overlap between snapshots. The overlap decides "
         "how the data must be split for testing."),
    code("""for s, df in listings.items():
    print(f"{s}: duplicate rows {df.duplicated(subset=[c for c in df.columns if c not in ('snapshot','snapshot_date')]).sum()}, duplicate ids {df['id'].duplicated().sum()}")
both = set(a["id"]) & set(b["id"])
print(f"Listings in both snapshots: {len(both):,} ({len(both)/len(a):.1%} of 2025, {len(both)/len(b):.1%} of 2026)")
print(f"Listings only in 2025 (left): {len(set(a['id']) - both):,}. Only in 2026 (new): {len(set(b['id']) - both):,}")"""),
    found("dups"),
    step(8, "Measure missing values",
         "This step counts the empty boxes in every column, like finding blank answers on a form.",
         "Calculates the share of missing values per column and snapshot and charts the top 35."),
    code("""miss = pd.DataFrame({s: df.isna().mean() for s, df in listings.items()}).fillna(1.0)
miss = miss[(miss > 0).any(axis=1)].sort_values(config.SNAPSHOT_KEYS[1], ascending=False)
print(f"Columns with any missing values: {len(miss)}")
fig, ax = plt.subplots(figsize=(8, 9))
top = miss.head(35)[::-1]
y = np.arange(len(top))
ax.barh(y - 0.2, top[config.SNAPSHOT_KEYS[0]], height=0.4, label="September 2025", color="#3B6EA8")
ax.barh(y + 0.2, top[config.SNAPSHOT_KEYS[1]], height=0.4, label="September 2026", color="#C07A2C")
ax.set_yticks(y, top.index); ax.set(xlabel="Share missing", title="Missing values by column")
ax.legend(); style.save(fig, config.FIGURES / "ida_missing_values.png"); plt.show()
miss.round(3).head(35)"""),
    found("missing"),
    step(9, "Explain missing ratings",
         "This step checks whether listings without stars are simply listings nobody has reviewed yet.",
         "Cross checks missing `review_scores_rating` against `number_of_reviews` equal to 0. If they match, the gap is "
         "structural and must not be filled in."),
    code("""for s, df in listings.items():
    no_rating = df[config.TARGET].isna()
    no_reviews = df["number_of_reviews"] == 0
    print(f"{s}: missing rating {no_rating.sum():,}, of which zero reviews {(no_rating & no_reviews).sum():,}, "
          f"rated but zero reviews {(~no_rating & no_reviews).sum()}")"""),
    found("miss_rating"),
    step(10, "Explain fields empty in 2026",
         "Some host details were left completely blank in the 2026 file. A blank column carries no information, so it cannot be used.",
         "Shows the missing share of the fields in `config.SNAPSHOT_GAP_COLUMNS` and saves `snapshot_missingness.csv`."),
    code("""check = config.SNAPSHOT_GAP_COLUMNS + ["host_is_superhost", "bedrooms", "beds", "bathrooms_text", "price", config.TARGET]
gaps = data_prep.snapshot_missingness(listings, check)
gaps.to_csv(config.TABLES / "snapshot_missingness.csv")
gaps"""),
    found("gaps"),
    step(11, "Rebuild host experience",
         "The 2026 file lost the date each host joined, but it says how many years and months they have been on Airbnb. "
         "Both ways are checked to give the same answer before it is used.",
         "Compares tenure from `host_since` (2025) with `hosts_time_as_user_years` plus months (2026) for hosts in both."),
    code("""h = a.drop_duplicates("host_id")[["host_id", "host_since"]].merge(
    b.drop_duplicates("host_id")[["host_id", "hosts_time_as_user_years", "hosts_time_as_user_months"]], on="host_id")
from_since = (pd.Timestamp(config.SNAPSHOTS[config.SNAPSHOT_KEYS[1]]["date"]) - pd.to_datetime(h["host_since"])).dt.days / 365.25
rebuilt = h["hosts_time_as_user_years"] + h["hosts_time_as_user_months"] / 12
agree = ((from_since - rebuilt).abs() * 12 <= 2).mean()
print(f"Hosts in both snapshots: {len(h):,}. Rebuilt tenure within two months of host_since: {agree:.1%}")"""),
    found("tenure"),
    step(12, "Check missing prices",
         "Some 2026 listings have no price. This step checks whether those listings are different in some way, because filling "
         "in a typical price could then mislead the computer.",
         "Compares the missing price rate by room type, and the ratings of listings with and without a price using the "
         "Mann Whitney U test, which compares two groups without assuming a bell shaped distribution."),
    code("""bp = b.assign(price_missing=b["price"].isna())
print("Share missing price by room type (2026):")
print(bp.groupby("room_type")["price_missing"].mean().round(3).to_string())
r_miss = bp.loc[bp.price_missing, config.TARGET].dropna()
r_have = bp.loc[~bp.price_missing, config.TARGET].dropna()
u = stats.mannwhitneyu(r_miss, r_have)
print(f"Median rating, missing price {r_miss.median():.2f} (n={len(r_miss):,}) vs priced {r_have.median():.2f} (n={len(r_have):,}). "
      f"Mann-Whitney p = {u.pvalue:.4f}")"""),
    found("price_missing"),
    step(13, "Check for impossible values",
         "This step looks for things that cannot be true, like a listing in the sea, and things that are possible but extreme, "
         "like a price of 80,000 euro a night.",
         "Checks coordinates against Malta's bounding box, ranges of guests and ratings, and counts prices and minimum "
         "stays above the caps fixed in the proposal."),
    code("""rows = []
for s, df in listings.items():
    price = data_prep.parse_price(df["price"])
    rows.append({"snapshot": s,
        "outside Malta box": int(((df.latitude < 35.75) | (df.latitude > 36.1) | (df.longitude < 14.15) | (df.longitude > 14.6)).sum()),
        "accommodates range": f"{df.accommodates.min()} to {df.accommodates.max()}",
        "rating range": f"{df[config.TARGET].min()} to {df[config.TARGET].max()}",
        "price range (euro)": f"{price.min():,.0f} to {price.max():,.0f}",
        "price above 1,000": int((price > config.PRICE_CAP).sum()),
        "minimum nights above 365": int((df.minimum_nights > config.MIN_NIGHTS_CAP).sum()),
        "zero bedrooms": int((df.bedrooms == 0).sum()),
        "zero beds": int((df.beds == 0).sum())})
pd.DataFrame(rows).set_index("snapshot").T"""),
    found("validity"),
    step(14, "Check the shape of the rating",
         "This step draws how the star ratings are spread and asks whether they follow the familiar bell shape. "
         "Many common tests assume that bell shape, so the answer decides which tests can be trusted later.",
         "Skewness measures lopsidedness (0 is symmetric, below minus 1 is strongly skewed to the left). Excess kurtosis "
         "measures how heavy the tails are (0 for a normal curve). The D'Agostino and Pearson K² test checks normality "
         "and suits large samples, unlike the Shapiro Wilk test, which is limited to about 5,000 values. A quantile "
         "plot (QQ plot) compares the ratings with a normal curve, and points that leave the straight line show where "
         "they differ."),
    code("""rows = []
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (s, df) in zip(axes[:2], listings.items()):
    y = df[config.TARGET].dropna()
    k2 = stats.normaltest(y)
    rows.append({"snapshot": s, "rated listings": len(y), "mean": y.mean(), "median": y.median(), "skew": stats.skew(y),
                 "excess kurtosis": stats.kurtosis(y), "K2 statistic": k2.statistic, "p": k2.pvalue})
    ax.hist(y, bins=np.arange(1, 5.05, 0.05), color="#3B6EA8")
    ax.set(title=f"Rating, {s}", xlabel="Overall rating", ylabel="Listings")
y_all = pd.concat([df[config.TARGET] for df in listings.values()]).dropna()
stats.probplot(y_all, dist="norm", plot=axes[2]); axes[2].set_title("Ratings against a normal curve (QQ plot)")
plt.tight_layout(); style.save(fig, config.FIGURES / "ida_rating_shape.png"); plt.show()
rating_shape = pd.DataFrame(rows).set_index("snapshot")
rating_shape.to_csv(config.TABLES / "ida_rating_shape.csv")
rating_shape.round(4)"""),
    found("rating_shape"),
    step(15, "Check the shape of the number columns",
         "This step does the same for every number column, such as price, guests and minimum stay. Some columns have a "
         "few enormous values that pull the average far away from the typical listing.",
         "Skewness, excess kurtosis and the share of zeros for each column, with a shape label (roughly symmetric "
         "below 0.5 in absolute skew, moderate up to 1, heavy above 1). The skew after log(1 + x) shows whether a log "
         "transform would even the shape out. Counts are drawn on a log scale so the long tails are visible. Number of "
         "reviews is shown for context only, as it is not a model input."),
    code("""import json
both_years = pd.concat(listings.values(), ignore_index=True)
nums = pd.DataFrame({
    "price": data_prep.parse_price(both_years["price"]), "accommodates": both_years["accommodates"],
    "bedrooms": both_years["bedrooms"], "beds": both_years["beds"],
    "bathrooms": data_prep.parse_bathrooms(both_years["bathrooms_text"])[0],
    "amenities_count": both_years["amenities"].fillna("[]").map(lambda t: len(json.loads(t))),
    "minimum_nights": both_years["minimum_nights"], "host_listings_count": both_years["calculated_host_listings_count"],
    "number_of_reviews": both_years["number_of_reviews"]})
def shape_label(sk):
    return "roughly symmetric" if abs(sk) < 0.5 else "moderate skew" if abs(sk) < 1 else "heavy skew"
rows = []
for c in nums:
    x = nums[c].dropna()
    rows.append({"column": c, "n": len(x), "median": x.median(), "max": x.max(), "skew": stats.skew(x),
                 "excess kurtosis": stats.kurtosis(x), "share zero": (x == 0).mean(),
                 "skew after log(1 + x)": stats.skew(np.log1p(x)), "shape": shape_label(stats.skew(x))})
num_shape = pd.DataFrame(rows).set_index("column")
num_shape.to_csv(config.TABLES / "ida_numeric_shape.csv")
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for ax, c in zip(axes.flat, nums):
    x = nums[c].dropna()
    ax.hist(x, bins=50, color="#3B6EA8", log=True); ax.set_title(f"{c} (skew {stats.skew(x):.1f})", fontsize=10)
fig.suptitle("Number columns, both snapshots (counts on a log scale)")
plt.tight_layout(); style.save(fig, config.FIGURES / "ida_numeric_shape.png"); plt.show()
num_shape.round(3)"""),
    found("numeric_shape"),
    step(16, "Check columns that hardly change",
         "A column where nearly every listing gives the same answer cannot tell listings apart, a bit like asking "
         "every guest whether the listing had a roof.",
         "Flags columns that are empty, hold a single value, or have more than 95% of rows on one value (near zero "
         "variance), in each snapshot, and marks which of them are model inputs."),
    code("""rows = []
for s, df in listings.items():
    for c in df.columns.drop(["snapshot", "snapshot_date"]):
        v = df[c].value_counts(normalize=True)
        if len(v) <= 1 or v.iloc[0] > 0.95:
            rows.append({"snapshot": s, "column": c, "distinct values": len(v),
                         "share of top value": v.iloc[0] if len(v) else np.nan, "share missing": df[c].isna().mean(),
                         "model input": c in features.ATTRIBUTE_NUMERIC})
flat = pd.DataFrame(rows)
flat.to_csv(config.TABLES / "ida_near_constant.csv", index=False)
print("Flagged columns per snapshot:", flat.groupby("snapshot").size().to_dict())
print("Model inputs among them:", sorted(flat.loc[flat["model input"], "column"].unique()))
flat.sort_values(["model input", "column"], ascending=[False, True]).round(3)"""),
    found("near_constant"),
    step(17, "Check that price means the same in both years",
         "Prices can only be compared across years if they were measured the same way. This step checks the price of "
         "the same listings in both years and looks at how the 2026 price was collected.",
         "The 2026 export adds `price_quote_*` columns, which record a quote for a specific stay. The step compares "
         "each shared listing's 2026 price with its 2025 price, checks the 2026 price against the quoted price per "
         "night, and measures the gap between the two price distributions with the Kolmogorov Smirnov (KS) statistic, "
         "the largest gap between the two cumulative distributions (0 means identical, 1 means no overlap)."),
    code("""pa, pb = data_prep.parse_price(a["price"]), data_prep.parse_price(b["price"])
print(f"Median price per night, 2025 {pa.median():.0f} euro, 2026 {pb.median():.0f} euro")
same = a[["id", "price"]].merge(b[["id", "price"]], on="id", suffixes=("_2025", "_2026"))
ratio = (data_prep.parse_price(same["price_2026"]) / data_prep.parse_price(same["price_2025"])).dropna()
print(f"Same listing in both years ({len(ratio):,} with both prices). 2026 price divided by 2025 price, median {ratio.median():.2f}, "
      f"middle half {ratio.quantile(0.25):.2f} to {ratio.quantile(0.75):.2f}")
print("Price quote columns only in 2026:", [c for c in b.columns if c.startswith("price_quote")])
quote_in = pd.to_datetime(b["price_quote_checkin_date"])
nights = (pd.to_datetime(b["price_quote_checkout_date"]) - quote_in).dt.days
print(f"2026 quotes start {quote_in.min():%d %b %Y} to {quote_in.max():%d %b %Y}, {quote_in.dt.month.isin([9, 10]).mean():.0%} in "
      f"September or October, median stay {nights.median():.0f} nights")
ppn = data_prep.parse_price(b["price_quote_price_per_night"]); both_known = pb.notna() & ppn.notna()
print(f"2026 price equal to the quoted price per night: {np.isclose(pb[both_known], ppn[both_known]).mean():.1%} of listings with both")
ks = stats.ks_2samp(pa.dropna(), pb.dropna())
print(f"Kolmogorov Smirnov statistic {ks.statistic:.3f}, p = {ks.pvalue:.2g}")"""),
    found("price_definition"),
    step(18, "Count categories",
         "This step counts how many different answers each label column has. Sixty different property types is too many to use "
         "as they are, so they will need grouping.",
         "Counts distinct values per categorical field. High cardinality decides grouping before one hot encoding."),
    code("""for col in ["room_type", "property_type", "neighbourhood", "host_response_time", "host_verifications"]:
    print(f"{col}: 2025 {a[col].nunique()} values, 2026 {b[col].nunique()} values")
print()
print(a["room_type"].value_counts().to_string())"""),
    found("cardinality"),
    step(19, "Check the review files",
         "This step checks that each review belongs to a real listing, that no review is counted twice, and how many reviews appear "
         "in both years' files.",
         "Inside Airbnb review files are cumulative, so the 2026 file repeats most 2025 reviews. Reviewer names are not "
         "loaded at all."),
    code("""reviews = {s: data_prep.read_reviews(s, usecols=("listing_id", "id", "date", "comments")) for s in config.SNAPSHOTS}
for s, r in reviews.items():
    orphan = ~r["listing_id"].isin(listings[s]["id"])
    print(f"{s}: {len(r):,} reviews, empty comments {r['comments'].isna().sum()}, repeated ids {r['id'].duplicated().sum()}, "
          f"dates {r['date'].min()} to {r['date'].max()}, reviews with no matching listing {orphan.sum():,}")
shared = set(reviews[config.SNAPSHOT_KEYS[0]]["id"]) & set(reviews[config.SNAPSHOT_KEYS[1]]["id"])
all_rows = sum(len(r) for r in reviews.values())
print(f"Reviews in both files: {len(shared):,}. Review rows {all_rows:,}, unique reviews {all_rows - len(shared):,}")
per_listing = reviews[config.SNAPSHOT_KEYS[1]].groupby("listing_id").size()
print("Reviews per listing (2026):", per_listing.describe().round(1).to_dict())"""),
    found("reviews"),
    step(20, "Check dates and counts agree",
         "Some details must agree with each other. A first review cannot come after the last one, no review can be "
         "dated after the data was collected, and the review count shown on a listing should match the reviews in the file.",
         "Cross field consistency checks on review dates, host start dates, bedrooms and beds against guest capacity, and "
         "`number_of_reviews` against the rows in each snapshot's review file. Dates are compared with each "
         "snapshot's last scrape date, since the 2026 scrape ran from 22 to 24 September."),
    code("""rows = []
for s, df in listings.items():
    scraped = pd.to_datetime(df["last_scraped"]).max()
    first, last = pd.to_datetime(df["first_review"]), pd.to_datetime(df["last_review"])
    counted = reviews[s].groupby("listing_id").size().reindex(df["id"]).fillna(0).to_numpy()
    rows.append({"snapshot": s,
        "first review after last review": int((first > last).sum()),
        "last review after the scrape": int((last > scraped).sum()),
        "review rows dated after the scrape": int((pd.to_datetime(reviews[s]["date"]) > scraped).sum()),
        "host joined after first review": int((pd.to_datetime(df["host_since"], errors="coerce") > first).sum()),
        "bedrooms more than guests": int((df["bedrooms"] > df["accommodates"]).sum()),
        "beds more than twice guests": int((df["beds"] > 2 * df["accommodates"]).sum()),
        "review count matches review file": f"{(counted == df['number_of_reviews'].to_numpy()).mean():.1%}"})
consistency = pd.DataFrame(rows).set_index("snapshot").T
consistency.to_csv(config.TABLES / "ida_consistency.csv")
consistency"""),
    found("consistency"),
    step(21, "Save the combined data",
         "Both years are saved in one file so the next notebooks start from exactly the same copy.",
         "Writes `listings_raw.parquet`."),
    code("""all_reviews = pd.concat([data_prep.read_reviews(s, usecols=("listing_id", "id", "date")) for s in config.SNAPSHOTS])
print(f"Review rows: {len(all_reviews):,}. Unique reviews: {all_reviews['id'].nunique():,}")
pd.concat(listings.values(), ignore_index=True).to_parquet(config.PROCESSED / "listings_raw.parquet", index=False)"""),
    found("ida_save"),
    md("""## Notebook Summary

{{sum01}}"""),
]

# ══════════════════════════════════════════════════════════════════════
B["02_cleaning_and_eda"] = [
    intro("02 Exploratory Data Analysis (EDA)",
          "This notebook looks for patterns. Which kinds of listings get higher or lower stars, and are there any warning signs in "
          "the data, such as extreme values or columns that give the answer away?",
          ["Understand how ratings are spread.", "Find extreme values and decide what to do with them.",
           "Measure how each listing detail relates to the rating (early evidence for H1).",
           "Check which details move together, and remove details that leak the answer.",
           "Get an early look at whether patterns stayed the same across the years (H3)."],
          ["Load the tools", "Prepare the listing details", "Look at the ratings", "Test a transformation",
           "Compare the two years", "Check how listings changed between years", "Look at each number column", "Find extreme values", "Number details and the rating",
           "Yes or no details and the rating", "Categories and the rating", "Map the ratings",
           "Check details that move together", "Remove details that leak the answer", "Compare patterns across years"],
          "Objective 2, early evidence for H1 and H3. Only fixed rules come out of this notebook. Anything learned from "
          "data, such as filling gaps and scaling, happens inside each training fold later, so no test data leaks in."),
    *setup_step(1),
    step(2, "Prepare the listing details",
         "The raw columns are turned into clean details a host controls, like price, size, amenities and host status.",
         "Applies `data_prep.clean_listings`, assigns each listing to its nearest of 67 cleaned localities, groups property "
         "types and keeps the 15 largest localities. Notebook 04 explains each engineered feature."),
    code("""raw = pd.read_parquet(config.PROCESSED / "listings_raw.parquet")
centroids = data_prep.locality_centroids()
clean = pd.concat([data_prep.clean_listings(raw[raw.snapshot == s], centroids) for s in config.SNAPSHOTS], ignore_index=True)
clean["property_type_grouped"] = data_prep.property_group(clean["property_type"])
clean["region_grouped"] = data_prep.group_rare(clean["locality"], config.TOP_LOCALITIES)
rated = clean[clean[config.TARGET].notna()].copy()
print(f"{len(clean):,} listing rows, {clean['locality'].nunique()} localities, {len(rated):,} with a rating")"""),
    found("eda_prep"),
    step(3, "Look at the ratings",
         "A chart shows how many listings have each star rating, to see if most listings are bunched near the top.",
         "If ratings bunch near 5, a model can look accurate by always guessing high, so models must be compared with "
         "a simple average and judged by rating band."),
    code("""y = rated[config.TARGET]
ceiling = pd.DataFrame({"value": [len(rated), y.median(), (y == 5).mean(), (y >= 4.75).mean(), (y >= 4.5).mean()]},
    index=["rated listings", "median", "share exactly 5", "share 4.75 or more", "share 4.5 or more"])
ceiling.to_csv(config.TABLES / "rating_ceiling.csv")
fig, ax = plt.subplots()
ax.hist(y, bins=np.arange(1, 5.05, 0.05), color="#3B6EA8")
ax.set(xlabel="Overall rating out of 5", ylabel="Listings", title="Ratings bunch near the top")
style.save(fig, config.FIGURES / "rating_distribution.png"); plt.show()
ceiling"""),
    found("ceiling"),
    step(4, "Test a transformation",
         "Sometimes squeezing or stretching the numbers makes patterns easier to learn. This step tests whether that would help here.",
         "Compares the skew (lopsidedness) of the rating, its log and its reflected log, log(5.01 minus rating)."),
    code("""skews = pd.Series({"rating": y.skew(), "log(rating)": np.log(y).skew(), "reflected log, log(5.01 - rating)": np.log(5.01 - y).skew()})
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(y, bins=60, color="#3B6EA8"); axes[0].set_title("Rating")
axes[1].hist(np.log(5.01 - y), bins=60, color="#8A8F98"); axes[1].set_title("Reflected log of rating")
plt.show()
skews.round(3)"""),
    found("skew"),
    step(5, "Compare the two years",
         "This step checks whether guests gave higher or lower stars in 2026 than in 2025.",
         "Mann Whitney U test between the two snapshots, which compares two groups without assuming a bell shaped "
         "distribution."),
    code("""r25, r26 = (rated.loc[rated.snapshot == s, config.TARGET] for s in config.SNAPSHOT_KEYS)
u = stats.mannwhitneyu(r25, r26)
print(f"Median 2025 {r25.median():.2f}, 2026 {r26.median():.2f}. Mean 2025 {r25.mean():.3f}, 2026 {r26.mean():.3f}")
print(f"Mann-Whitney U p = {u.pvalue:.4f}")
fig, ax = plt.subplots()
ax.hist([r25, r26], bins=np.arange(3, 5.05, 0.05), label=["September 2025", "September 2026"], color=["#3B6EA8", "#C07A2C"])
ax.set(xlabel="Overall rating", ylabel="Listings", title="Rating distribution by snapshot (ratings 3 to 5)"); ax.legend(); plt.show()"""),
    found("snapshot_rating"),
    step(6, "Check how listings changed between years",
         "Before mixing the two years, this step checks how much the listings themselves changed, for example in size, "
         "price or host experience. Big changes would mean the two years are not like for like.",
         "Kolmogorov Smirnov (KS) statistic per number detail, and the chi square test with Cramér's V for each category. "
         "With over 10,000 listings per year even tiny changes are significant, so the KS statistic and Cramér's V "
         "(both 0 for no change) show whether a change is large enough to matter. Values below 0.1 are usually read as "
         "negligible."),
    code("""shift_cols = ["price", "accommodates", "bedrooms", "bathrooms_num", "amenities_count", "minimum_nights",
              "host_tenure_years", "calculated_host_listings_count", "host_is_superhost_bin", config.TARGET]
rows = []
for c in shift_cols:
    x25, x26 = (rated.loc[rated.snapshot == s, c].dropna() for s in config.SNAPSHOT_KEYS)
    ks = stats.ks_2samp(x25, x26)
    rows.append({"detail": c, "median 2025": x25.median(), "median 2026": x26.median(), "mean 2025": x25.mean(),
                 "mean 2026": x26.mean(), "KS statistic": ks.statistic, "p": ks.pvalue})
shift = pd.DataFrame(rows).set_index("detail").sort_values("KS statistic", ascending=False)
shift.to_csv(config.TABLES / "snapshot_shift.csv")
for c in ["room_type", "property_type_grouped", "region_grouped"]:
    ct = pd.crosstab(rated["snapshot"], rated[c]); chi = stats.chi2_contingency(ct)
    v = np.sqrt(chi.statistic / (ct.to_numpy().sum() * (min(ct.shape) - 1)))
    print(f"{c}: chi square p = {chi.pvalue:.3g}, Cramér's V = {v:.3f}")
shift.round(3)"""),
    found("shift"),
    step(7, "Look at each number column",
         "Each number column is summarised, like the smallest, typical and largest price, and drawn as a chart.",
         "Summary statistics plus skew. Heavy tails matter for Ridge regression, which is sensitive to extreme values."),
    code("""num_cols = ["price", "accommodates", "bedrooms", "beds", "bathrooms_num", "amenities_count", "minimum_nights",
            "host_tenure_years", "calculated_host_listings_count"]
summary = rated[num_cols].describe().T
summary["skew"] = rated[num_cols].skew()
fig, axes = plt.subplots(3, 3, figsize=(12, 9))
for ax, c in zip(axes.flat, num_cols):
    ax.hist(rated[c].dropna().clip(upper=rated[c].quantile(0.99)), bins=40, color="#3B6EA8")
    ax.set_title(c, fontsize=10)
fig.suptitle("Numeric attributes (top 1% clipped for display only)"); plt.tight_layout(); plt.show()
summary.round(2)"""),
    found("numeric"),
    step(8, "Find extreme values",
         "This step looks for values far away from the rest, and decides if they are real (a big villa) or mistakes (a price "
         "nobody would pay).",
         "Counts values beyond 1.5 times the interquartile range (the middle half of the data) and lists the most "
         "extreme prices."),
    code("""def iqr_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
out = pd.DataFrame({"IQR outliers": rated[num_cols].apply(iqr_outliers), "max": rated[num_cols].max()})
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, c in zip(axes, ["price", "minimum_nights", "calculated_host_listings_count"]):
    ax.boxplot(rated[c].dropna(), vert=False, widths=0.6); ax.set_title(c); ax.set_xscale("log")
plt.tight_layout(); plt.show()
print(rated.nlargest(5, "price")[["snapshot", "price", "room_type", "accommodates", config.TARGET]].to_string())
print(f"Rated listings above the price cap of {config.PRICE_CAP}: {(rated.price > config.PRICE_CAP).sum()}, "
      f"above the minimum night cap of {config.MIN_NIGHTS_CAP}: {(rated.minimum_nights > config.MIN_NIGHTS_CAP).sum()}")
out"""),
    found("outliers"),
    step(9, "Number details and the rating",
         "For each number column the question is, when this goes up, do the stars go up, go down, or not change?",
         "Spearman correlation with p values. Spearman works on ranks, so it suits a bunched rating and is not thrown "
         "off by extreme values. These are one at a time checks, not proof. Notebook 05 tests the details together."),
    code("""num_feats = ["price_capped", "accommodates", "bedrooms", "beds", "bathrooms_num", "amenities_count",
             "minimum_nights_capped", "host_tenure_years", "calculated_host_listings_count", "latitude", "longitude"]
rows = []
for c in num_feats:
    d = rated[[c, config.TARGET]].dropna()
    rho, p = stats.spearmanr(d[c], d[config.TARGET])
    rows.append({"feature": c, "spearman": rho, "p": p, "n": len(d)})
spear = pd.DataFrame(rows).set_index("feature").sort_values("spearman", key=abs, ascending=False)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, c in zip(axes, ["amenities_count", "calculated_host_listings_count", "price_capped"]):
    bins = pd.qcut(rated[c], 10, duplicates="drop")
    m = rated.groupby(bins, observed=True)[config.TARGET].mean()
    ax.plot(range(len(m)), m.values, marker="o", color="#3B6EA8"); ax.set_title(f"Mean rating by {c} decile", fontsize=10)
    ax.set_xlabel("Decile (low to high)")
plt.tight_layout(); plt.show()
spear.round(4)"""),
    found("spearman"),
    step(10, "Yes or no details and the rating",
         "For each yes or no detail, like having a pool or being a superhost, this step compares the stars of listings that have "
         "it with those that do not.",
         "Mann Whitney U test with the rank biserial effect size, which runs from minus 1 to 1 and is positive when "
         "listings with the feature tend to rate higher. With thousands of listings even tiny gaps are significant, so "
         "the effect size shows whether a gap is big enough to matter."),
    code("""bin_feats = ["host_is_superhost_bin", "host_identity_verified", "host_has_profile_pic", "bathroom_shared"] + \\
            [c for c in rated.columns if c.startswith("amen_")]
rows = []
for c in bin_feats:
    yes, no = rated.loc[rated[c] == 1, config.TARGET], rated.loc[rated[c] == 0, config.TARGET]
    if len(yes) and len(no):
        u = stats.mannwhitneyu(yes, no)
        rows.append({"feature": c, "share yes": (rated[c] == 1).mean(), "mean rating yes": yes.mean(), "mean rating no": no.mean(),
                     "median yes": yes.median(), "median no": no.median(),
                     "rank biserial": 2 * u.statistic / (len(yes) * len(no)) - 1, "p": u.pvalue})
binary = pd.DataFrame(rows).set_index("feature").sort_values("rank biserial", key=abs, ascending=False)
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(binary.index[::-1], binary["mean rating yes"][::-1] - binary["mean rating no"][::-1], color="#3B6EA8")
ax.axvline(0, color="black", lw=0.8); ax.set(xlabel="Mean rating with feature minus without", title="Binary attributes and the rating")
plt.show()
binary.round(4)"""),
    found("binary"),
    step(11, "Categories and the rating",
         "This step compares the stars across room types, property types and places.",
         "Kruskal Wallis test, which compares several groups without assuming a bell shape, with the size of the "
         "smallest group to show how reliable each group is."),
    code("""rows = []
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, c in zip(axes, ["room_type", "property_type_grouped", "region_grouped"]):
    groups = [g[config.TARGET].values for _, g in rated.groupby(c) if len(g) > 1]
    h, p = stats.kruskal(*groups)
    order = rated.groupby(c)[config.TARGET].median().sort_values().index
    ax.boxplot([rated.loc[rated[c] == k, config.TARGET] for k in order], vert=False, showfliers=False)
    ax.set_yticks(range(1, len(order) + 1), order, fontsize=8); ax.set_title(c, fontsize=10)
    rows.append({"feature": c, "groups": len(groups), "Kruskal-Wallis H": h, "p": p,
                 "smallest group": int(rated[c].value_counts().min())})
plt.tight_layout(); plt.show()
print(rated["room_type"].value_counts().to_string())
pd.DataFrame(rows).set_index("feature").round(4)"""),
    found("categorical"),
    step(12, "Map the ratings",
         "Every listing is placed on a map of Malta and coloured by its stars, to see if some areas do better.",
         "Scatter of latitude and longitude coloured by rating, plus the mean and median rating per area."),
    code("""fig, ax = plt.subplots(figsize=(8, 6.5))
sc = ax.scatter(rated.longitude, rated.latitude, c=rated[config.TARGET].clip(lower=4), s=3, cmap="viridis", alpha=0.6)
plt.colorbar(sc, ax=ax, label="Rating (values below 4 shown as 4)")
ax.set(xlabel="Longitude", ylabel="Latitude", title="Rated listings across Malta and Gozo"); ax.set_aspect(1.2)
plt.show()
rated.groupby("region_grouped")[config.TARGET].agg(["count", "mean", "median"]).sort_values("mean").round(3)"""),
    found("geo"),
    step(13, "Check details that move together",
         "Some details always rise together, like bedrooms and beds. Without care, the computer splits the "
         "credit between them and each one looks less important than it is.",
         "Spearman correlation heatmap and the variance inflation factor (VIF). A VIF above 5 to 10 is a common warning "
         "level for multicollinearity."),
    code("""corr = rated[num_feats].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8); ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
plt.colorbar(im); ax.set_title("Spearman correlation between numeric attributes"); plt.show()
X = rated[num_feats].fillna(rated[num_feats].median())
vif = pd.Series(np.diag(np.linalg.inv(np.corrcoef(X.values, rowvar=False))), index=num_feats, name="VIF")
vif.sort_values(ascending=False).round(2)"""),
    found("vif"),
    step(14, "Remove details that leak the answer",
         "Airbnb also shows small scores for cleanliness, location and so on. Guests give these at the same time as the "
         "overall stars, so using them would be like copying the answer from the back of the book.",
         "Measures their Spearman correlation with the rating, then drops them (Kaufman et al., 2012). The feature code "
         "also refuses them later."),
    code("""leak = rated[config.LEAKAGE_COLUMNS + [config.TARGET]].corr(method="spearman")[config.TARGET].drop(config.TARGET)
leak.round(2).to_frame("spearman_with_rating").to_csv(config.TABLES / "leakage_correlations.csv")
clean = clean.drop(columns=config.LEAKAGE_COLUMNS)
clean.to_parquet(config.PROCESSED / "listings_clean.parquet", index=False)
leak.round(2).sort_values(ascending=False)"""),
    found("leak"),
    step(15, "Compare patterns across years",
         "Step 9 is repeated for each year separately to check whether the same details matter most in both.",
         "Spearman correlations per snapshot, and the agreement between the two rankings. H3 is tested properly with "
         "SHAP in notebook 06."),
    code("""by_snap = pd.DataFrame({s: [stats.spearmanr(*rated.loc[rated.snapshot == s, [c, config.TARGET]].dropna().values.T)[0]
                             for c in num_feats] for s in config.SNAPSHOT_KEYS}, index=num_feats)
rank_agree = stats.spearmanr(by_snap.iloc[:, 0].abs(), by_snap.iloc[:, 1].abs())[0]
print(f"Agreement between the two rankings of |rho| (Spearman): {rank_agree:.2f}")
by_snap.round(3).sort_values(config.SNAPSHOT_KEYS[1], key=abs, ascending=False)"""),
    found("h3_preview"),
    md("""## Notebook Summary

{{sum02}}"""),
]

# ══════════════════════════════════════════════════════════════════════
B["03_sentiment_vader"] = [
    intro("03 Sentiment Analysis (VADER)",
          "This notebook teaches the computer to read reviews and give each one a happiness score, then check whether happier reviews "
          "go with higher star ratings.",
          ["Keep the English reviews and score each one with VADER.",
           "Label every review as positive, neutral or negative and save the scores to a file.",
           "Build sentiment details for every listing.",
           "Test whether listings with happier reviews have higher ratings (early evidence for H2)."],
          ["Load the tools", "Load the reviews", "Remove repeated reviews", "Clean the text", "Detect the language",
           "See how VADER scores a sentence", "Score every review", "Keep the English reviews",
           "Label each review", "Save the review scores", "Build listing sentiment", "Join with ratings",
           "Test the link with ratings", "Compare ratings across sentiment groups", "Business conclusion"],
          "Objective 3 and H2. **Ethics.** Review text is used only for scoring and is never printed or saved, and "
          "reviewer names are never loaded, as promised in the approved ethics form. The examples below are made up."),
    md("""### Hypothesis for this notebook

> * H₀. There is no relationship between how happy a listing's reviews sound and its star rating.
> * H₁. Listings with happier reviews have higher star ratings.

**Success criteria.** A positive Spearman correlation, significant at 5%, with higher average ratings for happier
sentiment groups.

**Why Spearman.** It compares the order of values rather than their exact size, so it suits ratings bunched near 5
and does not need a bell shaped distribution."""),
    *setup_step(1),
    step(2, "Load the reviews",
         "This step opens both review files and looks at what is inside, without reading anyone's words or names.",
         "Loads `listing_id`, review `id`, `date` and `comments` only. The overview shows review length in words "
         "instead of the text itself."),
    code("""reviews = pd.concat([data_prep.read_reviews(s) for s in config.SNAPSHOTS], ignore_index=True)
print("Shape:", reviews.shape)
print(reviews.dtypes.to_string())
overview = reviews.assign(words=reviews["comments"].fillna("").str.split().str.len()).drop(columns="comments")
display(overview.head())
overview.groupby("snapshot").agg(reviews=("id", "size"), listings=("listing_id", "nunique"), first_review=("date", "min"),
                                 last_review=("date", "max"), median_words=("words", "median"))"""),
    found("s_load"),
    step(3, "Remove repeated reviews",
         "The 2026 file repeats most reviews from 2025. One copy of each is kept, so no review is scored twice.",
         "Drops duplicate review ids. The scores are joined back to each snapshot's own review file in Step 11."),
    code("""unique = reviews.drop_duplicates("id")[["id", "comments"]].reset_index(drop=True)
print(f"Review rows {len(reviews):,}, unique reviews {len(unique):,}, repeats removed {len(reviews) - len(unique):,}")"""),
    found("s_dedup"),
    step(4, "Clean the text",
         "Reviews contain bits of web code, like the line break tag &lt;br/&gt;. They are removed so they do not confuse "
         "the scoring.",
         "`sentiment.clean_text` removes HTML tags, turns codes such as &amp;amp; back into symbols and joins extra "
         "spaces. Punctuation, capitals and emojis are kept, because VADER uses them, for example \"GREAT!!!\" scores "
         "higher than \"great\"."),
    code("""demo = "Great stay!<br/>The flat was clean &amp; quiet.<br/><br/>Host was lovely."
print("Before:", demo)
print("After: ", sentiment.clean_text(demo))
print(f"Reviews containing line break tags: {unique['comments'].fillna('').str.contains('<br').mean():.1%}")"""),
    found("s_clean"),
    step(5, "Detect the language",
         "VADER only understands English, so the first task is to find out which language each review is written in.",
         "`langid` classifies each review. It is fast, works offline and always gives the same answer for the same text, "
         "unlike `langdetect`, which can change between runs. Reviews under three words are marked short, because a "
         "language guess from one or two words is unreliable."),
    code("""examples = pd.Series(["The apartment was spotless and the host was very kind",
                      "Appartement très propre, hôte très gentil",
                      "L'appartement était très propre et l'hôte très gentil, nous reviendrons avec plaisir",
                      "Super Wohnung, wir kommen gerne wieder",
                      "Top!"])
pd.DataFrame({"made up example": examples, "detected language": sentiment.detect_language(examples)})"""),
    found("s_lang"),
    step(6, "See how VADER scores a sentence",
         "VADER has a dictionary of feeling words, such as \"lovely\" (happy) and \"dirty\" (unhappy). It adds up the "
         "feelings in a review and gives one score from minus 1 (very unhappy) to plus 1 (very happy).",
         "VADER (Hutto and Gilbert, 2014) is a rule based model built for short, informal text. It handles negation "
         "(\"not clean\"), boosters (\"very clean\"), capitals and exclamation marks. `polarity_scores` returns the share "
         "of negative, neutral and positive words and a normalised `compound` score, which is the one used here. It "
         "needs no training data and gives the same result every time."),
    code("""from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()
made_up = ["The flat was clean and the host was lovely.",
           "The flat was not clean.",
           "The flat was VERY clean!!!",
           "Nice location but the room was dirty and noisy.",
           "We arrived at 3pm and left on Sunday."]
pd.DataFrame([{"made up review": t, **sia.polarity_scores(t)} for t in made_up]).round(3)"""),
    found("s_demo"),
    step(7, "Score every review",
         "This step runs the language check and the VADER scoring on every unique review. This is the slow part, so the "
         "work is saved in batches. If the computer stops, it carries on from where it left off.",
         "Each batch of 20,000 reviews is cleaned, its language detected and English reviews scored with "
         "`sia.polarity_scores(text)['compound']`. Only the review id, language and score are saved to "
         "`review_scores.parquet`. Already scored reviews are read back instead of scored again."),
    code("""cache_path = config.PROCESSED / "review_scores.parquet"
done = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame(columns=["id", "lang", "compound"])
todo = unique[~unique["id"].isin(done["id"])]
print(f"Already scored {len(done):,}, still to score {len(todo):,}")
for start in range(0, len(todo), config.SENTIMENT_BATCH):
    part = todo.iloc[start:start + config.SENTIMENT_BATCH].copy()
    text = part["comments"].map(sentiment.clean_text)
    part["lang"] = sentiment.detect_language(text)
    part["compound"] = np.nan
    english = part["lang"] == "en"
    part.loc[english, "compound"] = text[english].map(lambda t: sia.polarity_scores(t)["compound"]).to_numpy()
    done = pd.concat([done, part[["id", "lang", "compound"]]], ignore_index=True)
    done.to_parquet(cache_path, index=False)
    print(f"scored {min(start + config.SENTIMENT_BATCH, len(todo)):,} of {len(todo):,}")
scores = done[done["id"].isin(unique["id"])].reset_index(drop=True)
print(f"Unique reviews with a language and score: {len(scores):,}")"""),
    found("s_score"),
    step(8, "Keep the English reviews",
         "This step counts the languages and keeps only the English reviews for scoring.",
         "Language shares across all unique reviews, and the English share in each snapshot."),
    code("""lang = scores["lang"].value_counts(normalize=True)
print(f"English share of unique reviews: {lang.get('en', 0):.1%}")
en_by_snapshot = reviews.merge(scores, on="id").groupby("snapshot")["lang"].apply(lambda s: (s == "en").mean())
print("English share by snapshot:", en_by_snapshot.round(3).to_dict())
fig, ax = plt.subplots(figsize=(7, 3.5))
lang.head(10).plot.bar(ax=ax, color="#3B6EA8"); ax.set(ylabel="Share of unique reviews", title="Review languages (top 10)")
plt.show()
lang.head(10).round(3)"""),
    found("lang"),
    step(9, "Label each review",
         "Each score becomes a simple label, happy (positive), unhappy (negative) or in between (neutral).",
         "VADER's own cut offs, 0.05 or more is positive and minus 0.05 or less is negative (Hutto and Gilbert, 2014)."),
    code("""def label_sentiment(score):
    if score >= 0.05:
        return "positive"
    elif score <= config.NEGATIVE_COMPOUND:
        return "negative"
    return "neutral"

english_scores = scores[scores["lang"] == "en"].copy()
english_scores["label"] = english_scores["compound"].map(label_sentiment)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].hist(english_scores["compound"], bins=50, color="#4E9A6B")
axes[0].set(xlabel="VADER compound score", ylabel="English reviews", title="Most English reviews score strongly positive")
english_scores["label"].value_counts().plot.bar(ax=axes[1], color=["#4E9A6B", "#C07A2C", "#8A8F98"])
axes[1].set(title="Reviews by label", ylabel="English reviews")
plt.tight_layout(); plt.show()
fig, ax = plt.subplots(); ax.hist(english_scores["compound"], bins=50, color="#4E9A6B")
ax.set(xlabel="VADER compound score", ylabel="English reviews", title="Most English reviews score strongly positive")
style.save(fig, config.FIGURES / "vader_distribution.png"); plt.close(fig)
print(f"English reviews: {len(english_scores):,}. Median score {english_scores['compound'].median():.3f}")
pd.DataFrame({"count": english_scores["label"].value_counts(), "share": english_scores["label"].value_counts(normalize=True).round(3)})"""),
    found("vader"),
    step(10, "Save the review scores",
         "A file is saved listing every English review's score and label, so anyone can open it in Excel and check it.",
         "Writes `results/review_sentiment_scores.csv` with review id, listing id, review date, the snapshots it appears "
         "in, the compound score and the label. Review text is left out, as the ethics approval requires."),
    code("""where = reviews.groupby("id")["snapshot"].agg(lambda s: " and ".join(sorted(set(s)))).rename("snapshots")
meta = reviews.drop_duplicates("id")[["id", "listing_id", "date"]].set_index("id").join(where)
export = english_scores.set_index("id")[["compound", "label"]].join(meta, how="left").reset_index()
export = export[["id", "listing_id", "date", "snapshots", "compound", "label"]].rename(columns={"id": "review_id", "compound": "vader_compound"})
export.to_csv(config.RESULTS / "review_sentiment_scores.csv", index=False)
print(f"Saved {len(export):,} English review scores to results/review_sentiment_scores.csv")
export.head()"""),
    found("s_export"),
    step(11, "Build listing sentiment",
         "A listing can have hundreds of reviews. They are summed up into three numbers per listing, how happy the reviews "
         "are on average, how much they disagree, and how often guests were unhappy.",
         "For each listing and snapshot, using only that snapshot's own review file, `aggregate_listing_sentiment` "
         "calculates the mean compound score, its standard deviation and the share of reviews at minus 0.05 or below. "
         "2025 features therefore never use reviews written later."),
    code("""listing_sent = sentiment.aggregate_listing_sentiment(reviews[["snapshot", "listing_id", "id"]], scores)
listing_sent.to_parquet(config.PROCESSED / "listing_sentiment.parquet", index=False)
display(listing_sent.head())
listing_sent.describe().T.round(3)"""),
    found("listing_sent"),
    step(12, "Join with ratings",
         "Each listing's sentiment is placed next to its star rating, keeping listings that have at least three English "
         "reviews so the average is meaningful.",
         "Inner join on snapshot and listing id with the cleaned listings, rated listings with 3 or more English reviews."),
    code("""clean = pd.read_parquet(config.PROCESSED / "listings_clean.parquet")
d = clean.merge(listing_sent, on=["snapshot", "id"], how="inner")
d = d[d[config.TARGET].notna() & (d["n_reviews_en"] >= config.MIN_ENGLISH_REVIEWS)]
print(f"Listings for analysis: {len(d):,}")
d[[config.TARGET, "sentiment_mean", "sentiment_std", "sentiment_neg_share", "n_reviews_en"]].describe().round(3)"""),
    found("s_join"),
    step(13, "Test the link with ratings",
         "This step measures how strongly happier reviews go together with higher stars.",
         "Spearman correlation with p values, then the hypothesis decision at 5% and a strength label "
         "(below 0.2 very weak, 0.2 to 0.4 weak, 0.4 to 0.6 moderate, 0.6 to 0.8 strong, above 0.8 very strong)."),
    code("""rows = []
for c in ["sentiment_mean", "sentiment_std", "sentiment_neg_share", "english_share"]:
    dd = d[[c, config.TARGET]].dropna()
    rho, p = stats.spearmanr(dd[c], dd[config.TARGET])
    rows.append({"feature": c, "spearman": rho, "p": p, "n": len(dd)})
corr_table = pd.DataFrame(rows).set_index("feature")
rho, p = corr_table.loc["sentiment_mean", ["spearman", "p"]]
strength = ["very weak", "weak", "moderate", "strong", "very strong"][min(int(abs(rho) / 0.2), 4)]
print(f"Spearman correlation (mean sentiment vs rating): {rho:.4f}, p value {p:.2e}")
print("Decision:", "reject H0, a significant positive relationship exists" if (p < config.ALPHA and rho > 0) else "fail to reject H0")
print("Relationship strength:", strength)
corr_table.round(4)"""),
    found("sent_test"),
    step(14, "Compare ratings across sentiment groups",
         "Listings are put into groups by how happy their reviews are, and this step compares the average stars of each group.",
         "Listing groups by mean compound score, the VADER labels at listing level, and a scatter of mean sentiment "
         "against rating with a straight trend line."),
    code("""d["listing_label"] = d["sentiment_mean"].map(label_sentiment)
print(d.groupby("listing_label")[config.TARGET].agg(["count", "mean", "median"]).round(3).to_string())
groups = pd.cut(d["sentiment_mean"], [-1, 0.5, 0.7, 0.8, 0.9, 1], labels=["below 0.5", "0.5 to 0.7", "0.7 to 0.8", "0.8 to 0.9", "0.9 and above"])
by_group = d.groupby(groups, observed=True)[config.TARGET].agg(["count", "mean", "median"])
neg = d.groupby(d["sentiment_neg_share"] > 0)[config.TARGET].agg(["count", "mean"])
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
axes[0].bar(by_group.index.astype(str), by_group["mean"], color="#4E9A6B"); axes[0].set_ylim(3.5, 5)
axes[0].set(xlabel="Mean sentiment of English reviews", ylabel="Mean rating", title="Rating by sentiment group")
axes[1].bar(["no negative review", "at least one negative"], neg["mean"].values, color=["#4E9A6B", "#C07A2C"]); axes[1].set_ylim(4.5, 4.9)
axes[1].set(ylabel="Mean rating", title="Rating by presence of a negative review")
axes[2].scatter(d["sentiment_mean"], d[config.TARGET], s=3, alpha=0.2, color="#3B6EA8")
k, c0 = np.polyfit(d["sentiment_mean"], d[config.TARGET], 1)
xs = np.linspace(d["sentiment_mean"].min(), 1, 50); axes[2].plot(xs, k * xs + c0, color="#C07A2C")
axes[2].set(xlabel="Mean sentiment", ylabel="Rating", title="Sentiment vs rating with trend line")
plt.tight_layout(); plt.show()
display(neg.round(3))
by_group.round(3)"""),
    found("sent_groups"),
    step(15, "Business conclusion",
         "This step turns the numbers into a plain answer for a host or the platform.",
         "The decision combines the test in Step 13 with the group comparison in Step 14."),
    found("sent_conclusion"),
    md("""## Notebook Summary

{{sum03}}"""),
]

# ══════════════════════════════════════════════════════════════════════
B["04_feature_sets"] = [
    intro("04 Feature Engineering and Pre-Processing",
          "This notebook gets the data ready for the models, the way a cook washes, chops and measures ingredients before cooking. "
          "Every choice is explained and checked.",
          ["Choose which listings to model and check the choice does not bias the results.",
           "Remove anything that leaks the answer or cannot be used.",
           "Treat extreme values, build new features and encode categories.",
           "Prepare targets for regression and for classification, and test two alternative treatments of skewed and changed details.",
           "Prove the test data never leaks into the preparation."],
          ["Load the tools", "Choose the listings to model", "Check the choice for bias", "Remove unusable columns",
           "Cap extreme values", "Build new features", "Check rare categories", "Encode categories",
           "Check missing values", "Choose mean or median for each gap",
           "Choose ordinal or one hot encoding for each category", "Test the preparation choices",
           "Check details that move together", "Scale the numbers",
           "Put the preparation into one pipeline", "Prepare the regression target", "Test a log transform for the linear model",
           "Test price measured within each year", "Prepare the classification target", "Check rating band balance",
           "Prove the test data stays separate", "Save the modelling table"],
          "Objectives 2 and 3. Table 3 of the Design chapter comes from Step 2."),
    md("""### Carried forward from notebooks 01 to 03

{{carry}}"""),
    *setup_step(1),
    step(2, "Choose the listings to model",
         "The study keeps listings that have a star rating and at least three English reviews, and counts how many are left "
         "after each rule.",
         "A listing without a rating cannot teach the model about ratings, and three English reviews is the smallest "
         "number that gives a usable sentiment average. Listings with ten or more are flagged for the recheck in 07b."),
    code("""clean = pd.read_parquet(config.PROCESSED / "listings_clean.parquet")
sent = pd.read_parquet(config.PROCESSED / "listing_sentiment.parquet")
df = clean.merge(sent, on=["snapshot", "id"], how="left")
df["n_reviews_en"] = df["n_reviews_en"].fillna(0).astype(int)
steps = []
def log(label, frame):
    steps.append({"step": label, **{s: int((frame.snapshot == s).sum()) for s in config.SNAPSHOTS},
                  "rows": len(frame), "listings": frame["id"].nunique()})
log("All listings", df)
rated_all = df[df[config.TARGET].notna()].copy(); log("With an overall rating", rated_all)
df = rated_all[rated_all["n_reviews_en"] >= config.MIN_ENGLISH_REVIEWS].copy()
log(f"With {config.MIN_ENGLISH_REVIEWS} or more English reviews", df)
df["recheck_10"] = (df["n_reviews_en"] >= config.RECHECK_ENGLISH_REVIEWS).astype(int)
log(f"Of which {config.RECHECK_ENGLISH_REVIEWS} or more English reviews (recheck)", df[df.recheck_10 == 1])
row_counts = pd.DataFrame(steps)
row_counts.to_csv(config.TABLES / "row_counts.csv", index=False)
row_counts"""),
    found("rows"),
    step(3, "Check the choice for bias",
         "This step checks whether the dropped listings are different from the kept ones. If they are, the results only "
         "describe part of the market.",
         "Mann Whitney U test comparing the ratings of kept and dropped rated listings."),
    code("""dropped = rated_all.loc[rated_all["n_reviews_en"] < config.MIN_ENGLISH_REVIEWS, config.TARGET]
kept = df[config.TARGET]
u = stats.mannwhitneyu(kept, dropped)
print(f"Kept {len(kept):,}: mean {kept.mean():.3f}, share below 4.5 {(kept < 4.5).mean():.1%}")
print(f"Dropped {len(dropped):,}: mean {dropped.mean():.3f}, share below 4.5 {(dropped < 4.5).mean():.1%}")
print(f"Mann-Whitney p = {u.pvalue:.2e}")"""),
    found("sample_bias"),
    step(4, "Remove unusable columns",
         "This step makes sure the models never see the small scores that copy the answer, the columns left blank in 2026, or "
         "anything that only exists after guests have stayed, like the number of reviews.",
         "The post stay fields (review counts, reviews per month, availability, estimated occupancy and revenue) are "
         "results of demand that ratings themselves drive, so using them would let the effect explain its own cause, "
         "and they are unknown for a new listing."),
    code("""post_stay = ["number_of_reviews", "number_of_reviews_ltm", "number_of_reviews_l30d", "reviews_per_month", "first_review",
             "last_review", "availability_30", "availability_60", "availability_90", "availability_365",
             "estimated_occupancy_l365d", "estimated_revenue_l365d"]
all_used = set()
for fs in config.FEATURE_SETS:
    n, c = features.get_feature_set(fs, df); all_used |= set(n + c)
for name, cols in [("category ratings", config.LEAKAGE_COLUMNS), ("empty in 2026", config.SNAPSHOT_GAP_COLUMNS), ("post stay", post_stay)]:
    print(f"{name}: {len(set(cols) & all_used)} of {len(cols)} present in any feature set")"""),
    found("removed"),
    step(5, "Cap extreme values",
         "A few prices are silly, like 10,000 euro a night for a room for two. Those listings are not deleted. The study simply "
         "treats any price above 1,000 as 1,000, and any minimum stay above a year as a year.",
         "Capping keeps real listings with real ratings while stopping a few values from dominating Ridge regression. "
         "Trees are not affected because they only use the order of values. Host listing counts are not capped, "
         "because large operators are genuine."),
    code("""for raw_c, capped in [("price", "price_capped"), ("minimum_nights", "minimum_nights_capped")]:
    changed = (df[raw_c] != df[capped]) & df[raw_c].notna()
    print(f"{raw_c}: rows changed {changed.sum()}, skew before {df[raw_c].skew():.2f}, after {df[capped].skew():.2f}")"""),
    found("caps"),
    step(6, "Build new features",
         "Messy raw columns become clear details guests notice, such as how many years the host has hosted, how "
         "many bathrooms there are and whether they are shared, and which amenities are offered.",
         """Feature engineering, summarised below.

| Feature | Built from | Why |
|---|---|---|
| `host_tenure_years` | `host_since` (2025), years plus months on Airbnb (2026) | Experience suggests reliability |
| `bathrooms_num`, `bathroom_shared` | Text such as "1.5 shared baths" | How many, and whether shared, are two different concerns |
| `amenities_count` | The amenities list | How well equipped the listing is |
| 12 `amen_` flags | Keyword search of the amenities list | Comforts guests mention, such as air conditioning, sea view, self check in |
| `property_type_grouped` | About 60 property labels | Five groups with enough listings each |
| `locality`, `region_grouped` | Coordinates and 67 locality centres | The raw place names have 367 spellings |
| `sentiment_mean`, `sentiment_std`, `sentiment_neg_share` | English review scores (notebook 03) | Tone, consistency and how often guests were unhappy |"""),
    code("""eng = ["host_tenure_years", "bathrooms_num", "bathroom_shared", "amenities_count"] + [c for c in df.columns if c.startswith("amen_")] + \\
      ["sentiment_mean", "sentiment_std", "sentiment_neg_share"]
display(df[eng].describe().T[["mean", "50%", "min", "max"]].round(3))
print(df["property_type_grouped"].value_counts().to_string())"""),
    found("engineered"),
    step(7, "Check rare categories",
         "If a category has only a handful of listings, the computer cannot learn anything reliable about it.",
         "Counts listings per level. Levels under 20 in a training fold are merged by the encoder (`min_frequency=20`)."),
    code("""for c in features.ATTRIBUTE_CATEGORICAL:
    vc = df[c].value_counts()
    print(f"{c}: {len(vc)} levels, smallest {vc.min()} ({vc.idxmin()}), levels under 20: {(vc < 20).sum()}")"""),
    found("rare"),
    step(8, "Encode categories",
         "Computers need numbers, not words. Yes or no details become 1 or 0, and categories like room type become a set "
         "of yes or no columns, one per type.",
         "One hot encoding for room type, property group and locality, because they have no natural order. Target "
         "encoding (replacing a place with its average rating) was not used, because it would need extra care in every "
         "fold to avoid leaking test ratings, and the small number of levels makes one hot encoding affordable."),
    code("""flags = ["host_is_superhost_bin", "host_identity_verified", "host_has_profile_pic", "bathroom_shared"]
print({c: sorted(df[c].dropna().unique().tolist()) for c in flags})
print("One hot encoded:", features.ATTRIBUTE_CATEGORICAL)"""),
    found("encode"),
    step(9, "Check missing values",
         "This step counts the gaps left in the final details. Small gaps are filled with a typical value, worked out only from "
         "the listings the model learns from.",
         "Median imputation fitted inside each training fold. Saves `feature_sets.csv` and `feature_missingness.csv`."),
    code("""sets = {s: features.get_feature_set(s, df) for s in config.FEATURE_SETS}
pd.DataFrame([{"feature_set": s, "numeric": len(n), "categorical": len(c), "columns": ", ".join(n + c)}
              for s, (n, c) in sets.items()]).to_csv(config.TABLES / "feature_sets.csv", index=False)
num, cat = sets["combined"]
missing = df[num + cat].isna().mean().sort_values(ascending=False)
missing[missing > 0].round(3).to_frame("share_missing").to_csv(config.TABLES / "feature_missingness.csv")
by_snap = df.groupby("snapshot")[missing[missing > 0].index.tolist()].apply(lambda g: g.isna().mean()).T
by_snap.round(3)"""),
    found("missing_final"),
    step(10, "Choose mean or median for each gap",
         "A gap can be filled with the average (mean) or the middle value (median). The mean is pulled by a few huge "
         "values, so for lopsided details the median is the safer typical value. This step checks every detail with gaps "
         "and records the choice and the reason.",
         "For each numeric input with missing values, the table gives its type, share missing, mean, median, skew, the gap "
         "between mean and median in standard deviations, and the share of outliers beyond 1.5 IQR. Rule fixed in "
         "advance. Binary flags use the median, which for a 0 or 1 column is the most frequent value (the mode). Columns "
         "with absolute skew above 1 or more than 5% outliers use the median. Roughly symmetric columns would give almost "
         "the same value either way, so the median is kept for one consistent rule. Categories use a separate `missing` "
         "level."),
    code("""gap_cols = [c for c in num if df[c].isna().any()]
rows = []
for c in gap_cols:
    x = df[c].dropna()
    binary = set(x.unique()) <= {0, 1}
    q1, q3 = x.quantile([0.25, 0.75]); iqr = q3 - q1
    outliers = ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).mean() if iqr > 0 else 0.0
    sk = stats.skew(x)
    if binary:
        choice, why = "median (= mode)", "yes or no flag, fills with the most common answer"
    elif abs(sk) > 1 or outliers > 0.05:
        choice, why = "median", "skewed or many outliers, mean would be pulled by extremes"
    else:
        choice, why = "median (mean almost equal)", "roughly symmetric, mean and median nearly the same"
    rows.append({"feature": c, "type": "binary" if binary else ("count" if np.allclose(x, np.round(x)) else "continuous"),
                 "share missing": df[c].isna().mean(), "mean": x.mean(), "median": x.median(), "skew": sk,
                 "mean minus median in sd": (x.mean() - x.median()) / x.std(), "share outliers": outliers,
                 "choice": choice, "reason": why})
imputation = pd.DataFrame(rows).set_index("feature")
imputation.to_csv(config.TABLES / "imputation_choices.csv")
print("Categories with gaps:", {c: int(df[c].isna().sum()) for c in cat})
imputation.round(3)"""),
    found("imputation_choice"),
    step(11, "Choose ordinal or one hot encoding for each category",
         "Some categories have a natural order, like small, medium and large, and can be turned into 1, 2, 3. Others, "
         "like town names, have no order, and giving them numbers would wrongly tell the model that one town is "
         "'bigger' than another. This step checks each category.",
         "Ordinal encoding suits ordered levels and one hot encoding suits nominal levels (Kuhn and Johnson, 2019). Room "
         "type could be argued to have an order of privacy (shared room, private room, hotel room, entire home), so it is "
         "tested both ways in the next step. Property group and locality are nominal. The only truly ordinal field, "
         "`host_response_time`, is empty in 2026 and excluded. Size details such as bedrooms and bathrooms are already "
         "counts, so their order is kept as numbers."),
    code("""ORDER = {"room_type": ["Shared room", "Private room", "Hotel room", "Entire home/apt"]}
rows = []
for c in cat:
    levels = df[c].value_counts()
    rows.append({"category": c, "levels": len(levels), "level counts": ", ".join(f"{k} ({v:,})" for k, v in levels.items()),
                 "natural order": "arguable, by privacy" if c in ORDER else "none",
                 "encoding used": "one hot", "alternative tested": "ordinal" if c in ORDER else "none"})
encoding = pd.DataFrame(rows).set_index("category")
encoding.to_csv(config.TABLES / "encoding_choices.csv")
encoding"""),
    found("encoding_choice"),
    step(12, "Test the preparation choices",
         "The choices above are tested, not just argued. The models are trained with each alternative on the same 15 "
         "tests to see whether it changes the accuracy.",
         "Combined set, 15 grouped folds, Ridge (RidgeCV) and XGBoost with fixed typical settings. Alternatives against "
         "the main choice (median imputation and one hot room type): mean imputation, median imputation plus missing "
         "indicator columns (`add_indicator=True`), and room type as one ordinal number. Compared with the corrected "
         "resampled t test."),
    code("""from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.linear_model import RidgeCV
from xgboost import XGBRegressor
prep_folds = evaluation.grouped_folds(df[config.GROUP_COL], n_repeats=3)
y_prep = df[config.TARGET].to_numpy()

def prep_variant(variant):
    strategy = "mean" if variant == "mean imputation" else "median"
    indicator = variant == "median plus missing flags"
    cats = [c for c in cat if not (variant == "ordinal room type" and c == "room_type")]
    parts = [("num", Pipeline([("impute", SimpleImputer(strategy=strategy, add_indicator=indicator)),
                               ("scale", StandardScaler())]), num),
             ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                               ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False))]), cats)]
    if variant == "ordinal room type":
        parts.append(("ord", Pipeline([("ord", OrdinalEncoder(categories=[ORDER["room_type"]], handle_unknown="use_encoded_value",
                                                               unknown_value=-1)), ("scale", StandardScaler())]), ["room_type"]))
    return ColumnTransformer(parts)

def prep_cv(variant, model_fn):
    out = []
    for f in prep_folds:
        pipe = Pipeline([("prep", prep_variant(variant)), ("model", model_fn())])
        pipe.fit(df.iloc[f["train"]][num + cat], y_prep[f["train"]])
        out.append(evaluation.rmse(y_prep[f["test"]], pipe.predict(df.iloc[f["test"]][num + cat])))
    return np.array(out)

models = {"Ridge": lambda: RidgeCV(alphas=np.logspace(-3, 3, 13)),
          "XGBoost": lambda: XGBRegressor(n_estimators=500, learning_rate=0.02, max_depth=5, subsample=0.8, colsample_bytree=0.55,
                                          min_child_weight=5, tree_method="hist", random_state=config.SEED, n_jobs=-1, verbosity=0)}
variants = ["main choice", "mean imputation", "median plus missing flags", "ordinal room type"]
def run_prep_checks():
    return pd.DataFrame([{"model": m, "variant": v, "fold": i, "rmse": r}
                         for m, fn in models.items() for v in variants for i, r in enumerate(prep_cv(v, fn))])
prep_runs = evaluation.cached("prep_choice_checks", run_prep_checks)
rows = []
for m in models:
    main = prep_runs[(prep_runs.model == m) & (prep_runs.variant == "main choice")]["rmse"].to_numpy()
    for v in variants[1:]:
        alt = prep_runs[(prep_runs.model == m) & (prep_runs.variant == v)]["rmse"].to_numpy()
        gain, t, p = evaluation.corrected_resampled_ttest(main - alt, len(prep_folds[0]["train"]), len(prep_folds[0]["test"]))
        rows.append({"model": m, "alternative": v, "RMSE main": main.mean(), "RMSE alternative": alt.mean(),
                     "gain from alternative": gain, "p": p})
prep_checks = pd.DataFrame(rows).set_index(["model", "alternative"])
prep_checks.to_csv(config.TABLES / "check_preparation_choices.csv")
prep_checks.round(4)"""),
    found("prep_checks"),
    step(13, "Check details that move together",
         "This step finds groups of details that rise and fall together, so their importance can be explained as one group.",
         "Groups of features with absolute Spearman correlation above 0.7, and VIF on the final numeric features. Ridge "
         "handles correlated features through its penalty, and trees are not harmed by them."),
    code("""corr_map = explain.correlation_groups(df, num)
groups = sorted({g for g in corr_map.values() if " + " in g})
print("Correlated groups (|rho| > 0.7):", groups)
Xv = df[num].fillna(df[num].median())
Xv = Xv.loc[:, Xv.std() > 0]
vif = pd.Series(np.diag(np.linalg.pinv(np.corrcoef(Xv.values, rowvar=False))), index=Xv.columns, name="VIF")
vif.sort_values(ascending=False).head(12).round(2)"""),
    found("vif_final"),
    step(14, "Scale the numbers",
         "Price is in hundreds of euro while a yes or no detail is 0 or 1. Both are put on the same scale so one does not "
         "look more important just because its numbers are bigger.",
         "StandardScaler inside the model pipeline gives each numeric feature mean 0 and standard deviation 1, using "
         "training fold values only. It matters for Ridge, which penalises large coefficients, and makes no difference "
         "to trees. Steps 15 and 21 show it working."),
    step(15, "Put the preparation into one pipeline",
         "Filling gaps, scaling numbers and turning categories into yes or no columns are joined into one recipe. The "
         "recipe learns only from the listings used for training, then applies the same steps to the test listings.",
         "A scikit-learn `ColumnTransformer` with two branches, following the choices tested in Steps 10 to 12. Numbers go through `SimpleImputer(strategy=\"median\")` then "
         "`StandardScaler`. Categories go through `SimpleImputer(strategy=\"constant\", fill_value=\"missing\")` then "
         "`OneHotEncoder(handle_unknown=\"ignore\", min_frequency=20)`, which merges levels with fewer than 20 training "
         "rows and ignores levels never seen in training. Each model in notebooks 05 to 08 is a `Pipeline` of this "
         "preprocessor followed by the model, so imputation, scaling and encoding are refitted on every training fold. "
         "Here the recipe is fitted on the first training fold to show what it does."),
    code("""f0 = evaluation.grouped_folds(df[config.GROUP_COL], n_repeats=1)[0]
train_part = df.iloc[f0["train"]][num + cat]
prep_demo = features.build_preprocessor(num, cat)
encoded = pd.DataFrame(prep_demo.fit_transform(train_part), columns=prep_demo.get_feature_names_out())
gaps = train_part.isna().sum()
print(f"Missing values before: {int(gaps.sum()):,} in {(gaps > 0).sum()} columns. After: {int(encoded.isna().sum().sum())}")
medians = pd.Series(prep_demo.named_transformers_["num"].named_steps["impute"].statistics_, index=num)
print("Median used to fill each gap, from the training part only:", medians[gaps[num][gaps[num] > 0].index].round(2).to_dict())
onehot = [c for c in encoded.columns if c not in num]
print(f"Columns: {len(num)} numeric plus {len(onehot)} one hot columns from {len(cat)} categories = {encoded.shape[1]}")
print("One hot columns:", onehot)
print(f"Scaled numbers in the training part, mean {encoded[num].mean().abs().max():.3f} at most, sd {encoded[num].std().mean():.3f} on average")
features.describe_pipeline(prep_demo)"""),
    found("pipeline_demo"),
    step(16, "Prepare the regression target",
         "The star rating is kept exactly as it is.",
         "Notebook 02 Step 4 showed a reflected log would reduce the skew, but results must stay in stars that hosts "
         "understand, two of the three models are trees that ignore transformations, and the low tail is reported "
         "through error by rating band instead."),
    step(17, "Test a log transform for the linear model",
         "Notebook 01 showed that several details, like price and the number of listings a host runs, have a few very "
         "large values. A straight line model can be pulled around by those values, so this step tests whether "
         "squeezing them with a log helps Ridge.",
         "log(1 + x) applied to the seven heavily skewed count and price features, inside each fold, compared with the "
         "untransformed features over the same 15 grouped folds with the corrected resampled t test. This quick check "
         "uses RidgeCV, which picks the penalty from 13 values inside each training fold, so its errors differ slightly "
         "from the tuned Ridge in notebook 05. Trees split on the order of values, so a log transform cannot change "
         "them, and they are not tested here."),
    code("""from sklearn.linear_model import RidgeCV
from xgboost import XGBRegressor
LOG_COLS = ["price_capped", "accommodates", "bedrooms", "beds", "bathrooms_num", "minimum_nights_capped",
            "calculated_host_listings_count"]
check_folds = evaluation.grouped_folds(df[config.GROUP_COL], n_repeats=3)
y_all = df[config.TARGET].to_numpy()

def fold_frames(f, cols, variant):
    tr, te = df.iloc[f["train"]][cols + ["snapshot"]].copy(), df.iloc[f["test"]][cols + ["snapshot"]].copy()
    if variant == "log":
        for c in LOG_COLS:
            tr[c], te[c] = np.log1p(tr[c]), np.log1p(te[c])
    if variant == "price within year":  # price divided by the training fold median price of the same snapshot
        med = tr.groupby("snapshot")["price_capped"].median()
        for d in (tr, te):
            d["price_capped"] = d["price_capped"] / d["snapshot"].map(med)
    return tr[cols], te[cols]

def check_cv(feature_set, model_fn, variant):
    n_, c_ = features.get_feature_set(feature_set, df)
    out = []
    for f in check_folds:
        tr, te = fold_frames(f, n_ + c_, variant)
        pipe = evaluation.make_pipeline(n_, c_, model_fn()).fit(tr, y_all[f["train"]])
        out.append(evaluation.rmse(y_all[f["test"]], pipe.predict(te)))
    return np.array(out)

def paired(a_, b_):  # positive gain means b_ has the smaller error
    gain, t, p = evaluation.corrected_resampled_ttest(a_ - b_, len(check_folds[0]["train"]), len(check_folds[0]["test"]))
    return gain, p

ridge = lambda: RidgeCV(alphas=np.logspace(-3, 3, 13))
r = {(fs, v): check_cv(fs, ridge, v) for fs in ["attributes", "combined"] for v in ["raw", "log"]}
rows = []
for fs in ["attributes", "combined"]:
    gain, p = paired(r[(fs, "raw")], r[(fs, "log")])
    rows.append({"comparison": f"Ridge, {fs}, log against raw", "RMSE raw or first": r[(fs, "raw")].mean(),
                 "RMSE log or second": r[(fs, "log")].mean(), "gain": gain, "p": p})
for v in ["raw", "log"]:
    gain, p = paired(r[("attributes", v)], r[("combined", v)])
    rows.append({"comparison": f"Ridge, {v} features, combined against attributes (H2)",
                 "RMSE raw or first": r[("attributes", v)].mean(), "RMSE log or second": r[("combined", v)].mean(),
                 "gain": gain, "p": p})
log_check = pd.DataFrame(rows).set_index("comparison")
log_check.to_csv(config.TABLES / "check_log_transform.csv")
log_check.round(4)"""),
    found("log_check"),
    step(18, "Test price measured within each year",
         "Notebook 01 found that the 2026 price was collected in a different way and sits about a third higher for the "
         "same listings. This step tests whether comparing each price with the typical price of its own year changes "
         "the errors.",
         "Each price is divided by the median price of its snapshot, taken from the training fold only, so a listing "
         "priced at the typical level scores 1 in either year. Ridge and XGBoost (fixed settings, 400 trees, learning rate "
         "0.05, depth 6) on the combined set are compared with the raw price over the same 15 folds."),
    code("""xgb = lambda: XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                           tree_method="hist", random_state=config.SEED, n_jobs=-1, verbosity=0)
rows = []
for name, fn in [("Ridge", ridge), ("XGBoost", xgb)]:
    raw = r[("combined", "raw")] if name == "Ridge" else check_cv("combined", fn, "raw")
    rel = check_cv("combined", fn, "price within year")
    gain, p = paired(raw, rel)
    rows.append({"model": name, "RMSE raw price": raw.mean(), "RMSE price within year": rel.mean(), "gain": gain, "p": p})
price_check = pd.DataFrame(rows).set_index("model")
price_check.to_csv(config.TABLES / "check_price_within_year.csv")
price_check.round(4)"""),
    found("price_check"),
    step(19, "Prepare the classification target",
         "For one check the question becomes yes or no. Is this listing above the middle rating? This step checks that the "
         "yes and no groups are about the same size.",
         "Median split. When classes are balanced, no resampling (such as SMOTE) or class weights are needed. In the "
         "models the median is taken from each training fold, so the threshold never uses test data."),
    code("""thr = df[config.TARGET].median()
label = (df[config.TARGET] > thr).astype(int)
print(f"Median rating {thr}. Share above the median: {label.mean():.1%}")
print("By snapshot:", df.assign(high=label).groupby("snapshot")["high"].mean().round(3).to_dict())
print(f"Listings exactly at the median: {(df[config.TARGET] == thr).mean():.1%}")"""),
    found("class_balance"),
    step(20, "Check rating band balance",
         "There are far fewer weak listings than strong ones, so the computer mostly learns from strong listings.",
         "Shares per rating band. Notebook 07b tests weights that give each band equal total weight. Weighting was chosen "
         "over oversampling such as SMOTE, which invents or copies rows, and copies of one listing could land on both "
         "sides of a split."),
    code("""bands = pd.cut(df[config.TARGET], [0, 4.5, 4.75, 5.01], right=False, labels=[b[2] for b in config.RATING_BANDS])
bands.value_counts(normalize=True).reindex([b[2] for b in config.RATING_BANDS]).round(3)"""),
    found("bands"),
    step(21, "Prove the test data stays separate",
         "This step checks that no listing is in both the learning part and the test part, and that typical values and scaling "
         "are learned only from the learning part. This keeps the test fair, like hiding the exam questions while studying.",
         "Builds the grouped folds, checks listing overlap, fits the preprocessor on one training fold and applies it to "
         "its test fold."),
    code("""folds = evaluation.grouped_folds(df[config.GROUP_COL], n_repeats=1)
ids = df[config.GROUP_COL].to_numpy()
overlap = max(len(set(ids[f["train"]]) & set(ids[f["test"]])) for f in folds)
print(f"Folds: {len(folds)}. Largest number of listings in both train and test of a fold: {overlap}")
f0 = folds[0]
prep = features.build_preprocessor(num, cat)
Xtr = prep.fit_transform(df.iloc[f0["train"]][num + cat]); Xte = prep.transform(df.iloc[f0["test"]][num + cat])
names = prep.get_feature_names_out()
print(f"Columns after preprocessing: {Xtr.shape[1]} ({len(num)} numeric, {Xtr.shape[1] - len(num)} one hot)")
i = list(names).index("price_capped")
print(f"Scaled price, train fold mean {Xtr[:, i].mean():.3f} and sd {Xtr[:, i].std():.3f}, test fold mean {Xte[:, i].mean():.3f}")"""),
    found("pipeline"),
    step(22, "Save the modelling table",
         "The finished table is saved so every model, test and the final tool use exactly the same listings.",
         "Writes `modelling_table.parquet`."),
    code("""df.to_parquet(config.PROCESSED / "modelling_table.parquet", index=False)
print(f"Modelling table: {len(df):,} rows from {df['id'].nunique():,} listings, {len(sets['combined'][0]) + len(sets['combined'][1])} combined features")"""),
    found("save04"),
    md("""## Notebook Summary

{{sum04}}"""),
]

# ══════════════════════════════════════════════════════════════════════
B["09_research_conclusions"] = [
    intro("09 Research Conclusions",
          "This notebook brings every result together and answers the three research questions and three hypotheses in one place, "
          "with the evidence behind each answer and what the answers do and do not show.",
          ["Answer RQ1, RQ2 and RQ3 with numbers.", "Give a verdict on H1, H2 and H3.",
           "Check whether the verdicts survive the robustness checks.", "State honestly what the study can and cannot claim."],
          ["Load the tools", "Collect the main results", "Answer RQ1", "Answer RQ2", "Answer RQ3",
           "Check the verdicts against the robustness tests", "Check the artefact on unseen listings",
           "Test ways to improve accuracy", "Turn the results into business terms"],
          "Every objective and research question. This notebook only reads saved results, so it runs in seconds."),
    md("""### The research questions and hypotheses (from the proposal)

| | Question or claim |
|---|---|
| RQ1 | How accurately do listing attributes alone predict guest satisfaction? |
| RQ2 | How accurately does review sentiment alone predict it, and does combining both improve on either? |
| RQ3 | Which features matter most, and do they stay stable between the 2025 and 2026 snapshots? |
| H1 | Listing attributes predict ratings more accurately than a model that always predicts the average. |
| H2 | Adding review sentiment to listing attributes predicts ratings more accurately than attributes alone. |
| H3 | At least three of the five most important features are the same in both snapshots. |

**A note on "proving".** In simple words, a test can show that a result is very unlikely to be luck, but it cannot
prove a claim is true forever. So a hypothesis is described as **supported** or **not supported**.
**Technical note.** Hypothesis tests either reject the null hypothesis H₀ at the 5% level or fail to reject it. Rejecting
H₀ supports H₁ for this data, these models and this period, and nothing beyond that."""),
    *setup_step(1),
    step(2, "Collect the main results",
         "This step opens the saved results from notebooks 05 to 08.",
         "Reads `cv_results.csv` and the test tables. Each figure below is an average over the 15 grouped test rounds."),
    code("""cv = pd.read_csv(config.TABLES / "cv_results.csv")
summary = cv.groupby(["feature_set", "model"])[["rmse", "mae", "r2"]].mean()
base = summary.loc[("attributes", "baseline")]
summary["RMSE cut vs average"] = 1 - summary["rmse"] / base["rmse"]
summary.round(3)"""),
    found("c09_summary"),
    step(3, "Answer RQ1",
         "How good are listing details alone at guessing the stars?",
         "Attributes only models against the mean baseline, with the H1 corrected resampled t tests."),
    code("""tests = pd.read_csv(config.TABLES / "hypothesis_tests.csv")
display(summary.loc["attributes"].round(3))
tests[tests.hypothesis == "H1"][["a", "b", "gain", "p", "significant"]].round(4)"""),
    md("""**Answer to RQ1.** Listing details alone predict the rating better than guessing the average, but only moderately.
The best model cuts the error by about 18% and explains about a third of the differences between listings.

**Technical note.** Attributes RMSE 0.206 (Random Forest) against 0.252 for the mean baseline, R squared 0.33.
**H1 is supported** for all three models (gains 0.029 to 0.046 RMSE, all p < 0.001)."""),
    step(4, "Answer RQ2",
         "How good are reviews alone, and does using both do better than either one?",
         "Sentiment only and combined models, with the H2 tests against attributes alone and against sentiment alone."),
    code("""display(summary.loc[["sentiment", "combined"]].round(3))
tests[tests.hypothesis.str.startswith("H2")][["hypothesis", "a", "b", "gain", "p", "significant"]].round(4)"""),
    md("""**Answer to RQ2.** Reviews alone predict the rating a little better than listing details alone. Using both does best
of all, cutting the error by about 28% and explaining about half of the differences between listings. Combining the two
beats each one on its own.

**Technical note.** Sentiment RMSE about 0.198 (R squared 0.38). Combined RMSE 0.181 (R squared 0.48). **H2 is
supported** for all three models, combined beats attributes by 0.025 to 0.037 and beats sentiment by 0.012 to 0.017, all
p < 0.001."""),
    step(5, "Answer RQ3",
         "Which details matter most, and are they the same in both years?",
         "Grouped SHAP top five per snapshot (notebook 06) and agreement between models (notebook 06b)."),
    code("""shap_snap = pd.read_csv(config.TABLES / "shap_by_snapshot.csv", index_col=0)
top = {s: list(shap_snap[s].sort_values(ascending=False).index[:5]) for s in shap_snap.columns}
shared = [g for g in top[shap_snap.columns[0]] if g in top[shap_snap.columns[1]]]
rho = stats.spearmanr(shap_snap.iloc[:, 0], shap_snap.iloc[:, 1])[0]
print(f"Top five shared: {len(shared)} of 5. H3 needs 3. Rank agreement across all groups: {rho:.2f}")
display(pd.DataFrame(top))
pd.read_csv(config.TABLES / "model_agreement.csv")"""),
    md("""**Answer to RQ3.** The details that matter most are how happy the reviews sound, being a superhost, how many listings
the host runs, how often guests were unhappy, and the number of amenities. They are exactly the same five, in the same
order, in September 2025 and September 2026, and all three models agree on the top two.

**Technical note.** Top five overlap 5 of 5, rank agreement 0.97 across all 28 groups. **H3 is supported.** Between
models, the top five overlap by 3 or 4. The host's number of listings ranks third for the tree models but ninth for
Ridge, so that predictor is stated with more caution."""),
    step(6, "Check the verdicts against the robustness tests",
         "This step checks whether the answers change when the setup changes, like asking the same question in different ways.",
         "Reads the test tables from notebooks 07 and 07b."),
    code("""rows = []
for name, file in [("Classification (H1, H2)", "classification_tests.csv"), ("Without superhost", "no_superhost_tests.csv"),
                   ("Ten or more reviews (H2)", "recheck_10_tests.csv")]:
    t = pd.read_csv(config.TABLES / file)
    rows.append({"check": name, "tests": len(t), "significant": int(t["significant"].sum()), "largest p": t["p"].max()})
pd.DataFrame(rows).set_index("check")"""),
    md("""**What was found.** Every robustness test agrees with the main results. H1 and H2 hold when the question becomes
above or below the middle rating, when superhost status is removed, and when only listings with ten or more reviews are
used.

**Technical note.** All 15 robustness tests are significant at 5%. Giving weak listings more weight (notebook 07b)
lowers their error but raises the overall error a little, a trade off rather than a contradiction."""),
    step(7, "Check the artefact on unseen listings",
         "This step checks the final tool on listings it never saw while learning.",
         "Reads `artefact_holdout.csv` from notebook 08."),
    code("""pd.read_csv(config.TABLES / "artefact_holdout.csv", index_col=0).round(3)"""),
    md("""**What was found.** The tool is off by about a tenth of a star on a typical new listing, against about a sixth of a
star when guessing the average. This matches the cross validated results, so the models did not just memorise the
training data.

**Technical note.** RMSE 0.159 against 0.211 and MAE 0.114 against 0.164 on 312 rows from 201 unseen listings."""),
    step(8, "Test ways to improve accuracy",
         "This step collects the improvement tests from notebook 07c, to see what would make the guesses better next time.",
         "Reads `improvement_tests.csv` and `complaint_themes.csv`. Fixed typical settings, the same 15 grouped folds and the "
         "corrected resampled t test. These are extensions beyond the proposal, so they do not change the H1 to H3 verdicts."),
    code("""improve = pd.read_csv(config.TABLES / "improvement_tests.csv", index_col=0)
display(pd.read_csv(config.TABLES / "complaint_themes.csv", index_col=0).round(3))
improve.round(4)"""),
    found("c09_improve"),
    step(9, "Turn the results into business terms",
         "Numbers like RMSE mean little to a host. This step turns the results into plain measures, such as how many weak "
         "listings the tool would catch early, and how ratings differ between kinds of hosts and listings.",
         "Flagging uses the out of fold predictions of the best combined model from notebook 05 Step 12, so every listing "
         "is judged by a model that never saw it. Precision is the share of flagged listings that are truly below 4.5, recall "
         "the share of listings below 4.5 that get flagged. Predictor gaps are medians and shares below 4.5 in the modelling "
         "sample. They describe associations, not causes."),
    code("""oof = pd.read_csv(config.TABLES / "oof_predictions.csv")
weak = oof["actual"] < 4.5
rows = []
for cut in [4.5, 4.6, 4.65, 4.7]:
    flag = oof["predicted"] < cut
    rows.append({"flag when predicted below": cut, "share of listings flagged": flag.mean(),
                 "flagged that are truly below 4.5 (precision)": weak[flag].mean(), "weak listings caught (recall)": flag[weak].mean()})
flags = pd.DataFrame(rows).set_index("flag when predicted below")
top = oof.nsmallest(len(oof) // 10, "predicted")
print(f"Listings below 4.5 overall: {weak.mean():.1%}. In the 10% with the lowest predictions: {(top['actual'] < 4.5).mean():.1%}, "
      f"which holds {(top['actual'] < 4.5).sum() / weak.sum():.1%} of all weak listings")
display(flags.round(3))
df = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
groups = {
    "Superhost": df["host_is_superhost_bin"].map({1.0: "yes", 0.0: "no"}),
    "Host listings": pd.cut(df["calculated_host_listings_count"], [0, 1, 5, 20, 100, 10 ** 5],
                            labels=["1", "2 to 5", "6 to 20", "21 to 100", "over 100"]),
    "Unhappy English reviews": np.where(df["sentiment_neg_share"] > 0, "at least one", "none"),
    "Amenities": pd.qcut(df["amenities_count"], 4, labels=["fewest quarter", "second", "third", "most quarter"]),
    "Room type": df["room_type"]}
rows = []
for name, gcol in groups.items():
    for level, g in df.groupby(gcol, observed=True):
        rows.append({"predictor": name, "group": level, "listings": len(g), "median rating": g[config.TARGET].median(),
                     "share below 4.5": (g[config.TARGET] < 4.5).mean()})
predictors = pd.DataFrame(rows).set_index(["predictor", "group"])
predictors.to_csv(config.TABLES / "business_predictors.csv")
predictors.round(3)"""),
    found("c09_business"),
    md("""{{business_breakdown}}"""),
    md("""## Notebook Summary

### Do the results support the research claims?

| Claim | Verdict | Key evidence |
|---|---|---|
| RQ1 | Answered | Attributes cut error by about 18%, R squared 0.33 |
| H1 | **Supported** | All 3 models, p < 0.001, holds in every robustness check |
| RQ2 | Answered | Sentiment alone R squared 0.38, both together 0.48 |
| H2 | **Supported** | All 3 models beat attributes and sentiment alone, p < 0.001, holds in every robustness check |
| RQ3 | Answered | Review tone, superhost status, host's number of listings, negative reviews, amenities |
| H3 | **Supported** | Same top 5 in both years, rank agreement 0.97 |

**In simple words.** Yes. The results back up all three claims. Listing details help predict the stars, reviews help
even more, and the main reasons stayed the same across the year the new rules began.

### What the study can claim

* Listing details and review tone together predict Malta Airbnb ratings much better than guessing, for established
  listings with English reviews.
* What guests write adds information that listing details miss.
* The main predictors were stable between September 2025 and September 2026.

### What the study cannot claim

* **It does not show cause and effect.** It shows which details go with higher ratings, not that changing them will
  raise a rating. For example, superhosts have higher ratings partly because the badge is earned through high ratings.
* **Part of the H2 gain is built in.** Reviews and ratings come from the same guests, so they are expected to agree.
* **It does not show the 2026 rules had no effect.** Three months is early, and stable predictors are not the same as no
  change in the market.
* **It does not cover every listing.** Newer and weaker listings with fewer than three English reviews are under
  represented, and four in ten reviews are not in English.
* **It is not precise for weak listings.** Errors of about a quarter to a third of a star remain below 4.5.

### Objectives check

| Objective | Achieved? | Evidence |
|---|---|---|
| Prepare and check the data (Objective 2) | Yes | Notebooks 01, 02 and 04 |
| Score review sentiment (Objective 3) | Yes | Notebook 03, 281,089 English reviews scored |
| Compare models and feature sets (Objective 4) | Yes | Notebook 05, H1 and H2 supported |
| Explain predictions and test stability (Objective 5) | Yes | Notebooks 06 and 06b, H3 supported |
| Test robustness (Objective 6) | Yes | Notebooks 07 and 07b, all 15 tests significant |
| Build and test the artefact | Yes | Notebook 08, 15 of 15 tests pass |
| Find ways to improve accuracy (extension) | Yes | Notebook 07c, complaint themes raise R squared to 0.53 |
| Explain the outcome in business terms | Yes | Step 9 and the business breakdown above |

### Limitations and challenges

* Five host fields, such as response speed, were blank in the 2026 export and could not be studied.
* The 2026 price comes from a stay quote and is about a third higher for the same listings. Measuring price within each year made no difference to the errors (notebook 04).
* Ridge uses untransformed features as fixed in the proposal. A log transform would cut its error by up to 0.005 stars, without changing the H2 answer (notebook 04).
* Accuracy is close to the limit of overall review mood and listing details. Counting complaint themes in reviews was the
  only large improvement found (notebook 07c), and it is reported as an extension beyond the proposal.
* The run is heavy for a two core laptop, so long steps save their progress and notebooks are run one at a time.
* Results describe one market, one season and two snapshots, so they should be retested as more snapshots appear."""),
]
