"""Builds notebooks 00 to 08 from the cell lists below (run once after editing)."""
from pathlib import Path

import nbformat as nbf

from add_commentary import with_commentary


NB = Path(__file__).resolve().parent / "notebooks"
SETUP = """import sys, warnings
from pathlib import Path
PROJECT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "config.py").exists()), None)
if PROJECT is None:
    raise FileNotFoundError(f"The project folder was not found from {Path.cwd()}. Open this notebook from the notebooks "
                            "folder inside 3_Project_code/project, the folder that also holds src, data and results.")
sys.path.insert(0, str(PROJECT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from src import config, data_prep, sentiment, features, evaluation, explain, style
style.apply()
print("FAST_MODE =", config.FAST_MODE)"""


def md(t):
    return nbf.v4.new_markdown_cell(t.strip())


def code(t):
    return nbf.v4.new_code_cell(t.strip())


BOOKS = {}

BOOKS["00_project_setup"] = [
    md("""# 00 Project setup
Records library versions and every setting from `src/config.py`, so a reader can repeat the study exactly
(Proposal 6, Required Resources; Design chapter 3.10)."""),
    code(SETUP),
    code("""import platform, sklearn, xgboost, shap, scipy, langid, vaderSentiment
versions = pd.DataFrame({"package": ["python", "pandas", "numpy", "scikit-learn", "xgboost", "shap", "scipy", "langid", "vaderSentiment"],
    "version": [platform.python_version(), pd.__version__, np.__version__, sklearn.__version__, xgboost.__version__,
                shap.__version__, scipy.__version__, getattr(langid, "__version__", "1.1.6"), "3.3.2"]})
versions.to_csv(config.TABLES / "environment_versions.csv", index=False)
versions"""),
    code("""settings = {k: getattr(config, k) for k in ["SEED", "TARGET", "MIN_ENGLISH_REVIEWS", "RECHECK_ENGLISH_REVIEWS",
    "PRICE_CAP", "MIN_NIGHTS_CAP", "RF_TREES", "ROBUST_REPEATS", "NEGATIVE_COMPOUND", "N_FOLDS", "N_REPEATS", "INNER_FOLDS", "N_ITER", "ALPHA",
    "CORR_THRESHOLD", "SHAP_SAMPLE", "STABILITY_TOP_K", "STABILITY_MIN_OVERLAP"]}
pd.Series(settings, name="value").to_frame().to_csv(config.TABLES / "proposal_settings.csv")
pd.Series(settings, name="value").to_frame()"""),
]

BOOKS["01_data_ingestion"] = [
    md("""# 01 Data ingestion
Loads both Inside Airbnb snapshots (Objective 2). Listing ids exceed 2^53, so they are read as text.
Outputs the snapshot overlap and the fields that are empty in one snapshot."""),
    code(SETUP),
    code("""listings = {s: data_prep.read_listings(s) for s in config.SNAPSHOTS}
for s, df in listings.items():
    print(s, f"{len(df):,} listings, scraped {df['last_scraped'].min()} to {df['last_scraped'].max()}")
both = set(listings[config.SNAPSHOT_KEYS[0]]["id"]) & set(listings[config.SNAPSHOT_KEYS[1]]["id"])
print(f"In both snapshots: {len(both):,} ({len(both)/len(listings[config.SNAPSHOT_KEYS[0]]):.1%} of 2025, {len(both)/len(listings[config.SNAPSHOT_KEYS[1]]):.1%} of 2026)")"""),
    md("""## Fields empty in one snapshot
The 2026 exports leave several host fields empty for every listing. They are excluded from all feature sets
(`config.SNAPSHOT_GAP_COLUMNS`), and host tenure is rebuilt from a field present in both."""),
    code("""check = config.SNAPSHOT_GAP_COLUMNS + ["host_is_superhost", "bedrooms", "beds", "bathrooms_text", "price", config.TARGET]
gaps = data_prep.snapshot_missingness(listings, check)
gaps.to_csv(config.TABLES / "snapshot_missingness.csv")
gaps"""),
    code("""a, b = listings[config.SNAPSHOT_KEYS[0]], listings[config.SNAPSHOT_KEYS[1]]
h = a.drop_duplicates("host_id")[["host_id", "host_since"]].merge(
    b.drop_duplicates("host_id")[["host_id", "hosts_time_as_user_years", "hosts_time_as_user_months"]], on="host_id")
from_since = (pd.Timestamp(config.SNAPSHOTS[config.SNAPSHOT_KEYS[1]]["date"]) - pd.to_datetime(h["host_since"])).dt.days / 365.25
rebuilt = h["hosts_time_as_user_years"] + h["hosts_time_as_user_months"] / 12
agree = ((from_since - rebuilt).abs() * 12 <= 2).mean()
print(f"Hosts in both snapshots: {len(h):,}. Rebuilt tenure within two months of host_since: {agree:.1%}")"""),
    code("""reviews = pd.concat([data_prep.read_reviews(s, usecols=("listing_id", "id", "date")) for s in config.SNAPSHOTS])
print(f"Review rows: {len(reviews):,}. Unique reviews: {reviews['id'].nunique():,}")
pd.concat(listings.values(), ignore_index=True).to_parquet(config.PROCESSED / "listings_raw.parquet", index=False)"""),
]

BOOKS["02_cleaning_and_eda"] = [
    md("""# 02 Cleaning and exploration
Builds host controlled attributes (Proposal 5.3), shows the rating ceiling and checks the leakage rule."""),
    code(SETUP),
    code("""raw = pd.read_parquet(config.PROCESSED / "listings_raw.parquet")
centroids = data_prep.locality_centroids()
clean = pd.concat([data_prep.clean_listings(raw[raw.snapshot == s], centroids) for s in config.SNAPSHOTS], ignore_index=True)
clean["property_type_grouped"] = data_prep.property_group(clean["property_type"])
clean["region_grouped"] = data_prep.group_rare(clean["locality"], config.TOP_LOCALITIES)
print(f"{len(clean):,} rows, {clean['locality'].nunique()} localities")
clean[["price", "price_capped", "accommodates", "bathrooms_num", "amenities_count", "host_tenure_years"]].describe().T"""),
    md("""## The rating ceiling
Ratings bunch near the top, so a model can look accurate by predicting values near 5. This is why every model is judged
against a mean baseline and by rating band."""),
    code("""rated = clean[clean[config.TARGET].notna()]
y = rated[config.TARGET]
ceiling = pd.DataFrame({"value": [len(rated), y.median(), (y == 5).mean(), (y >= 4.75).mean(), (y >= 4.5).mean()]},
    index=["rated listings", "median", "share exactly 5", "share 4.75 or more", "share 4.5 or more"])
ceiling.to_csv(config.TABLES / "rating_ceiling.csv")
fig, ax = plt.subplots()
ax.hist(y, bins=np.arange(1, 5.05, 0.05), color="#3B6EA8")
ax.set(xlabel="Overall rating out of 5", ylabel="Listings", title="Ratings bunch near the top")
style.save(fig, config.FIGURES / "rating_distribution.png")
ceiling"""),
    md("""## Leakage check
The six category ratings are parts of the overall rating, so they are excluded (Kaufman et al., 2012)."""),
    code("""leak = rated[config.LEAKAGE_COLUMNS + [config.TARGET]].corr(method="spearman")[config.TARGET].drop(config.TARGET)
leak.round(2).to_frame("spearman_with_rating").to_csv(config.TABLES / "leakage_correlations.csv")
clean = clean.drop(columns=config.LEAKAGE_COLUMNS)
clean.to_parquet(config.PROCESSED / "listings_clean.parquet", index=False)
leak.round(2)"""),
]

BOOKS["03_sentiment_vader"] = [
    md("""# 03 Sentiment scoring (VADER)
Objective 3. Each unique review is scored once (the 2026 file repeats most 2025 reviews), English only, in batches so a
slow laptop can resume (Risks 9.1). Only ids, language and scores are saved, never review text (Ethics 7)."""),
    code(SETUP),
    code("""reviews = pd.concat([data_prep.read_reviews(s) for s in config.SNAPSHOTS], ignore_index=True)
scores = sentiment.score_unique_reviews(reviews, config.PROCESSED / "review_scores.parquet")
lang = scores["lang"].value_counts(normalize=True).head(8)
print(f"Unique reviews scored: {len(scores):,}. English share: {lang.get('en', 0):.1%}")
lang.round(3)"""),
    code("""listing_sent = sentiment.aggregate_listing_sentiment(reviews[["snapshot", "listing_id", "id"]], scores)
listing_sent.to_parquet(config.PROCESSED / "listing_sentiment.parquet", index=False)
en_by_snapshot = reviews.merge(scores, on="id").groupby("snapshot")["lang"].apply(lambda s: (s == "en").mean())
print(en_by_snapshot.round(3))
listing_sent.describe().T"""),
    code("""fig, ax = plt.subplots()
ax.hist(scores["compound"].dropna(), bins=50, color="#4E9A6B")
ax.set(xlabel="VADER compound score", ylabel="English reviews", title="Most English reviews score strongly positive")
style.save(fig, config.FIGURES / "vader_distribution.png")"""),
]

BOOKS["04_feature_sets"] = [
    md("""# 04 Feature sets and modelling table
Joins attributes and sentiment, applies the sample rules and records every row count (Design chapter, Table 3.1)."""),
    code(SETUP),
    code("""clean = pd.read_parquet(config.PROCESSED / "listings_clean.parquet")
sent = pd.read_parquet(config.PROCESSED / "listing_sentiment.parquet")
df = clean.merge(sent, on=["snapshot", "id"], how="left")
df["n_reviews_en"] = df["n_reviews_en"].fillna(0).astype(int)
steps = []
def log(label, frame):
    steps.append({"step": label, **{s: int((frame.snapshot == s).sum()) for s in config.SNAPSHOTS},
                  "rows": len(frame), "listings": frame["id"].nunique()})
log("All listings", df)
df = df[df[config.TARGET].notna()]; log("With an overall rating", df)
df = df[df["n_reviews_en"] >= config.MIN_ENGLISH_REVIEWS]; log(f"With {config.MIN_ENGLISH_REVIEWS} or more English reviews", df)
df["recheck_10"] = (df["n_reviews_en"] >= config.RECHECK_ENGLISH_REVIEWS).astype(int)
log(f"Of which {config.RECHECK_ENGLISH_REVIEWS} or more English reviews (recheck)", df[df.recheck_10 == 1])
row_counts = pd.DataFrame(steps)
row_counts.to_csv(config.TABLES / "row_counts.csv", index=False)
row_counts"""),
    md("""## Feature sets
The same rows feed all three sets. The guard in `get_feature_set` refuses leaked or gap columns."""),
    code("""sets = {s: features.get_feature_set(s, df) for s in config.FEATURE_SETS}
pd.DataFrame([{"feature_set": s, "numeric": len(n), "categorical": len(c), "columns": ", ".join(n + c)}
              for s, (n, c) in sets.items()]).to_csv(config.TABLES / "feature_sets.csv", index=False)
{s: len(n) + len(c) for s, (n, c) in sets.items()}"""),
    code("""num, cat = sets["combined"]
missing = df[num + cat].isna().mean().sort_values(ascending=False)
missing[missing > 0].round(3).to_frame("share_missing").to_csv(config.TABLES / "feature_missingness.csv")
corr_map = explain.correlation_groups(df, num)
groups = {g for g in corr_map.values() if " + " in g}
print("Correlated groups (|rho| > 0.7):", groups)
missing[missing > 0].round(3)"""),
    code("""df.to_parquet(config.PROCESSED / "modelling_table.parquet", index=False)
print(f"Modelling table: {len(df):,} rows from {df['id'].nunique():,} listings")"""),
]

BOOKS["05_modelling_and_ablation"] = [
    md("""# 05 Modelling and ablation"""),
    code(SETUP),
    code("""df = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
if config.FAST_MODE:
    df = evaluation.fast_sample(df)
folds = evaluation.grouped_folds(df[config.GROUP_COL])
ids = df[config.GROUP_COL].to_numpy()
fold_table = pd.DataFrame([{"repeat": f["repeat"] + 1, "fold": f["fold"] + 1, "train rows": len(f["train"]), "test rows": len(f["test"]),
                            "test listings": len(set(ids[f["test"]])),
                            "listings in both parts": len(set(ids[f["train"]]) & set(ids[f["test"]])),
                            "test share below 4.5": (df[config.TARGET].to_numpy()[f["test"]] < 4.5).mean()} for f in folds])
print(f"{len(df):,} rows from {df[config.GROUP_COL].nunique():,} listings, {len(folds)} outer folds")
fold_table.round(3)"""),
    code("""num, cat = features.get_feature_set("combined", df)
example = evaluation.make_pipeline(num, cat, evaluation.model_and_space("xgboost", "regression")[0])
print("Every model is fitted as preprocessing plus model in one pipeline, refitted on each training fold.")
features.describe_pipeline(example)"""),
    code("""rows = []
for m in config.MODEL_NAMES:
    model, space = evaluation.model_and_space(m, "regression")
    for k, v in space.items():
        desc = str(v)
        if hasattr(v, "dist"):  # scipy distributions sampled by the random search
            name, args = v.dist.name, v.args
            desc = {"loguniform": f"log uniform {args[0]:g} to {args[1]:g}", "randint": f"whole numbers {args[0]} to {args[1] - 1}",
                    "uniform": f"uniform {args[0]:g} to {args[0] + args[1]:g}"}.get(name, name)
        rows.append({"model": m, "setting": k.replace("model__", ""), "values searched": desc})
search_plan = pd.DataFrame(rows)
print(f"Random search, {config.N_ITER_RUN} settings per model, scored by RMSE on {config.INNER_FOLDS_RUN} inner grouped folds "
      "inside each outer training fold (nested cross validation).")
search_plan"""),
    code("""runs = [evaluation.cached("main_attributes_baseline", evaluation.run_cv, df, "attributes", "baseline", folds)]
for fs in config.FEATURE_SETS:
    for m in config.MODEL_NAMES:
        runs.append(evaluation.cached(f"main_{fs}_{m}", evaluation.run_cv, df, fs, m, folds))
        print("done", fs, m)
cv = pd.concat(runs, ignore_index=True)
cv.to_csv(config.TABLES / "cv_results.csv", index=False)
summary = cv.groupby(["feature_set", "model"])[["rmse", "mae", "r2"]].mean().sort_values("rmse")
summary"""),
    code("""spread = cv.groupby(["feature_set", "model"]).agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"), rmse_min=("rmse", "min"),
                                                  rmse_max=("rmse", "max"), r2_mean=("r2", "mean"), r2_sd=("r2", "std")).sort_values("rmse_mean")
spread.to_csv(config.TABLES / "cv_spread.csv")
order = spread.index.tolist()
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.boxplot([cv[(cv.feature_set == fs) & (cv.model == m)]["rmse"] for fs, m in order], vert=True, widths=0.6)
ax.set_xticks(range(1, len(order) + 1), [f"{fs}\\n{m}" for fs, m in order], fontsize=8)
ax.set(ylabel="RMSE in each of the 15 test folds", title="Cross validation scores, fold by fold")
plt.tight_layout(); style.save(fig, config.FIGURES / "cv_fold_scores.png"); plt.show()
spread.round(4)"""),
    code("""import ast, re
def parse_params(s):
    return ast.literal_eval(re.sub(r"np\\.float64\\(([^)]*)\\)", r"\\1", s)) if isinstance(s, str) and s != "{}" else {}
rows = []
for m in config.MODEL_NAMES:
    chosen = pd.DataFrame([parse_params(p) for p in cv[(cv.feature_set == "combined") & (cv.model == m)]["params"]])
    for c in chosen:
        v = chosen[c]
        typical = v.mode().iloc[0] if v.dtype == object or v.nunique() <= 5 else round(float(v.median()), 4)
        rows.append({"model": m, "setting": c.replace("model__", ""), "typical choice": typical,
                     "range chosen": f"{v.min()} to {v.max()}" if v.dtype != object else ", ".join(sorted(map(str, v.unique())))})
tuned_settings = pd.DataFrame(rows)
tuned_settings.to_csv(config.TABLES / "tuned_settings_combined.csv", index=False)
tuned_settings"""),
    code("""default_runs = pd.concat([evaluation.cached(f"default_combined_{m}", evaluation.run_cv, df, "combined", m, folds, tune=False)
                          for m in config.MODEL_NAMES], ignore_index=True)
rows = []
for m in config.MODEL_NAMES:
    both = pd.concat([cv[(cv.feature_set == "combined") & (cv.model == m)].assign(model=m + " tuned"),
                      default_runs[default_runs.model == m].assign(model=m + " default")])
    rows.append({"model": m, "RMSE default": both[both.model == m + " default"]["rmse"].mean(),
                 "RMSE tuned": both[both.model == m + " tuned"]["rmse"].mean(),
                 **{k: v for k, v in evaluation.compare(both, ("combined", m + " tuned"), ("combined", m + " default")).items()
                    if k in ("gain", "p", "significant")}})
tuning_gain = pd.DataFrame(rows).set_index("model")
tuning_gain.to_csv(config.TABLES / "tuning_gain.csv")
tuning_gain.round(4)"""),
    code("""band_cols = [c for c in cv.columns if c.startswith("mae_")]
bands = cv.groupby(["feature_set", "model"])[band_cols].mean()
bands.to_csv(config.TABLES / "error_by_band.csv")
bands"""),
    code("""tests = []
for m in config.MODEL_NAMES:
    tests.append({"hypothesis": "H1", **evaluation.compare(cv, ("attributes", m), ("attributes", "baseline"))})
    tests.append({"hypothesis": "H2", **evaluation.compare(cv, ("combined", m), ("attributes", m))})
    tests.append({"hypothesis": "H2 (vs sentiment)", **evaluation.compare(cv, ("combined", m), ("sentiment", m))})
tests = pd.DataFrame(tests)
tests.to_csv(config.TABLES / "hypothesis_tests.csv", index=False)
tests"""),
    code("""fig, ax = plt.subplots()
plot = summary.reset_index()
for i, fs in enumerate(config.FEATURE_SETS):
    sub = plot[plot.feature_set == fs].set_index("model").reindex(config.MODEL_NAMES)
    ax.bar(np.arange(3) + i * 0.27, sub["rmse"], width=0.27, label=fs, color=style.PALETTE[fs])
base = plot[plot.model == "baseline"]["rmse"].iloc[0]
ax.axhline(base, ls="--", color=style.PALETTE["baseline"], label="mean baseline")
ax.set_xticks(np.arange(3) + 0.27, config.MODEL_NAMES); ax.set(ylabel="RMSE (lower is better)", title="RMSE by model and feature set")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=False)
style.save(fig, config.FIGURES / "rmse_by_model.png")"""),
    code("""best = cv[(cv.feature_set == "combined") & (cv.model != "baseline")].groupby("model")["rmse"].mean().idxmin()
num, cat = features.get_feature_set("combined", df)
def out_of_fold():
    rows = []
    best_runs = cv[(cv.feature_set == "combined") & (cv.model == best) & (cv.repeat == 0)].sort_values("fold")
    for f, params in zip([f for f in folds if f["repeat"] == 0], best_runs["params"]):
        pipe = evaluation.make_pipeline(num, cat, evaluation.model_and_space(best, "regression")[0]).set_params(**parse_params(params))
        pipe.fit(df.iloc[f["train"]][num + cat], df[config.TARGET].iloc[f["train"]])
        rows.append(pd.DataFrame({"row": f["test"], "actual": df[config.TARGET].iloc[f["test"]].to_numpy(),
                                  "predicted": pipe.predict(df.iloc[f["test"]][num + cat]), "fold": f["fold"]}))
    return pd.concat(rows, ignore_index=True)
oof = evaluation.cached(f"oof_combined_{best}", out_of_fold)
oof["error"] = oof["predicted"] - oof["actual"]
oof["band"] = pd.cut(oof["actual"], [0, 4.5, 4.75, 5.01], right=False, labels=[b[2] for b in config.RATING_BANDS])
oof.merge(df[["id", "snapshot"]], left_on="row", right_index=True).to_csv(config.TABLES / "oof_predictions.csv", index=False)
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
axes[0].scatter(oof["actual"], oof["predicted"], s=4, alpha=0.3, color="#3B6EA8")
axes[0].plot([1, 5], [1, 5], ls="--", color="#B5443B"); axes[0].set(xlabel="Actual rating", ylabel="Predicted rating",
             title=f"Actual and predicted, {best}, combined")
axes[1].hist(oof["error"], bins=60, color="#3B6EA8"); axes[1].axvline(0, color="black", lw=0.8)
axes[1].set(xlabel="Predicted minus actual", ylabel="Rows", title="Prediction errors")
axes[2].boxplot([oof.loc[oof.band == b, "error"] for b in oof.band.cat.categories], showfliers=False)
axes[2].set_xticks([1, 2, 3], oof.band.cat.categories); axes[2].axhline(0, color="black", lw=0.8)
axes[2].set(ylabel="Predicted minus actual", title="Errors by rating band")
plt.tight_layout(); style.save(fig, config.FIGURES / "actual_vs_predicted.png"); plt.show()
print(f"Every row predicted once, by a model that never saw its listing ({len(oof):,} rows, repeat 1)")
print(f"Mean error {oof['error'].mean():+.4f}, RMSE {np.sqrt((oof['error'] ** 2).mean()):.4f}, correlation actual and predicted "
      f"{np.corrcoef(oof['actual'], oof['predicted'])[0, 1]:.3f}")
oof.groupby("band", observed=True)["error"].agg(["count", "mean", lambda e: e.abs().mean()]).rename(
    columns={"mean": "mean error", "<lambda_0>": "mean absolute error"}).round(3)"""),
]

BOOKS["05_modelling_and_ablation"].append(code("""from xgboost import XGBRegressor
raw = pd.read_parquet(config.PROCESSED / "listings_raw.parquet", columns=["id", "snapshot"] + config.LEAKAGE_COLUMNS)
leak_df = df.merge(raw, on=["id", "snapshot"], how="left")
num, cat = features.get_feature_set("combined", df)
fixed = dict(n_estimators=500, learning_rate=0.02, max_depth=5, subsample=0.8, colsample_bytree=0.55, min_child_weight=5,
             tree_method="hist", random_state=config.SEED, n_jobs=-1, verbosity=0)  # typical tuned settings from Step 7
def leakage_check():
    rows = []
    for f in [f for f in folds if f["repeat"] == 0]:
        for label, cols in [("combined set", num), ("combined set plus the six category scores", num + config.LEAKAGE_COLUMNS)]:
            pipe = evaluation.make_pipeline(cols, cat, XGBRegressor(**fixed))
            pipe.fit(leak_df.iloc[f["train"]][cols + cat], leak_df[config.TARGET].iloc[f["train"]])
            p = pipe.predict(leak_df.iloc[f["test"]][cols + cat]); y = leak_df[config.TARGET].iloc[f["test"]]
            rows.append({"features": label, "fold": f["fold"], "rmse": evaluation.rmse(y, p),
                         "r2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()})
    return pd.DataFrame(rows)
leak_runs = evaluation.cached("leakage_demo", leakage_check)
leak_table = leak_runs.groupby("features")[["rmse", "r2"]].mean()
leak_table.to_csv(config.TABLES / "leakage_demo.csv")
print("Spearman correlation of each category score with the overall rating:",
      leak_df[config.LEAKAGE_COLUMNS + [config.TARGET]].corr(method="spearman")[config.TARGET].drop(config.TARGET).round(2).to_dict())
leak_table.round(4)"""))

BOOKS["05b_all_metrics"] = [
    md("""# 05b All evaluation metrics"""),
    code(SETUP),
    code("""df = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
if config.FAST_MODE:
    df = evaluation.fast_sample(df)
folds = evaluation.grouped_folds(df[config.GROUP_COL])
cv = pd.read_csv(config.TABLES / "cv_results.csv")
cls = pd.read_csv(config.TABLES / "classification_results.csv")
CONFIGS = [("attributes", "baseline")] + [(fs, m) for fs in config.FEATURE_SETS for m in config.MODEL_NAMES]
print(f"{len(df):,} rows, {len(folds)} regression folds, {cls.fold.nunique()} classification folds, {len(CONFIGS)} configurations")"""),
    code("""reg_preds = {}
for fs, m in CONFIGS:
    saved = cv[(cv.feature_set == fs) & (cv.model == m)]
    reg_preds[(fs, m)] = evaluation.cached(f"allmetrics_reg_{fs}_{m}", evaluation.refit_predictions, df, fs, m, folds, saved)
check = []
for (fs, m), p in reg_preds.items():
    refit = p.groupby(["repeat", "fold"]).apply(lambda g: evaluation.rmse(g.y, g.pred)).sort_index().to_numpy()
    orig = cv[(cv.feature_set == fs) & (cv.model == m)].sort_values(["repeat", "fold"])["rmse"].to_numpy()
    check.append(np.abs(refit - orig).max())
print(f"Largest difference from the original fold RMSE across all {len(CONFIGS)} configurations: {max(check):.2e}")"""),
    code("""rows = []
for (fs, m), p in reg_preds.items():
    for (rep, fold), g in p.groupby(["repeat", "fold"]):
        rows.append({"feature_set": fs, "model": m, "repeat": rep, "fold": fold,
                     **evaluation.regression_metrics(g.y.to_numpy(), g.pred.to_numpy())})
reg_folds = pd.DataFrame(rows)
reg_folds.to_csv(config.TABLES / "regression_all_metrics_folds.csv", index=False)
cols = ["rmse", "mse", "mae", "median_ae", "mape", "r2", "max_error", "within_0.10", "within_0.25"]
reg_table = reg_folds.groupby(["feature_set", "model"])[cols].mean().sort_values("rmse")
reg_table.to_csv(config.TABLES / "regression_all_metrics.csv")
reg_table.round(4)"""),
    code("""rows = []
for (fs, m), label in [(("combined", "random_forest"), "Combined Random Forest"), (("attributes", "random_forest"), "Attributes Random Forest"),
                       (("attributes", "baseline"), "Mean baseline")]:
    p = reg_preds[(fs, m)]
    for cut in [4.5, 4.6, 4.7]:
        per_fold = []
        for _, g in p.groupby(["repeat", "fold"]):
            weak, flag = (g.y < 4.5).astype(int).to_numpy(), (g.pred < cut).astype(int).to_numpy()
            per_fold.append(evaluation.classification_metrics(weak, flag, -g.pred.to_numpy()))
        mean = pd.DataFrame(per_fold).mean()
        rows.append({"model": label, "flag when predicted below": cut, "share flagged": (p.pred < cut).mean(),
                     **{k: mean[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]}})
warning = pd.DataFrame(rows).set_index(["model", "flag when predicted below"])
warning.to_csv(config.TABLES / "early_warning_metrics.csv")
print("Weak listing = actual rating below 4.5 (13.1% of rows). Averages over the 15 test folds.")
warning.round(3)"""),
    code("""cls_folds = [f for f in folds if f["repeat"] == 0]
cls_preds, rows = {}, []
for fs, m in CONFIGS:
    saved = cls[(cls.feature_set == fs) & (cls.model == m)]
    p = evaluation.cached(f"allmetrics_cls_{fs}_{m}", evaluation.refit_predictions, df, fs, m, cls_folds, saved, task="classification")
    cls_preds[(fs, m)] = p
    for fold, g in p.groupby("fold"):
        rows.append({"feature_set": fs, "model": m, "fold": fold,
                     **evaluation.classification_metrics(g.y.to_numpy(), g.pred.to_numpy(), g.prob.to_numpy())})
cls_folds_tbl = pd.DataFrame(rows)
cls_folds_tbl.to_csv(config.TABLES / "classification_all_metrics_folds.csv", index=False)
saved_acc = cls.groupby(["feature_set", "model"])["accuracy"].mean()
print(f"Largest difference from the original accuracy: {(cls_folds_tbl.groupby(['feature_set', 'model'])['accuracy'].mean() - saved_acc).abs().max():.2e}")
cols = ["accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]
cls_table = cls_folds_tbl.groupby(["feature_set", "model"])[cols].mean().sort_values("roc_auc", ascending=False)
cls_table.to_csv(config.TABLES / "classification_all_metrics.csv")
cls_table.round(3)"""),
    code("""from sklearn.metrics import roc_curve
show = [(("combined", "random_forest"), "Combined, Random Forest"), (("attributes", "random_forest"), "Attributes, Random Forest"),
        (("attributes", "baseline"), "Baseline (most frequent class)")]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
for ax, ((fs, m), label) in zip(axes[:3], show):
    s = cls_folds_tbl[(cls_folds_tbl.feature_set == fs) & (cls_folds_tbl.model == m)][["tn", "fp", "fn", "tp"]].sum()
    cm = np.array([[s.tn, s.fp], [s.fn, s.tp]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum() / 2); ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\\n{cm[i, j] / cm[i].sum():.0%} of row", ha="center", va="center", fontsize=9,
                    color="white" if cm[i, j] > cm.sum() / 4 else "black")
    ax.set_xticks([0, 1], ["Predicted at or below", "Predicted above"], fontsize=8)
    ax.set_yticks([0, 1], ["Actual at or below", "Actual above"], fontsize=8)
    ax.set_title(label, fontsize=10)
for (fs, m), label in [(("combined", "random_forest"), "Combined RF"), (("combined", "xgboost"), "Combined XGBoost"),
                       (("combined", "ridge"), "Combined logistic"), (("sentiment", "random_forest"), "Sentiment RF"),
                       (("attributes", "random_forest"), "Attributes RF")]:
    p = cls_preds[(fs, m)]
    fpr, tpr, _ = roc_curve(p.y, p.prob)
    auc = cls_table.loc[(fs, m), "roc_auc"]
    axes[3].plot(fpr, tpr, lw=1.6, label=f"{label} (AUC {auc:.2f})")
axes[3].plot([0, 1], [0, 1], ls="--", color="grey", lw=1, label="Chance (AUC 0.50)")
axes[3].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves, five folds pooled")
axes[3].legend(fontsize=7, frameon=False, loc="lower right")
plt.tight_layout(); style.save(fig, config.FIGURES / "classification_confusion_roc.png"); plt.show()"""),
]

BOOKS["06_shap_and_stability"] = [
    md("""# 06 SHAP and stability
Objective 5, RQ3 and H3. The best combined model is refitted on each snapshot separately, explained with grouped SHAP
values, and its top 5 groups compared across snapshots. Agreement between the three models is checked too."""),
    code(SETUP),
    code("""df = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
if config.FAST_MODE:
    df = evaluation.fast_sample(df)
cv = pd.read_csv(config.TABLES / "cv_results.csv")
best = cv[(cv.feature_set == "combined") & (cv.model != "baseline")].groupby("model")["rmse"].mean().idxmin()
num, cat = features.get_feature_set("combined", df)
corr_map = explain.correlation_groups(df, num)
print("Best combined model:", best)"""),
    code("""def ranking(frame, model_name):
    folds = evaluation.grouped_folds(frame[config.GROUP_COL], n_repeats=1)
    pipe, n, c, _ = evaluation.fit_final(frame, "combined", model_name, folds)
    X = frame[n + c]
    sample = X.sample(min(config.SHAP_SAMPLE_RUN, len(X)), random_state=config.SEED)
    background = X.sample(min(200, len(X)), random_state=config.SEED + 1)
    return explain.grouped_importance(explain.shap_table(pipe, sample, background), c, corr_map)

by_snapshot = {s: ranking(df[df.snapshot == s].reset_index(drop=True), best) for s in config.SNAPSHOTS}
h3 = explain.stability(by_snapshot[config.SNAPSHOT_KEYS[0]], by_snapshot[config.SNAPSHOT_KEYS[1]])
pd.concat(by_snapshot, axis=1).to_csv(config.TABLES / "shap_by_snapshot.csv")
print("H3 top 5 overlap:", h3["overlap"], "stable:", h3["stable"])
pd.DataFrame({config.SNAPSHOT_KEYS[0]: h3["top_a"], config.SNAPSHOT_KEYS[1]: h3["top_b"]})"""),
    code("""by_model = {m: ranking(df, m) for m in config.MODEL_NAMES}
agreement = explain.model_agreement(by_model)
agreement.to_csv(config.TABLES / "model_agreement.csv", index=False)
pd.concat(by_model, axis=1).to_csv(config.TABLES / "shap_by_model.csv")
agreement"""),
    code("""top = by_snapshot[config.SNAPSHOT_KEYS[1]].head(10)[::-1]
fig, ax = plt.subplots()
ax.barh(top.index, top.values, color="#C07A2C")
ax.set(xlabel="Mean |SHAP| (rating points)", title="Top 10 feature groups, September 2026")
style.save(fig, config.FIGURES / "shap_top10.png")"""),
]

_s = BOOKS["06_shap_and_stability"]
BOOKS["06_shap_and_stability"] = [_s[0], _s[1], _s[2], _s[3], _s[5]]
BOOKS["06b_model_agreement"] = [
    md("# 06b Model agreement"), _s[1], _s[2],
    code("""def ranking(frame, model_name):
    # Each model's ranking is saved as soon as it is done, so a long run that stops
    # can resume without repeating finished models. Delete the files to recompute.
    path = config.TABLES / "cache" / f"shap_full_{model_name}{'_fast' if config.FAST_MODE else ''}.csv"
    if path.exists():
        print("loaded saved ranking for", model_name)
        return pd.read_csv(path, index_col=0).iloc[:, 0]
    folds = evaluation.grouped_folds(frame[config.GROUP_COL], n_repeats=1)
    pipe, n, c, _ = evaluation.fit_final(frame, "combined", model_name, folds)
    X = frame[n + c]
    sample = X.sample(min(config.SHAP_SAMPLE_RUN, len(X)), random_state=config.SEED)
    background = X.sample(min(200, len(X)), random_state=config.SEED + 1)
    chunks = config.TABLES / "cache" / f"shap_full_{model_name}{'_fast' if config.FAST_MODE else ''}"
    out = explain.grouped_importance(explain.shap_table(pipe, sample, background, cache_dir=chunks), c, corr_map)
    out.rename(model_name).to_csv(path)
    print("computed and saved ranking for", model_name)
    return out"""),
    code("""by_model = {m: ranking(df, m) for m in ["ridge", "xgboost"]}"""),
    code("""by_model["random_forest"] = ranking(df, "random_forest")
by_model = {m: by_model[m] for m in config.MODEL_NAMES}
agreement = explain.model_agreement(by_model)
agreement.to_csv(config.TABLES / "model_agreement.csv", index=False)
pd.concat(by_model, axis=1).to_csv(config.TABLES / "shap_by_model.csv")
agreement"""),
]

BOOKS["07_robustness"] = [
    md("""# 07 Robustness
Objective 6. Median split classification and mean sentiment as a second target (attributes only).
The refit without superhost status and the 10 review recheck are in notebook 07b."""),
    code(SETUP),
    code("""df = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
if config.FAST_MODE:
    df = evaluation.fast_sample(df)
folds = evaluation.grouped_folds(df[config.GROUP_COL], n_repeats=config.ROBUST_REPEATS_RUN)"""),
    md("""## Median split classification
Threshold = training fold median. Above versus at or below, with the share of the high class reported."""),
    code("""cls = pd.concat([evaluation.cached(f"cls_{fs}_{m}", evaluation.run_cv, df, fs, m, folds, task="classification")
                 for fs in config.FEATURE_SETS for m in ["baseline"] + config.MODEL_NAMES if not (m == "baseline" and fs != "attributes")])
cls.to_csv(config.TABLES / "classification_results.csv", index=False)
print("Share of high class per fold:", cls["share_high"].round(3).unique()[:5])
cls_tests = pd.DataFrame(
    [{"hypothesis": "H1 as classification", **evaluation.compare(cls, ("attributes", m), ("attributes", "baseline"), "accuracy")} for m in config.MODEL_NAMES]
    + [{"hypothesis": "H2 as classification", **evaluation.compare(cls, ("combined", m), ("attributes", m), "roc_auc")} for m in config.MODEL_NAMES])
cls_tests.to_csv(config.TABLES / "classification_tests.csv", index=False)
display(cls.groupby(["feature_set", "model"])[["accuracy", "f1", "roc_auc"]].mean())
cls_tests"""),
    md("""## Sentiment as a second target
Mean review sentiment predicted from listing attributes only (Du et al., 2024)."""),
    code("""st = pd.concat([evaluation.cached(f"sent_target_{m}", evaluation.run_cv, df, "attributes", m, folds, target=config.SECOND_TARGET)
                for m in ["baseline"] + config.MODEL_NAMES])
st.to_csv(config.TABLES / "sentiment_target_results.csv", index=False)
st_tests = pd.DataFrame([evaluation.compare(st, ("attributes", m), ("attributes", "baseline")) for m in config.MODEL_NAMES])
st_tests.to_csv(config.TABLES / "sentiment_target_tests.csv", index=False)
display(st.groupby("model")[["rmse", "mae", "r2"]].mean())
st_tests"""),
    md("""## Without superhost status
Superhost status partly restates the rating (Gunter, 2018), so models are refitted without it."""),
    code("""nosh = pd.concat([evaluation.cached(f"nosh_{fs}_{m}", evaluation.run_cv, df, fs, m, folds, drop=config.SENSITIVITY_DROP)
                  for fs in ["attributes", "combined"] for m in config.MODEL_NAMES])
nosh.to_csv(config.TABLES / "no_superhost_results.csv", index=False)
main = pd.read_csv(config.TABLES / "cv_results.csv")
main = main[main.repeat < config.ROBUST_REPEATS_RUN]
both = pd.concat([main, nosh.assign(feature_set="no_superhost_" + nosh.feature_set)], ignore_index=True)
nosh_tests = pd.DataFrame(
    [{"hypothesis": "H1 without superhost", **evaluation.compare(both, ("no_superhost_attributes", m), ("attributes", "baseline"))} for m in config.MODEL_NAMES]
    + [{"hypothesis": "H2 without superhost", **evaluation.compare(both, ("no_superhost_combined", m), ("no_superhost_attributes", m))} for m in config.MODEL_NAMES])
nosh_tests.to_csv(config.TABLES / "no_superhost_tests.csv", index=False)
display(nosh.groupby(["feature_set", "model"])[["rmse", "mae"]].mean())
nosh_tests"""),
    md("""## Recheck at 10 English reviews"""),
    code("""df10 = df[df["recheck_10"] == 1].reset_index(drop=True)
folds10 = evaluation.grouped_folds(df10[config.GROUP_COL], n_repeats=config.ROBUST_REPEATS_RUN)
ten = pd.concat([evaluation.cached(f"ten_{fs}_{m}", evaluation.run_cv, df10, fs, m, folds10)
                 for fs in config.FEATURE_SETS for m in config.MODEL_NAMES])
ten.to_csv(config.TABLES / "recheck_10_results.csv", index=False)
print(f"Rows with 10 or more English reviews: {len(df10):,}")
ten_tests = pd.DataFrame([{"hypothesis": "H2 at 10 reviews", **evaluation.compare(ten, ("combined", m), ("attributes", m))}
                          for m in config.MODEL_NAMES])
ten_tests.to_csv(config.TABLES / "recheck_10_tests.csv", index=False)
display(ten.groupby(["feature_set", "model"])[["rmse", "mae"]].mean())
ten_tests"""),
    md("""## Balancing the rating bands
Listings below 4.5 are a small share of the sample, so the models are retrained with weights that give each rating band
equal total weight, and compared with the unweighted models on the same folds."""),
    code("""cv = pd.read_csv(config.TABLES / "cv_results.csv")
plain = cv[(cv.feature_set == "combined") & (cv.repeat < config.ROBUST_REPEATS_RUN) & (cv.model != "baseline")]
wtd = pd.concat([evaluation.cached(f"weighted_{m}", evaluation.run_cv, df, "combined", m, folds, weighted=True)
                 for m in config.MODEL_NAMES])
wtd["feature_set"] = "combined_weighted"
wtd.to_csv(config.TABLES / "band_weighted_results.csv", index=False)
both = pd.concat([plain, wtd], ignore_index=True)
tests = pd.DataFrame([evaluation.compare(both, ("combined_weighted", m), ("combined", m), metric)
                      for m in config.MODEL_NAMES for metric in ["rmse", "mae_below 4.5"]])
tests.to_csv(config.TABLES / "band_weighted_tests.csv", index=False)
display(both.groupby(["feature_set", "model"])[["rmse", "mae", "mae_below 4.5", "mae_4.5 to 4.75", "mae_4.75 and above"]].mean())
tests"""),
]

_rb = BOOKS["07_robustness"]
BOOKS["07_robustness"] = _rb[:7]
BOOKS["07b_robustness_checks"] = [md("""# 07b Robustness checks (continued)
Objective 6. A refit without superhost status and a recheck on listings with 10 or more English reviews.
Split from notebook 07 so each runs within a reasonable time on a two core machine."""), _rb[1], _rb[2]] + _rb[7:]

BOOKS["08_artefact"] = [
    md("""# 08 Artefact
Fits and saves the final model for `artefact/predict.py`. The feature set follows the H2 result: combined if it
significantly beat attributes alone, otherwise attributes only, so new listings without reviews can still be scored.
2% of listings are held out first as unseen test inputs."""),
    code(SETUP),
    code("""import joblib, subprocess
df = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
if config.FAST_MODE:
    df = evaluation.fast_sample(df)
cv = pd.read_csv(config.TABLES / "cv_results.csv")
tests = pd.read_csv(config.TABLES / "hypothesis_tests.csv")
best = cv[(cv.feature_set == "combined") & (cv.model != "baseline")].groupby("model")["rmse"].mean().idxmin()
h2 = tests[(tests.hypothesis == "H2") & (tests.a == f"combined / {best}")]
feature_set = "combined" if bool(h2["significant"].iloc[0]) else "attributes"
print("Model:", best, "| feature set:", feature_set)"""),
    code("""ids = pd.Series(df[config.GROUP_COL].unique())
holdout_ids = set(ids.sample(frac=0.02, random_state=config.SEED))
train = df[~df[config.GROUP_COL].isin(holdout_ids)].reset_index(drop=True)
hold = df[df[config.GROUP_COL].isin(holdout_ids)].reset_index(drop=True)
folds = evaluation.grouped_folds(train[config.GROUP_COL], n_repeats=1)
pipe, num, cat, params = evaluation.fit_final(train, feature_set, best, folds)
corr_map = explain.correlation_groups(train, num)
prep = pipe.named_steps["prep"]
background = pd.DataFrame(prep.transform(train[num + cat].sample(200, random_state=config.SEED)), columns=prep.get_feature_names_out())
fallback = None
if feature_set == "combined":
    # Cold start: an attributes only model for listings with no review sentiment yet
    f_pipe, f_num, f_cat, f_params = evaluation.fit_final(train, "attributes", best, folds)
    f_prep = f_pipe.named_steps["prep"]
    f_background = pd.DataFrame(f_prep.transform(train[f_num + f_cat].sample(200, random_state=config.SEED)),
                                columns=f_prep.get_feature_names_out())
    fallback = {"pipeline": f_pipe, "model_name": best, "feature_set": "attributes (cold start fallback)",
                "params": f_params, "numeric": f_num, "categorical": f_cat,
                "corr_map": explain.correlation_groups(train, f_num), "background": f_background}
bundle = {"pipeline": pipe, "model_name": best, "feature_set": feature_set, "params": params,
          "numeric": num, "categorical": cat, "corr_map": corr_map, "background": background,
          "fallback": fallback, "market_mean": float(train[config.TARGET].mean()),
          "holdout": hold[["id"] + num + cat], "holdout_target": hold[config.TARGET].tolist(),
          "train_ids": train["id"].unique().tolist(), "fast_mode": config.FAST_MODE}
joblib.dump(bundle, config.MODELS / "final_model.joblib")
print(f"Saved. Train listings {train['id'].nunique():,}, unseen listings {hold['id'].nunique():,}")"""),
    code("""import sys
sys.path.insert(0, str(config.ROOT))
from artefact.predict import predict
example = predict(hold[num + cat].iloc[0].to_dict())
print("Actual rating:", hold[config.TARGET].iloc[0]); example"""),
    code("""y_hold = hold[config.TARGET].to_numpy()
p_hold = pipe.predict(hold[num + cat])
y_train_mean = train[config.TARGET].mean()
low = y_hold < 4.5
cols_eval = {"artefact model": p_hold}
if fallback:
    cols_eval["cold start fallback (attributes only)"] = fallback["pipeline"].predict(hold[fallback["numeric"] + fallback["categorical"]])
hold_eval = pd.DataFrame({
    **{k: [evaluation.rmse(y_hold, v), np.abs(v - y_hold).mean(), np.abs(v - y_hold)[low].mean()] for k, v in cols_eval.items()},
    "training mean": [evaluation.rmse(y_hold, np.full_like(y_hold, y_train_mean)), np.abs(y_hold - y_train_mean).mean(),
                      np.abs(y_hold - y_train_mean)[low].mean()]},
    index=["RMSE", "MAE", "MAE below 4.5"])
hold_eval.to_csv(config.TABLES / "artefact_holdout.csv")
print(f"Unseen rows {len(y_hold):,} from {hold['id'].nunique():,} listings, {low.sum()} rated below 4.5")
hold_eval"""),
    code("""r = subprocess.run([sys.executable, "-m", "pytest", "artefact", "-q"], cwd=config.ROOT, capture_output=True, text=True)
print(r.stdout[-1500:])"""),
]

BOOKS["07c_improvement_tests"] = [
    md("""# 07c Improvement tests"""),
    code(SETUP),
    code("""from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
df = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
if config.FAST_MODE:
    df = evaluation.fast_sample(df)
folds = evaluation.grouped_folds(df[config.GROUP_COL])
y = df[config.TARGET].to_numpy()
num, cat = features.get_feature_set("combined", df)
# typical settings chosen by the nested search in notebook 05 Step 7, fixed here so every variant is compared fairly
RF = dict(n_estimators=config.RF_TREES, max_depth=24, min_samples_leaf=1, max_features="sqrt", random_state=config.SEED, n_jobs=-1)
XGB = dict(n_estimators=500, learning_rate=0.02, max_depth=5, subsample=0.8, colsample_bytree=0.55, min_child_weight=5,
           tree_method="hist", random_state=config.SEED, n_jobs=-1, verbosity=0)
print(f"{len(df):,} rows, {len(folds)} grouped folds, {len(num) + len(cat)} combined features")"""),
    code("""scores = pd.read_parquet(config.PROCESSED / "review_scores.parquet")
english = scores[scores["lang"] == "en"][["id", "compound"]]
reviews = pd.concat([data_prep.read_reviews(s, usecols=("listing_id", "id", "date")) for s in config.SNAPSHOTS])
r = reviews.merge(english, on="id").sort_values("date")
g = r.groupby(["snapshot", "listing_id"])["compound"]
extra_sent = pd.DataFrame({"sent_recent10": g.apply(lambda s: s.iloc[-10:].mean()), "sent_min": g.min(),
                           "sent_pos_share": g.apply(lambda s: (s >= 0.05).mean())}).reset_index().rename(columns={"listing_id": "id"})
df = df.merge(extra_sent, on=["snapshot", "id"], how="left")
df["sent_trend"] = df["sent_recent10"] - df["sentiment_mean"]
EXTRA_SENT = ["sent_recent10", "sent_min", "sent_pos_share", "sent_trend"]
df[EXTRA_SENT + ["sentiment_mean"]].describe().round(3)"""),
    code("""THEMES = {
    "complaint_clean": r"\\b(dirty|stain|stained|smell|smelly|mould|mold|cockroach|bugs?|hairs?|dust|dusty|unclean)\\b",
    "complaint_noise": r"\\b(noise|noisy|loud|thin walls)\\b",
    "complaint_broken": r"\\b(uncomfortable|hard bed|broken|not working|didn'?t work|no hot water|leak)\\b",
    "complaint_host": r"\\b(unresponsive|rude|no response|didn'?t respond|refund|cancel(?:led|ed)?)\\b"}
text = (pd.concat([data_prep.read_reviews(s, usecols=("id", "comments")) for s in config.SNAPSHOTS])
        .drop_duplicates("id").set_index("id")["comments"])
text = text[text.index.isin(english["id"])].fillna("").map(sentiment.clean_text).str.lower()
mentions = pd.DataFrame({k: text.str.contains(v, regex=True) for k, v in THEMES.items()})
del text  # review text is only counted, never stored or shown
themes = (reviews.merge(mentions, left_on="id", right_index=True)
          .groupby(["snapshot", "listing_id"])[list(THEMES)].mean().reset_index().rename(columns={"listing_id": "id"}))
df = df.merge(themes, on=["snapshot", "id"], how="left")
THEME_COLS = list(THEMES)
theme_table = pd.DataFrame({"share of English reviews mentioning": mentions.mean(),
                            "listings with at least one mention": (df[THEME_COLS] > 0).mean(),
                            "Spearman with rating": df[THEME_COLS].corrwith(df[config.TARGET], method="spearman"),
                            "Spearman with sentiment mean": df[THEME_COLS].corrwith(df["sentiment_mean"], method="spearman")})
theme_table.to_csv(config.TABLES / "complaint_themes.csv")
theme_table.round(3)"""),
    code("""def oof_predictions(model_fn, cols):
    rows = []
    for f in folds:
        pipe = evaluation.make_pipeline(cols, cat, model_fn()).fit(df.iloc[f["train"]][cols + cat], y[f["train"]])
        rows.append(pd.DataFrame({"repeat": f["repeat"], "fold": f["fold"], "row": f["test"],
                                  "pred": pipe.predict(df.iloc[f["test"]][cols + cat])}))
    return pd.concat(rows, ignore_index=True)

VARIANTS = {
    "Random Forest, main settings": (lambda: RandomForestRegressor(**RF), num),
    "XGBoost, main settings": (lambda: XGBRegressor(**XGB), num),
    "Random Forest, 500 unlimited trees": (lambda: RandomForestRegressor(**{**RF, "n_estimators": 500, "max_depth": None}), num),
    "Random Forest, extra sentiment": (lambda: RandomForestRegressor(**RF), num + EXTRA_SENT),
    "XGBoost, extra sentiment": (lambda: XGBRegressor(**XGB), num + EXTRA_SENT),
    "Random Forest, complaint themes": (lambda: RandomForestRegressor(**RF), num + THEME_COLS),
    "XGBoost, complaint themes": (lambda: XGBRegressor(**XGB), num + THEME_COLS)}
preds = {}
for name, (fn, cols) in VARIANTS.items():
    preds[name] = evaluation.cached("improve_" + name.lower().replace(", ", "_").replace(" ", "_"), oof_predictions, fn, cols)
    print("done", name)
for a_, b_, label in [("Random Forest, main settings", "XGBoost, main settings", "Average of both, main settings"),
                      ("Random Forest, complaint themes", "XGBoost, complaint themes", "Average of both, complaint themes")]:
    preds[label] = preds[a_].assign(pred=(preds[a_]["pred"].to_numpy() + preds[b_]["pred"].to_numpy()) / 2)"""),
    code("""def fold_scores(p):
    out = []
    for (rep, fold), g in p.groupby(["repeat", "fold"]):
        yt, yp = y[g["row"]], g["pred"].to_numpy()
        out.append({"repeat": rep, "fold": fold, "rmse": evaluation.rmse(yt, yp),
                    "r2": 1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum(),
                    "mae_below_4.5": np.abs(yt - yp)[yt < 4.5].mean()})
    return pd.DataFrame(out)
fs = {k: fold_scores(v) for k, v in preds.items()}
n_tr, n_te = len(folds[0]["train"]), len(folds[0]["test"])
reference = {"Random Forest": "Random Forest, main settings", "XGBoost": "XGBoost, main settings",
             "Average": "Random Forest, main settings"}
rows = []
for name, sc in fs.items():
    ref = reference[name.split(",")[0].replace(" of both", "")]
    gain, t, p = evaluation.corrected_resampled_ttest(fs[ref]["rmse"].to_numpy() - sc["rmse"].to_numpy(), n_tr, n_te) if name != ref else (0, 0, np.nan)
    rows.append({"variant": name, "RMSE": sc["rmse"].mean(), "R squared": sc["r2"].mean(), "MAE below 4.5": sc["mae_below_4.5"].mean(),
                 "compared with": ref if name != ref else "", "gain": gain, "p": p})
improve = pd.DataFrame(rows).set_index("variant").sort_values("RMSE")
improve.to_csv(config.TABLES / "improvement_tests.csv")
improve.round(4)"""),
    code("""fig, ax = plt.subplots(figsize=(9, 4.4))
plot = improve.sort_values("RMSE", ascending=False)
colors = ["#C8963E" if "complaint" in i else "#3B6EA8" for i in plot.index]
ax.barh(plot.index, plot["RMSE"], color=colors)
for i, v in enumerate(plot["RMSE"]):
    ax.text(v + 0.0003, i, f"{v:.4f}  (R² {plot['R squared'].iloc[i]:.2f})", va="center", fontsize=8)
ax.set_xlim(plot["RMSE"].min() - 0.004, plot["RMSE"].max() + 0.004)
ax.set(xlabel="RMSE over 15 grouped folds (lower is better)", title="Ways to improve accuracy, combined set")
plt.tight_layout(); style.save(fig, config.FIGURES / "improvement_tests.png"); plt.show()"""),
    code("""best_theme = "XGBoost, complaint themes"
p = preds[best_theme].groupby("row")["pred"].mean()
q = preds["XGBoost, main settings"].groupby("row")["pred"].mean()
d = df.assign(with_themes=p.reindex(range(len(df))).to_numpy(), main=q.reindex(range(len(df))).to_numpy())
d["any_clean_complaint"] = np.where(d["complaint_clean"] > 0, "at least one", "none")
out = d.groupby("any_clean_complaint").agg(listings=("id", "size"), median_rating=(config.TARGET, "median"),
                                          share_below_4_5=(config.TARGET, lambda s: (s < 4.5).mean()),
                                          sentiment_mean=("sentiment_mean", "median"))
print("Listings with and without a cleanliness complaint in their English reviews")
display(out.round(3))
d["band"] = pd.cut(d[config.TARGET], [0, 4.5, 4.75, 5.01], right=False, labels=[b[2] for b in config.RATING_BANDS])
d.groupby("band", observed=True).apply(lambda g: pd.Series({
    "MAE main": np.abs(g["main"] - g[config.TARGET]).mean(),
    "MAE with complaint themes": np.abs(g["with_themes"] - g[config.TARGET]).mean()})).round(3)"""),
]

import nb_part1
for _k, _v in nb_part1.B.items():
    BOOKS[_k] = _v
BOOKS = {k: BOOKS[k] for k in sorted(BOOKS)}

NB.mkdir(exist_ok=True)
import sys
ONLY = sys.argv[1:]
for name, cells in BOOKS.items():
    if ONLY and name not in ONLY:
        continue
    nb = nbf.v4.new_notebook()
    nb.cells = with_commentary(cells, name)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / f"{name}.ipynb")
print("written", ", ".join(ONLY) if ONLY else f"all {len(BOOKS)} notebooks")
