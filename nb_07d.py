"""Cells for notebook 07d (temporal evaluation), added after the proposal feedback."""
from nb_common import md, code, SETUP, FOUND

CELLS = [
    md("""# 07d Temporal Evaluation

**What this notebook is for.** The main results in notebook 05 mix the two snapshots and test on listings the model has not seen, but each listing is described and rated at the same moment. That is **contemporaneous estimation**, which explains a rating from details recorded alongside it. This notebook adds two tests that look forward in time. The first trains only on September 2025 and tests on September 2026. The second uses what was known about a listing in 2025 to predict its rating a year later.

### Objectives

1. State the review cut off date of each snapshot, so it is clear what each model could know.
2. Test whether a model trained on 2025 still works on 2026 listings, including listings that did not exist in 2025.
3. Test whether 2025 attributes and review tone predict the 2026 rating, and whether they add anything beyond simply carrying the 2025 rating forward.

### Steps in this notebook

1. Load the tools
2. Fix the review cut off dates
3. Prepare models and fixed settings
4. Out of time test, train on 2025 and test on 2026
5. Build the one year panel
6. Prospective test on the panel
7. Hypothesis tests for the prospective test
8. Listings whose rating could move
9. Chart the results
10. Summary for the report

**Link to the study.** Answers the tutor's request to separate estimation from prediction (Design chapter, evaluation design). It is a secondary analysis that tests how far the core results (H1 to H3) carry forward in time."""),
    md("""## Step 1. Load the tools

**In simple words.** Opens the shared code and settings used by every notebook.

**Technical note.** Same project package `src` as notebooks 05 to 07c. `FAST_MODE` must print False for reported results."""),
    code(SETUP),
    FOUND["setup"],
    md("""## Step 2. Fix the review cut off dates

**In simple words.** Each snapshot only contains reviews written up to the day the data was collected. This step finds that last day for each snapshot, and counts how many reviews each snapshot holds.

**Technical note.** Review files are cumulative, so the 2026 file repeats most of the 2025 reviews. `new in window` counts reviews dated after the 2025 cut off, which is what a forward test has to predict."""),
    code("""df = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
if config.FAST_MODE:
    df = evaluation.fast_sample(df)
reviews = {s: data_prep.read_reviews(s, usecols=("listing_id", "id", "date")) for s in config.SNAPSHOTS}
cutoff = pd.DataFrame({s: {"collection date in config": config.SNAPSHOTS[s]["date"],
                           "latest review date": reviews[s]["date"].max(),
                           "earliest review date": reviews[s]["date"].min(),
                           "reviews in file": len(reviews[s]),
                           "listing rows modelled": int((df["snapshot"] == s).sum())} for s in config.SNAPSHOTS}).T
cut25 = reviews["2025-09"]["date"].max()
new_window = reviews["2026-09"][reviews["2026-09"]["date"] > cut25]
cutoff.loc["2026-09", "new in window"] = len(new_window)
cutoff.to_csv(config.TABLES / "review_cutoffs.csv")
cutoff"""),
    FOUND["cutoff"],
    md("""## Step 3. Prepare models and fixed settings

**In simple words.** The same three model types are used with the typical settings the main search chose in notebook 05, so any change in accuracy comes from the time split and not from new tuning.

**Technical note.** Ridge alpha 98.8, Random Forest 200 trees depth 24 with sqrt features, XGBoost 500 trees learning rate 0.02 depth 5 (notebook 05 Step 7 and `tuned_settings_combined.csv`). Preparation is the same pipeline as the main run, fitted on training rows only."""),
    code("""from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
RF = dict(n_estimators=config.RF_TREES, max_depth=24, min_samples_leaf=1, max_features="sqrt", random_state=config.SEED, n_jobs=-1)
XGB = dict(n_estimators=500, learning_rate=0.02, max_depth=5, subsample=0.8, colsample_bytree=0.55, min_child_weight=5,
           tree_method="hist", random_state=config.SEED, n_jobs=-1, verbosity=0)
MODELS = {"ridge": lambda: Ridge(alpha=98.777), "random_forest": lambda: RandomForestRegressor(**RF),
          "xgboost": lambda: XGBRegressor(**XGB)}
T = config.TARGET

def fit_predict(train, test, feature_set, model, extra=(), target=T):
    num, cat = features.get_feature_set(feature_set, df) if feature_set else ([], [])
    num = num + list(extra)
    pipe = evaluation.make_pipeline(num, cat, MODELS[model]())
    pipe.fit(train[num + cat], train[target])
    return pipe.predict(test[num + cat])

def scores(y, p):
    from sklearn.metrics import mean_absolute_error, r2_score
    return {"rmse": evaluation.rmse(y, p), "mae": mean_absolute_error(y, p), "r2": r2_score(y, p)}
print("models ready:", list(MODELS))"""),
    md("""## Step 4. Out of time test, train on 2025 and test on 2026

**In simple words.** Every model is trained only on the September 2025 listings and then scored on the September 2026 listings. Results are shown for all 2026 listings, for listings that also appeared in 2025, and for **new listings** that the model has never seen in any form. New listings are the cleanest test.

**Technical note.** Train 2025 rows, test 2026 rows, no refitting. The mean baseline predicts the 2025 average. Ranges are 95% bootstrap intervals over listings (1,000 resamples). The 2026 price comes from a different source field and is about 31% higher for the same listings (notebook 01), so the price feature itself shifts between the years."""),
    code("""train25, test26 = df[df["snapshot"] == "2025-09"], df[df["snapshot"] == "2026-09"].reset_index(drop=True)
seen = test26["id"].isin(train25["id"]).to_numpy()
groups = {"all 2026 listings": np.ones(len(test26), bool), "listings also in 2025": seen, "new listings": ~seen}

def out_of_time():
    rows, preds = [], {"baseline": np.full(len(test26), train25[T].mean())}
    for fs in config.FEATURE_SETS:
        for m in MODELS:
            preds[f"{fs} / {m}"] = fit_predict(train25, test26, fs, m)
    for name, p in preds.items():
        for g, mask in groups.items():
            rows.append({"config": name, "group": g, "n": int(mask.sum()), **scores(test26[T][mask], p[mask])})
    return pd.DataFrame(rows), pd.DataFrame(preds)

oot_path = config.TABLES / "cache" / "oot_predictions.csv"
if oot_path.exists():
    oot_pred = pd.read_csv(oot_path)
    oot = pd.DataFrame([{"config": c, "group": g, "n": int(mk.sum()), **scores(test26[T][mk], oot_pred[c][mk])}
                        for c in oot_pred for g, mk in groups.items()])
else:
    oot, oot_pred = out_of_time()
    oot_pred.to_csv(oot_path, index=False)

rng = np.random.default_rng(config.SEED)
B = 1000
boot_idx = {g: [rng.choice(np.where(mk)[0], mk.sum(), replace=True) for _ in range(B)] for g, mk in groups.items()}
def ci(name, g):
    y, p = test26[T].to_numpy(), oot_pred[name].to_numpy()
    r = [evaluation.rmse(y[i], p[i]) for i in boot_idx[g]]
    return np.percentile(r, [2.5, 97.5])
oot[["rmse_low", "rmse_high"]] = [ci(c, g) for c, g in zip(oot["config"], oot["group"])]
cv = pd.read_csv(config.TABLES / "cv_results.csv")
in_time = cv.groupby(["feature_set", "model"])["rmse"].mean()
oot["in time rmse (notebook 05)"] = [in_time.get(tuple(c.split(" / ")), in_time[("attributes", "baseline")]) if c != "baseline"
                                     else in_time[("attributes", "baseline")] for c in oot["config"]]
oot.to_csv(config.TABLES / "out_of_time_results.csv", index=False)
oot.pivot(index="config", columns="group", values="rmse").round(3)"""),
    FOUND["oot"],
    md("""### Does combining still win out of time?

**In simple words.** The same H2 question as the main study, asked on the 2026 listings. Does adding review tone to the listing details still lower the error when the model was trained a year earlier?

**Technical note.** Paired bootstrap over 2026 listings. The RMSE difference is recomputed on 1,000 resamples and the two sided p value is twice the share of resamples where the gain is zero or below. Holm's correction is applied across the six comparisons."""),
    code("""def paired(a, b, g):
    y, pa, pb = test26[T].to_numpy(), oot_pred[a].to_numpy(), oot_pred[b].to_numpy()
    diffs = np.array([evaluation.rmse(y[i], pb[i]) - evaluation.rmse(y[i], pa[i]) for i in boot_idx[g]])
    gain = evaluation.rmse(y[groups[g]], pb[groups[g]]) - evaluation.rmse(y[groups[g]], pa[groups[g]])
    p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {"a": a, "b": b, "group": g, "rmse gain": gain, "gain low": np.percentile(diffs, 2.5),
            "gain high": np.percentile(diffs, 97.5), "p": max(p, 1 / B)}
oot_tests = pd.DataFrame([paired(f"combined / {m}", f"{other} / {m}", g) for m in MODELS for other in ("attributes", "sentiment")
                          for g in ("all 2026 listings", "new listings")])
for g, part in oot_tests.groupby("group"):
    oot_tests.loc[part.index, "p (Holm)"] = evaluation.holm(part["p"])
oot_tests["supported"] = (oot_tests["p (Holm)"] < config.ALPHA) & (oot_tests["rmse gain"] > 0)
oot_tests.to_csv(config.TABLES / "out_of_time_tests.csv", index=False)
oot_tests.round(4)"""),
    FOUND["oot_tests"],
    md("""## Step 5. Build the one year panel

**In simple words.** For a forward test each listing needs a 2025 record and a 2026 rating. This step keeps the listings that appear in both modelled snapshots, takes their 2025 details and tone, and attaches the rating they had a year later.

**Technical note.** One row per listing. Features are the 2025 values. `rating_2025` is the lagged rating. `new_reviews` counts reviews the listing gained between the two cut off dates. The 2026 rating is cumulative, so it still contains every review behind the 2025 rating."""),
    code("""a = df[df["snapshot"] == "2025-09"].set_index("id")
b = df[df["snapshot"] == "2026-09"].set_index("id")
panel = a.join(b[[T, "n_reviews_file"]].rename(columns={T: "rating_2026", "n_reviews_file": "n_reviews_2026"}), how="inner")
panel = panel.rename(columns={T: "rating_2025"}).reset_index()
panel["new_reviews"] = (panel["n_reviews_2026"] - panel["n_reviews_file"]).clip(lower=0)
panel["change"] = panel["rating_2026"] - panel["rating_2025"]
panel_summary = pd.Series({"listings in panel": len(panel), "hosts": panel["host_id"].nunique(),
    "median new reviews in the year": panel["new_reviews"].median(),
    "share with 10 or more new reviews": (panel["new_reviews"] >= 10).mean(),
    "share with unchanged rating": (panel["change"] == 0).mean(),
    "sd of 2026 rating": panel["rating_2026"].std(), "sd of one year change": panel["change"].std(),
    "correlation 2025 with 2026 rating": panel[["rating_2025", "rating_2026"]].corr().iloc[0, 1]})
panel_summary.to_frame("value")"""),
    FOUND["panel"],
    md("""## Step 6. Prospective test on the panel

**In simple words.** Each method guesses the 2026 rating using only what was known in September 2025. The simplest guess is to carry the 2025 rating forward unchanged. The models are then tested with and without the 2025 rating as an input. A model that cannot beat carrying the rating forward adds nothing for forecasting.

**Technical note.** 5 fold cross validation grouped by listing, repeated 3 times (15 folds), as in notebook 05. The configurations are
- `carry forward`, the 2025 rating with no fitting.
- `lag only`, Ridge on the 2025 rating.
- `attributes`, `sentiment`, `combined` (2025 values, no lag), the forward version of H1 and H2.
- `lag + combined`, `lag + attributes`, `lag + sentiment`, where the model learns the one year change from the 2025 rating and features, and the guess is the 2025 rating plus that change.

`skill` is 1 minus the model's squared error over the carry forward squared error on the same fold, so 0 means no better than carrying forward."""),
    code("""pfolds = evaluation.grouped_folds(panel["id"])
panel_y = panel["rating_2026"].to_numpy()

def prospective_config(name, train, test):
    lag_tr, lag_te = train["rating_2025"].to_numpy(), test["rating_2025"].to_numpy()
    if name == "carry forward":
        return lag_te
    if name == "mean":
        return np.full(len(test), train["rating_2026"].mean())
    if name == "lag only":
        return Ridge(alpha=1e-6).fit(lag_tr.reshape(-1, 1), train["rating_2026"]).predict(lag_te.reshape(-1, 1))
    model, fs = name.split(" | ")
    if fs.startswith("lag + "):
        return lag_te + fit_predict(train, test, fs[6:], model, extra=("rating_2025",), target="change")
    return fit_predict(train, test, fs, model, target="rating_2026")

P_CONFIGS = (["carry forward", "mean", "lag only"]
             + [f"{m} | {fs}" for fs in config.FEATURE_SETS for m in MODELS]
             + [f"{m} | lag + combined" for m in MODELS]
             + ["random_forest | lag + attributes", "random_forest | lag + sentiment"])

def run_prospective():
    rows, oof = [], {c: np.full(len(panel), np.nan) for c in P_CONFIGS}
    for f in pfolds:
        tr, te = panel.iloc[f["train"]], panel.iloc[f["test"]]
        y = te["rating_2026"].to_numpy()
        mse_cf = np.mean((y - te["rating_2025"].to_numpy()) ** 2)
        for c in P_CONFIGS:
            p = prospective_config(c, tr, te)
            if f["repeat"] == 0:
                oof[c][f["test"]] = p
            rows.append({"config": c, "repeat": f["repeat"], "fold": f["fold"], "n_train": len(tr), "n_test": len(te),
                         **scores(y, p), "skill": 1 - np.mean((y - p) ** 2) / mse_cf})
    return pd.DataFrame(rows), pd.DataFrame(oof)

pf_path, po_path = config.TABLES / "cache" / "prospective_folds.csv", config.TABLES / "cache" / "prospective_oof.csv"
if pf_path.exists() and po_path.exists():
    pfold, poof = pd.read_csv(pf_path), pd.read_csv(po_path)
else:
    pfold, poof = run_prospective()
    pfold.to_csv(pf_path, index=False); poof.to_csv(po_path, index=False)
prospective = pfold.groupby("config", sort=False)[["rmse", "mae", "r2", "skill"]].agg(["mean", "std"])
prospective.columns = [f"{a} {b}" for a, b in prospective.columns]
prospective = prospective.sort_values("rmse mean")
prospective.to_csv(config.TABLES / "prospective_results.csv")
prospective.round(4)"""),
    FOUND["prospective"],
    md("""## Step 7. Hypothesis tests for the prospective test

**In simple words.** The corrected test from the main study checks which gaps are larger than chance. Three questions are asked. Does combining still beat each single source when looking a year ahead (H1 and H2 forward), does anything beat carrying the rating forward, and do the features add to the 2025 rating.

**Technical note.** Nadeau and Bengio corrected resampled t test on the 15 paired fold RMSEs, `evaluation.corrected_resampled_ttest`. Holm's correction is applied within each family of tests. Gain is positive when the first configuration has lower error."""),
    code("""def ptest(a, b, family):
    ra = pfold[pfold["config"] == a].sort_values(["repeat", "fold"])
    rb = pfold[pfold["config"] == b].sort_values(["repeat", "fold"])
    gain, t, p = evaluation.corrected_resampled_ttest(rb["rmse"].to_numpy() - ra["rmse"].to_numpy(),
                                                      ra["n_train"].mean(), ra["n_test"].mean())
    return {"family": family, "a": a, "b": b, "rmse gain": gain, "t": t, "p": p}
tests = [ptest(f"{m} | combined", f"{m} | {o}", "forward H1 and H2 (no lag)") for m in MODELS for o in ("attributes", "sentiment")]
tests += [ptest(f"{m} | attributes", "mean", "forward H1 and H2 (no lag)") for m in MODELS]
tests += [ptest("lag only", "carry forward", "beyond the 2025 rating")]
tests += [ptest(f"{m} | lag + combined", "carry forward", "beyond the 2025 rating") for m in MODELS]
tests += [ptest(f"{m} | lag + combined", "lag only", "beyond the 2025 rating") for m in MODELS]
ptests = pd.DataFrame(tests)
for fam, part in ptests.groupby("family"):
    ptests.loc[part.index, "p (Holm)"] = evaluation.holm(part["p"])
ptests["supported"] = (ptests["p (Holm)"] < config.ALPHA) & (ptests["rmse gain"] > 0)
ptests.to_csv(config.TABLES / "prospective_tests.csv", index=False)
ptests.round(4)"""),
    FOUND["ptests"],
    md("""## Step 8. Listings whose rating could move

**In simple words.** Many listings gained only a few reviews in the year, so their rating could hardly change and carrying it forward is almost bound to be right. This step repeats the comparison for listings that gained at least ten new reviews, where the rating had a real chance to move, and measures how much of the one year change each method explains.

**Technical note.** Out of fold predictions from repeat 0. `change R2` is the R squared of predicted change (guess minus 2025 rating) against actual change, so it ignores the part of the rating already known in 2025."""),
    code("""from sklearn.metrics import r2_score
def change_table(mask, label):
    out = []
    y, lag = panel["rating_2026"].to_numpy()[mask], panel["rating_2025"].to_numpy()[mask]
    for c in ["carry forward", "lag only", "random_forest | combined", "random_forest | lag + combined",
              "xgboost | lag + combined", "ridge | lag + combined"]:
        p = poof[c].to_numpy()[mask]
        out.append({"subset": label, "n": int(mask.sum()), "config": c, "rmse": evaluation.rmse(y, p),
                    "skill vs carry forward": 1 - np.mean((y - p) ** 2) / np.mean((y - lag) ** 2),
                    "change R2": r2_score(y - lag, p - lag)})
    return out
moved = change_table(np.ones(len(panel), bool), "all panel listings") + change_table(panel["new_reviews"].to_numpy() >= 10, "10 or more new reviews")
moved = pd.DataFrame(moved)
moved.to_csv(config.TABLES / "prospective_change.csv", index=False)
moved.round(4)"""),
    FOUND["moved"],
    md("""## Step 9. Chart the results

**In simple words.** The left chart compares the error of models trained on 2025 and tested on 2026 against the main results. The right chart shows the forward test with the carry forward line as the bar to beat.

**Technical note.** The left panel shows Random Forest RMSE by feature set, in time (notebook 05, 15 folds) against trained on 2025 and tested on all and on new 2026 listings, with 95% bootstrap intervals. The mean baseline is shown because new listings are harder to guess for every method. The right panel shows mean fold RMSE of the prospective configurations, with a dashed line at carry forward."""),
    code("""fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
sets = ["baseline", "attributes", "sentiment", "combined"]
name = {s: ("baseline" if s == "baseline" else f"{s} / random_forest") for s in sets}
def get(s, g):
    return oot[(oot["config"] == name[s]) & (oot["group"] == g)].iloc[0]
x = np.arange(len(sets))
bars = [("in time, grouped CV (notebook 05)", [get(s, "all 2026 listings")["in time rmse (notebook 05)"] for s in sets], None, "#8A8F98"),
        ("trained 2025, all 2026 listings", [get(s, "all 2026 listings")["rmse"] for s in sets], "all 2026 listings", "#3B6EA8"),
        ("trained 2025, new 2026 listings", [get(s, "new listings")["rmse"] for s in sets], "new listings", "#C07A2C")]
for k, (lab, vals, g, col) in enumerate(bars):
    pos = x + (k - 1) * 0.27
    ax[0].bar(pos, vals, 0.27, label=lab, color=col)
    if g:
        lo = [v - get(s, g)["rmse_low"] for s, v in zip(sets, vals)]
        hi = [get(s, g)["rmse_high"] - v for s, v in zip(sets, vals)]
        ax[0].errorbar(pos, vals, yerr=[lo, hi], fmt="none", color="black", lw=1)
ax[0].set_xticks(x, sets); ax[0].set_ylabel("RMSE (stars)"); ax[0].set_ylim(0, 0.46)
ax[0].set_title("Random Forest, in time against out of time"); ax[0].legend(fontsize=8, loc="upper left", ncol=1)
show = prospective.loc[[c for c in prospective.index if c != "mean"]].iloc[::-1]
cols = ["#C07A2C" if "lag +" in c else ("#8A8F98" if c in ("carry forward", "lag only") else "#3B6EA8") for c in show.index]
ax[1].barh(show.index, show["rmse mean"], color=cols)
ax[1].axvline(prospective.loc["carry forward", "rmse mean"], ls="--", color="black", lw=1, label="carry forward")
ax[1].set_xlabel("RMSE for the 2026 rating (stars)"); ax[1].set_title("Forecasting the 2026 rating from 2025")
ax[1].legend(fontsize=8)
style.save(fig, config.FIGURES / "temporal_evaluation.png")
plt.show()"""),
    FOUND["chart"],
    md("""## Step 10. Summary for the report

**In simple words.** One table brings together the numbers the Results and Discussion chapters quote.

**Technical note.** Random Forest, combined features unless stated."""),
    code("""def pick(c, g):
    return oot[(oot["config"] == c) & (oot["group"] == g)].iloc[0]
summary = pd.DataFrame([
    {"test": "contemporaneous, grouped CV (notebook 05)", "rmse": in_time[("combined", "random_forest")], "r2": cv[(cv.feature_set == "combined") & (cv.model == "random_forest")]["r2"].mean()},
    {"test": "out of time, all 2026 listings", "rmse": pick("combined / random_forest", "all 2026 listings")["rmse"], "r2": pick("combined / random_forest", "all 2026 listings")["r2"]},
    {"test": "out of time, new 2026 listings", "rmse": pick("combined / random_forest", "new listings")["rmse"], "r2": pick("combined / random_forest", "new listings")["r2"]},
    {"test": "prospective, combined 2025 features, no lag", "rmse": prospective.loc["random_forest | combined", "rmse mean"], "r2": prospective.loc["random_forest | combined", "r2 mean"]},
    {"test": "prospective, carry 2025 rating forward", "rmse": prospective.loc["carry forward", "rmse mean"], "r2": prospective.loc["carry forward", "r2 mean"]},
    {"test": "prospective, 2025 rating plus combined features (best)", "rmse": prospective.filter(like="lag + combined", axis=0)["rmse mean"].min(),
     "r2": prospective.filter(like="lag + combined", axis=0).sort_values("rmse mean")["r2 mean"].iloc[0]},
])
summary.to_csv(config.TABLES / "temporal_summary.csv", index=False)
summary.round(3)"""),
    FOUND["summary"],
]
