"""Cells for notebook 07f (host grouped sensitivity check and resampled stability of the top SHAP groups)."""
from nb_common import md, code, SETUP, FOUND

CELLS = [
    md("""# 07f Host Grouped Folds and Stability of the Top Predictors

**What this notebook is for.** Two questions are answered here. First, the main folds keep all rows of a listing together, but one host can run many listings, so the same host can appear in training and in testing. Do the results still hold when whole hosts are kept out of training? Second, the two snapshots share listings and cumulative reviews, so a chance probability for the H3 overlap that assumes independent draws is not valid. How stable are the top five predictors when the listings are resampled?

### Objectives

1. Measure how often a test row's host also appears in the training rows of the main folds.
2. Rerun the ablation with folds grouped by host, using fixed settings, and compare it with folds grouped by listing under the same settings.
3. Retest H1 and H2 under host grouped folds with the corrected resampled t test, Holm's correction and the 0.01 star threshold.
4. Resample listings, refit the best combined model on each snapshot and recompute the top five SHAP groups, to show how stable the leading predictors are.

### Steps in this notebook

1. Load the tools
2. Hosts in the modelling table
3. Fixed settings for the comparison
4. Folds grouped by listing against folds grouped by host
5. H1 and H2 under host grouped folds
6. Resampled stability of the top five predictors
7. Summary for the report

**Link to the study.** A sensitivity check on the evaluation design and an empirical check of H3 (Design chapter, evaluation and explanation sections). It is a secondary analysis and cannot change a verdict."""),
    md("""## Step 1. Load the tools

**In simple words.** Opens the shared code and settings used by every notebook.

**Technical note.** Same project package `src` as the other notebooks."""),
    code(SETUP),
    FOUND["f_setup"],
    md("""## Step 2. Hosts in the modelling table

**In simple words.** Counts how many hosts there are, how many run more than one listing, and how often a test row in the main folds belongs to a host whose other listings were used for training.

**Technical note.** Host counts are taken from the modelling table (15,820 rows), not from Airbnb's own host listing count. The main folds are rebuilt exactly as in notebook 05, five folds grouped by listing, repeated three times with seeds 42, 43 and 44."""),
    code("""df = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
if config.FAST_MODE:
    df = evaluation.fast_sample(df)
REPEATS = config.N_REPEATS_RUN
listings_per_host = df.groupby("host_id")[config.GROUP_COL].nunique()
listing_folds = evaluation.grouped_folds(df[config.GROUP_COL], n_repeats=REPEATS)
host_folds = evaluation.grouped_folds(df["host_id"], n_repeats=REPEATS)
shared = [df["host_id"].iloc[f["test"]].isin(set(df["host_id"].iloc[f["train"]])).mean() for f in listing_folds]
hosts = pd.Series({
    "listing rows": len(df),
    "listings": df[config.GROUP_COL].nunique(),
    "hosts": len(listings_per_host),
    "hosts with one listing": int((listings_per_host == 1).sum()),
    "share of listings run by hosts with two or more": f"{listings_per_host[listings_per_host > 1].sum() / listings_per_host.sum():.1%}",
    "largest host, listings": int(listings_per_host.max()),
    "test rows whose host is also in training, listing grouped folds": f"{np.mean(shared):.1%}",
    "test rows whose host is also in training, host grouped folds": f"{np.mean([df['host_id'].iloc[f['test']].isin(set(df['host_id'].iloc[f['train']])).mean() for f in host_folds]):.1%}",
})
hosts.to_frame("value")"""),
    FOUND["f_hosts"],
    md("""## Step 3. Fixed settings for the comparison

**In simple words.** To see the effect of the folds alone, both kinds of folds must use the same model settings. Each model and feature set uses the settings chosen in the first fold of the main run.

**Technical note.** Tuning inside every host grouped fold would repeat the two hour nested search of notebook 05. Fixing the settings removes tuning as a source of difference between the two schemes, so any gap comes from the grouping. The settings are read from `results/tables/cache/main_<set>_<model>.csv`, repeat 0, fold 0."""),
    code("""MODELS = ["ridge", "random_forest", "xgboost"]
SETS = ["attributes", "sentiment", "combined"]
settings = {}
for s in SETS:
    for m in MODELS:
        main = pd.read_csv(config.TABLES / "cache" / f"main_{s}_{m}.csv")
        first = main[(main["repeat"] == 0) & (main["fold"] == 0)].iloc[0]
        settings[(s, m)] = evaluation.parse_params(first["params"])
settings[("attributes", "baseline")] = {}
pd.Series({f"{s} / {m}": str(v) for (s, m), v in settings.items()}).to_frame("settings")"""),
    md("""## Step 4. Folds grouped by listing against folds grouped by host

**In simple words.** Every model and feature set is trained and tested twice over 15 folds. Once with folds grouped by listing, as in the main run, and once with folds grouped by host, so no host's listings are ever split between training and testing. If the error rises a lot under host grouping, the main results partly rely on seeing other listings of the same host.

**Technical note.** Same preparation pipeline, refitted inside each training fold. Host grouped folds use `evaluation.grouped_folds` on `host_id` with the same seeds. Finished results are saved in `results/tables/cache/host_grouped_check.csv`."""),
    code("""def run_fixed(folds, scheme):
    rows = []
    for (s, m), params in settings.items():
        num, cat = features.get_feature_set(s, df)
        for f in folds:
            model, _ = evaluation.model_and_space(m, "regression")
            pipe = evaluation.make_pipeline(num, cat, model)
            if params:
                pipe.set_params(**params)
            tr, te = df.iloc[f["train"]], df.iloc[f["test"]]
            pipe.fit(tr[num + cat], tr[config.TARGET])
            pred = pipe.predict(te[num + cat])
            rows.append({"scheme": scheme, "feature_set": s, "model": m, "repeat": f["repeat"], "fold": f["fold"],
                         "n_train": len(tr), "n_test": len(te), "rmse": evaluation.rmse(te[config.TARGET], pred),
                         "r2": float(1 - ((te[config.TARGET] - pred) ** 2).sum() / ((te[config.TARGET] - te[config.TARGET].mean()) ** 2).sum())})
    return pd.DataFrame(rows)

res = evaluation.cached("host_grouped_check", lambda: pd.concat([run_fixed(listing_folds, "listing"), run_fixed(host_folds, "host")],
                                                                ignore_index=True))
by_scheme = res.groupby(["feature_set", "model", "scheme"])[["rmse", "r2"]].mean().unstack("scheme")
by_scheme.columns = [f"{a} ({b} folds)" for a, b in by_scheme.columns]
by_scheme["RMSE rise under host folds"] = by_scheme["rmse (host folds)"] - by_scheme["rmse (listing folds)"]
by_scheme.to_csv(config.TABLES / "host_grouped_check.csv")
by_scheme.round(3)"""),
    FOUND["f_compare"],
    md("""**Chart.** Each row is one model and feature set. The open circle is the RMSE with folds grouped by listing and the filled circle the RMSE with folds grouped by host, so a longer line means a larger loss when the host is unseen. The dashed line is the mean baseline."""),
    code("""order = [(f, m) for f in ["attributes", "sentiment", "combined"] for m in MODELS]
names = {"ridge": "Ridge", "random_forest": "Random Forest", "xgboost": "XGBoost"}
fig, ax = plt.subplots(figsize=(7, 4.2))
for i, (f, m) in enumerate(order[::-1]):
    lo, hi = by_scheme.loc[(f, m), "rmse (listing folds)"], by_scheme.loc[(f, m), "rmse (host folds)"]
    ax.plot([lo, hi], [i, i], color=style.PALETTE[f], lw=2, zorder=1)
    ax.scatter(lo, i, s=55, facecolor="white", edgecolor=style.PALETTE[f], lw=2, zorder=2)
    ax.scatter(hi, i, s=55, color=style.PALETTE[f], zorder=3)
ax.axvline(by_scheme.loc[("attributes", "baseline"), "rmse (host folds)"], color=style.PALETTE["baseline"], ls="--", lw=1)
ax.set_yticks(range(len(order)))
ax.set_yticklabels([f"{f.capitalize()}, {names[m]}" for f, m in order[::-1]])
ax.set_xlabel("RMSE (stars), lower is better")
ax.set_title("RMSE when folds are grouped by listing (open) and by host (filled)")
ax.grid(axis="y", alpha=0)
style.save(fig, config.FIGURES / "host_grouped_check.png")
plt.show()"""),
    md("""## Step 5. H1 and H2 under host grouped folds

**In simple words.** The nine core comparisons are repeated on the host grouped folds with the same rules as the main run. A comparison passes if the gain is significant after Holm's correction and at least 0.01 stars.

**Technical note.** Corrected resampled t test (Nadeau and Bengio, 2003) on 15 paired folds, Holm (1979) across the nine tests of each scheme. The listing grouped rows repeat the test under the fixed settings, so the two schemes are compared like for like."""),
    code("""def gain(scheme, a, b):
    r = res[res["scheme"] == scheme]
    ra = r[(r.feature_set == a[0]) & (r.model == a[1])].sort_values(["repeat", "fold"])
    rb = r[(r.feature_set == b[0]) & (r.model == b[1])].sort_values(["repeat", "fold"])
    g, t, p = evaluation.corrected_resampled_ttest(ra["rmse"].to_numpy() - rb["rmse"].to_numpy(), rb["n_train"].mean(), rb["n_test"].mean())
    return g, p

rows = []
for scheme in ["listing", "host"]:
    for m in MODELS:
        for hyp, label, a, b in [("H1", "attributes against mean baseline", ("attributes", "baseline"), ("attributes", m)),
                                 ("H2", "combined against attributes", ("attributes", m), ("combined", m)),
                                 ("H2", "combined against sentiment", ("sentiment", m), ("combined", m))]:
            g, p = gain(scheme, a, b)
            rows.append({"folds grouped by": scheme, "hypothesis": hyp, "comparison": label, "model": m, "RMSE gain": g, "p": p})
tests = pd.DataFrame(rows)
tests["p (Holm)"] = tests.groupby("folds grouped by")["p"].transform(lambda x: evaluation.holm(x.to_numpy()))
tests["passes"] = (tests["p (Holm)"] < config.ALPHA) & (tests["RMSE gain"] >= 0.01)
tests.to_csv(config.TABLES / "host_grouped_tests.csv", index=False)
print(tests.groupby("folds grouped by")["passes"].agg(["sum", "count"]).to_string())
tests.round(4)"""),
    FOUND["f_tests"],
    md("""## Step 6. Resampled stability of the top five predictors

**In simple words.** The two snapshots share many listings and most of their reviews, so they are not independent samples, and a probability that assumes they are would overstate how surprising the H3 overlap is. Instead, this step draws new samples of listings with replacement, refits the best combined model on each snapshot of every sample, and recomputes the top five SHAP groups. It shows how often each predictor stays in the top five and how often the two years still share at least three of five.

**Technical note.** Listing bootstrap with 20 resamples (seeds 42 to 61). Listings are drawn once for both snapshots, so a listing present in both years enters both or neither, which keeps the dependence between the years. Random Forest on the combined set with the most common settings of the main run, SHAP on 250 rows per snapshot, grouped as in notebook 06. This describes sampling stability. It is not a significance test and does not change the H3 verdict, which rests on the full data in notebook 06. Results are saved in `results/tables/cache/stability_bootstrap.csv`."""),
    code("""from collections import Counter
B, N_ROWS = (3, 50) if config.FAST_MODE else (20, 250)
num, cat = features.get_feature_set("combined", df)
corr_map = explain.correlation_groups(df, num)
main_rf = pd.read_csv(config.TABLES / "cache" / "main_combined_random_forest.csv")
rf_params = evaluation.parse_params(Counter(main_rf["params"]).most_common(1)[0][0])
ids_all = df[config.GROUP_COL].unique()
rows_by_id = df.groupby(config.GROUP_COL).indices

def one_resample(b):
    rng = np.random.default_rng(config.SEED + b)
    drawn = rng.choice(ids_all, len(ids_all))
    idx = np.concatenate([rows_by_id[i] for i in drawn])
    sample = df.iloc[idx].reset_index(drop=True)
    out = {}
    for snap in config.SNAPSHOTS:
        part = sample[sample["snapshot"] == snap].reset_index(drop=True)
        model, _ = evaluation.model_and_space("random_forest", "regression")
        pipe = evaluation.make_pipeline(num, cat, model).set_params(**rf_params)
        pipe.fit(part[num + cat], part[config.TARGET])
        rows = part[num + cat].sample(min(N_ROWS, len(part)), random_state=config.SEED + b)
        out[snap] = explain.grouped_importance(explain.shap_table(pipe, rows, rows), cat, corr_map)
    return out

def run_bootstrap():
    recs = []
    for b in range(B):
        ranks = one_resample(b)
        for snap, rank in ranks.items():
            for pos, (group, value) in enumerate(rank.items(), start=1):
                recs.append({"resample": b, "snapshot": snap, "group": group, "rank": pos, "mean abs shap": value})
        print(f"resample {b + 1} of {B} done")
    return pd.DataFrame(recs)

boot = evaluation.cached("stability_bootstrap", run_bootstrap)
s0, s1 = config.SNAPSHOT_KEYS
per = []
for b, g in boot.groupby("resample"):
    ra = g[g.snapshot == s0].set_index("group")["mean abs shap"].sort_values(ascending=False)
    rb = g[g.snapshot == s1].set_index("group")["mean abs shap"].sort_values(ascending=False)
    st = explain.stability(ra, rb)
    per.append({"resample": b, "overlap": st["overlap"], "spearman": st["spearman_all"]})
per = pd.DataFrame(per)
full = pd.read_csv(config.TABLES / "shap_by_snapshot.csv", index_col=0)
top_full = {s: list(full[s].sort_values(ascending=False).index[:5]) for s in config.SNAPSHOTS}
freq = (boot[boot["rank"] <= 5].groupby(["group", "snapshot"]).size().unstack("snapshot").fillna(0) / B)
freq = freq.reindex(sorted(freq.index, key=lambda gname: -freq.loc[gname].sum()))
stab = pd.Series({
    "resamples": B,
    "top five overlap, median": per["overlap"].median(),
    "top five overlap, range": f"{per['overlap'].min()} to {per['overlap'].max()}",
    "resamples with 3 or more shared": f"{(per['overlap'] >= 3).mean():.0%}",
    "resamples with all 5 shared": f"{(per['overlap'] == 5).mean():.0%}",
    "rank correlation, median (range)": f"{per['spearman'].median():.2f} ({per['spearman'].min():.2f} to {per['spearman'].max():.2f})",
})
per.to_csv(config.TABLES / "stability_bootstrap_overlap.csv", index=False)
freq.to_csv(config.TABLES / "stability_bootstrap_top5_share.csv")
print(stab.to_string())
(freq.head(8) * 100).round(0).astype(int).astype(str) + "%" """),
    FOUND["f_stability"],
    md("""## Step 7. Summary for the report

**In simple words.** The numbers the Design and Results chapters quote from this notebook.

**Technical note.** Values are read from the tables above."""),
    code("""rf = by_scheme.loc[("combined", "random_forest")]
summary = pd.Series({
    "test rows sharing a host with training, listing folds": hosts["test rows whose host is also in training, listing grouped folds"],
    "combined Random Forest RMSE, listing folds": round(rf["rmse (listing folds)"], 3),
    "combined Random Forest RMSE, host folds": round(rf["rmse (host folds)"], 3),
    "largest RMSE rise under host folds": round(by_scheme["RMSE rise under host folds"].max(), 3),
    "core comparisons passing, host folds": f"{int(tests[tests['folds grouped by'] == 'host']['passes'].sum())} of 9",
    "core comparisons passing, listing folds, fixed settings": f"{int(tests[tests['folds grouped by'] == 'listing']['passes'].sum())} of 9",
    "resamples with 3 or more groups shared": stab["resamples with 3 or more shared"],
    "resamples with all 5 shared": stab["resamples with all 5 shared"],
})
summary.to_frame("value")"""),
    FOUND["f_summary"],
]
