"""Cells for notebook 07e (sample representativeness, multiple tests, practical threshold, run times)."""
from nb_common import md, code, SETUP, FOUND

CELLS = [
    md("""# 07e Sample Checks and Multiple Tests

**What this notebook is for.** Three questions are answered here. Are the listings with at least three English reviews a fair picture of the rated market, or does the English only rule leave out a different kind of listing? How do the hypothesis verdicts hold once many tests are run together? Which gains are large enough to matter, not just larger than chance? It also records how long each notebook takes to run.

### Objectives

1. Compare modelled listings with the rated listings left out, using tests with effect sizes.
2. Show the English share of reviews by locality, and check whether the model errs more where English reviews are a minority.
3. Apply Holm's correction across the core hypothesis tests and across each family of secondary tests.
4. Apply a practical threshold of 0.01 stars to every RMSE gain, and test equivalence within that margin where a gain is small or not significant.
5. Record run times and the machine they were measured on.

### Steps in this notebook

1. Load the tools
2. Modelled against excluded listings
3. English share of reviews by locality
4. Does the model err more where English reviews are a minority
5. Holm's correction for the core tests
6. Holm's correction and the practical threshold for secondary tests
7. Equivalence checks, so no difference is never assumed
8. Run time benchmark
9. Summary for the report

**Link to the study.** Covers the English only sample, multiple comparisons, practical importance and computing needs (Design chapter, sample and evaluation sections, and Appendix)."""),
    md("""## Step 1. Load the tools

**In simple words.** Opens the shared code and settings used by every notebook.

**Technical note.** Same project package `src` as the other notebooks."""),
    code(SETUP + "\nfrom scipy import stats"),
    FOUND["e_setup"],
    md("""## Step 2. Modelled against excluded listings

**In simple words.** The study models only rated listings with at least three English reviews. This step compares them with the rated listings that were left out, on location, type, size, price, host and rating. A large difference would mean the results describe only part of the market.

**Technical note.** Rows are listing snapshots with an overall rating (22,171). Categories use a chi squared test with Cramér's V, numbers use the Mann Whitney U test with the rank biserial correlation r. Effect sizes are read with Cohen's (1988) rules, below 0.1 negligible, 0.1 to 0.3 small, 0.3 to 0.5 medium. With thousands of rows almost any gap is significant, so the effect size is what matters. A listing can appear in both snapshots, so p values are slightly too confident and are not used for any verdict."""),
    code("""T = config.TARGET
clean = pd.read_parquet(config.PROCESSED / "listings_clean.parquet")
sent = pd.read_parquet(config.PROCESSED / "listing_sentiment.parquet")
rated = clean[clean[T].notna()].merge(sent[["snapshot", "id", "n_reviews_file", "n_reviews_en", "english_share"]],
                                      on=["snapshot", "id"], how="left")
rated["n_reviews_en"] = rated["n_reviews_en"].fillna(0)
rated["group"] = np.where(rated["n_reviews_en"] >= config.MIN_ENGLISH_REVIEWS, "modelled", "excluded")
print(rated["group"].value_counts().to_dict())

def cramers_v(table):
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    return chi2, p, np.sqrt(chi2 / (n * (min(table.shape) - 1)))

def size_word(v):
    v = abs(v)
    return "negligible" if v < 0.1 else "small" if v < 0.3 else "medium" if v < 0.5 else "large"

rows = []
for col, label in [("region_grouped", "locality (top 15 and Other)"), ("room_type", "room type"),
                   ("property_type_grouped", "property type"), ("host_is_superhost_bin", "superhost"), ("snapshot", "snapshot")]:
    values = rated[col].map({0: "not superhost", 1: "superhost"}) if col == "host_is_superhost_bin" else rated[col]
    tab = pd.crosstab(values.fillna("missing"), rated["group"])
    chi2, p, v = cramers_v(tab)
    top = tab.div(tab.sum()).sub(tab.div(tab.sum())["modelled"], axis=0)["excluded"].abs().idxmax()
    rows.append({"feature": label, "test": "chi squared", "statistic": chi2, "p": p, "effect": "Cramer's V", "size": v,
                 "reading": size_word(v), "modelled": "", "excluded": f"largest gap in share, {top}"})
for col, label in [(T, "overall rating"), ("price_capped", "price per night (euro)"), ("accommodates", "guests"),
                   ("calculated_host_listings_count", "host listings"), ("amenities_count", "amenities"),
                   ("number_of_reviews", "reviews in total")]:
    a, b = rated.loc[rated.group == "modelled", col].dropna(), rated.loc[rated.group == "excluded", col].dropna()
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 2 * u / (len(a) * len(b)) - 1  # positive when modelled listings rank higher
    rows.append({"feature": label, "test": "Mann Whitney U", "statistic": u, "p": p, "effect": "rank biserial r", "size": r,
                 "reading": size_word(r), "modelled": f"median {a.median():,.2f}", "excluded": f"median {b.median():,.2f}"})
rep = pd.DataFrame(rows)
rep.to_csv(config.TABLES / "representativeness.csv", index=False)
rep[["feature", "test", "effect", "size", "reading", "modelled", "excluded"]].round(3)"""),
    FOUND["rep"],
    code("""shares = pd.DataFrame({g: rated[rated.group == g][c].value_counts(normalize=True)
                       for g in ("modelled", "excluded") for c in ["room_type"]})
shares["gap"] = shares["excluded"] - shares["modelled"]
rating_bands = pd.crosstab(pd.cut(rated[T], [0, 4.5, 4.75, 5.01], right=False, labels=[b[2] for b in config.RATING_BANDS]),
                           rated["group"], normalize="columns")
display(shares.round(3)); display(rating_bands.round(3))"""),
    FOUND["rep_detail"],
    md("""## Step 3. English share of reviews by locality

**In simple words.** About three in five reviews in the data are in English. This step shows how that share changes across Malta, because a locality where few guests write in English has fewer listings in the model.

**Technical note.** Share of all reviews of rated listings that langid marked as English, summed over listings in each locality. `kept` is the share of each locality's rated listings that pass the three English review rule."""),
    code("""loc = rated.groupby("region_grouped").agg(listings=("id", "size"), reviews=("n_reviews_file", "sum"),
                                          english=("n_reviews_en", "sum"), kept=("group", lambda g: (g == "modelled").mean()))
loc["english share"] = loc["english"] / loc["reviews"]
loc = loc.sort_values("english share")
loc.to_csv(config.TABLES / "english_share_by_locality.csv")
overall = rated["n_reviews_en"].sum() / rated["n_reviews_file"].sum()
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(loc.index, loc["english share"], color="#3B6EA8")
ax.axvline(overall, ls="--", color="black", lw=1, label=f"all rated listings ({overall:.0%})")
ax.set_xlabel("Share of reviews in English"); ax.set_xlim(0, 1); ax.legend(loc="lower right")
ax.set_title("English share of reviews by locality")
style.save(fig, config.FIGURES / "english_share_by_locality.png"); plt.show()
print("correlation of English share with share of listings kept:", round(loc[["english share", "kept"]].corr().iloc[0, 1], 2))
loc[["listings", "english share", "kept"]].round(3)"""),
    FOUND["loc"],
    md("""## Step 4. Does the model err more where English reviews are a minority

**In simple words.** If VADER's view of a listing rests on a small English minority of its guests, the review tone could give a biased picture. This step splits the modelled listings into three equal groups by English share and compares the size and direction of the model's errors.

**Technical note.** Out of fold predictions of the best combined model from notebook 05 (repeat 0). Mean error is predicted minus actual, so a positive value means the model guesses too high. Kruskal Wallis tests whether absolute errors differ across the three groups, with epsilon squared as the effect size."""),
    code("""mt = pd.read_parquet(config.PROCESSED / "modelling_table.parquet")
oof = pd.read_csv(config.TABLES / "oof_predictions.csv", dtype={"id": str})
if "id" not in oof.columns:
    print("This copy of oof_predictions.csv uses coded listing keys to protect identifiers, so this step cannot join it to the data. "
          "Copy your own results/tables/oof_predictions.csv from a full run, or rerun notebook 05, then run this step again.")
else:
    oof = oof.merge(mt[["id", "snapshot", "english_share", "sentiment_mean"]], on=["id", "snapshot"])
    oof["english group"] = pd.qcut(oof["english_share"], 3, labels=["lowest third", "middle third", "highest third"])
    by_share = oof.groupby("english group", observed=True).agg(rows=("error", "size"), english_share_median=("english_share", "median"),
        mae=("error", lambda e: e.abs().mean()), mean_error=("error", "mean"), mean_rating=("actual", "mean"),
        mean_tone=("sentiment_mean", "mean"))
    h, p = stats.kruskal(*[g["error"].abs() for _, g in oof.groupby("english group", observed=True)])
    eps2 = (h - 3 + 1) / (len(oof) - 3)
    by_share.to_csv(config.TABLES / "error_by_english_share.csv")
    print(f"Kruskal Wallis H = {h:.1f}, p = {p:.3g}, epsilon squared = {eps2:.4f} ({size_word(np.sqrt(eps2))})")
    display(by_share.round(3))"""),
    FOUND["by_share"],
    md("""## Step 5. Holm's correction for the core tests

**In simple words.** The study runs nine core tests (H1 and the two H2 comparisons, for three models). Running many tests raises the chance that one looks significant by luck. Holm's method raises each p value enough to keep that chance at 5% across all nine together.

**Technical note.** Holm (1979) step down adjustment, `evaluation.holm`, applied to the nine corrected resampled t tests in `hypothesis_tests.csv`. Holm is chosen over Bonferroni because it controls the same family wise error with more power, and it needs no assumption about how the tests depend on each other, which matters here because they share folds and features."""),
    code("""PRACTICAL = 0.01  # stars, the smallest step in which ratings are recorded
core = pd.read_csv(config.TABLES / "hypothesis_tests.csv")
core["p (Holm)"] = evaluation.holm(core["p"])
core["significant after Holm"] = (core["p (Holm)"] < config.ALPHA) & (core["gain"] > 0)
core["practically important"] = core["gain"] >= PRACTICAL
core["verdict"] = np.where(core["significant after Holm"] & core["practically important"], "supported",
                   np.where(core["significant after Holm"], "significant but small", "not supported"))
core.to_csv(config.TABLES / "hypothesis_tests_holm.csv", index=False)
core[["hypothesis", "a", "b", "gain", "p", "p (Holm)", "practically important", "verdict"]]"""),
    FOUND["core"],
    md("""## Step 6. Holm's correction and the practical threshold for secondary tests

**In simple words.** The secondary checks and extensions are corrected in the same way, each family on its own, so a family of extra checks cannot weaken the core verdicts. The practical threshold then asks whether each RMSE gain is at least 0.01 stars.

**Technical note.** Families are the robustness checks (no superhost, ten review recheck, classification), the extensions (tuning gain, improvement variants, band weighting) and the temporal tests (notebook 07d). The 0.01 star threshold applies only to RMSE gains in stars. Gains in accuracy, ROC AUC, sentiment units or MAE below 4.5 are marked as not on the star scale."""),
    code("""def family(name, frame, gain_col, metric_col=None, metric=None, label_cols=("a", "b")):
    f = frame.copy()
    f["family"] = name
    f["metric"] = f[metric_col] if metric_col else metric
    f["gain"] = f[gain_col]
    f["comparison"] = f[list(label_cols)].astype(str).agg(" against ".join, axis=1)
    return f[["family", "comparison", "metric", "gain", "p"]]

fam = []
fam.append(family("robustness", pd.read_csv(config.TABLES / "no_superhost_tests.csv"), "gain", "metric"))
fam.append(family("robustness", pd.read_csv(config.TABLES / "recheck_10_tests.csv"), "gain", "metric"))
fam.append(family("robustness", pd.read_csv(config.TABLES / "classification_tests.csv"), "gain", "metric"))
st = pd.read_csv(config.TABLES / "sentiment_target_tests.csv").assign(metric="rmse (sentiment units)", b=lambda d: d["b"] + ", sentiment target")
fam.append(family("robustness", st, "gain", "metric"))
tg = pd.read_csv(config.TABLES / "tuning_gain.csv").assign(a=lambda d: d["model"] + " tuned", b=lambda d: d["model"] + " default", metric="rmse")
fam.append(family("extensions", tg, "gain", "metric"))
imp = pd.read_csv(config.TABLES / "improvement_tests.csv").dropna(subset=["p"]).assign(metric="rmse")
fam.append(family("extensions", imp, "gain", "metric", label_cols=("variant", "compared with")))
fam.append(family("extensions", pd.read_csv(config.TABLES / "band_weighted_tests.csv"), "gain", "metric"))
tt = pd.read_csv(config.TABLES / "prospective_tests.csv").rename(columns={"rmse gain": "gain"}).assign(metric="rmse")
fam.append(family("temporal (07d)", tt, "gain", "metric"))
ot = pd.read_csv(config.TABLES / "out_of_time_tests.csv").rename(columns={"rmse gain": "gain"}).assign(metric="rmse")
ot["b"] = ot["b"] + ", " + ot["group"]
fam.append(family("temporal (07d)", ot, "gain", "metric"))
sec = pd.concat(fam, ignore_index=True)
for f, part in sec.groupby("family"):
    sec.loc[part.index, "p (Holm)"] = evaluation.holm(part["p"])
star = sec["metric"] == "rmse"
sec["practically important"] = np.where(star, np.where(sec["gain"] >= PRACTICAL, "yes", "no"), "not on star scale")
sec["significant after Holm"] = (sec["p (Holm)"] < config.ALPHA) & (sec["gain"] > 0)
sec.to_csv(config.TABLES / "secondary_tests_holm.csv", index=False)
print(sec.groupby(["family", "significant after Holm", "practically important"]).size().rename("tests").to_string())
pd.set_option("display.max_rows", 100); pd.set_option("display.max_colwidth", 90)
sec[["family", "comparison", "metric", "gain", "p (Holm)", "significant after Holm", "practically important"]].round(4)"""),
    FOUND["sec"],
    md("""## Step 7. Equivalence checks, so no difference is never assumed

**In simple words.** A test that finds no significant gain does not show that two set ups are the same. It may simply lack the precision to see a gain. This step asks the opposite question for every small or non significant comparison. Is the gain known to lie within plus or minus 0.01 stars, the practical threshold? Only then is it called equivalent.

**Technical note.** Two one sided tests (Lakens, 2017) on the corrected resampled t test, with the corrected standard error rebuilt from each saved gain and p value over 15 folds, `evaluation.equivalence_from_summary`. The 90% interval of the gain is compared with the margin of plus or minus 0.01 stars. Equivalence and a significant difference are separate properties and can hold together, as a gain can be real yet known to be smaller than the margin. Each comparison therefore gets one of four readings. Equivalent with no significant difference, equivalent and significantly better (or worse), better by at least the margin, or inconclusive when the interval crosses the margin. Significance uses the Holm adjusted p value from Step 6 wherever the comparison belongs to a secondary family there, so each comparison gets the same verdict in both tables. The preparation choices and the two extra forward comparisons are not in Step 6 and are corrected within their own group."""),
    code("""rows = []
prep = pd.read_csv(config.TABLES / "check_preparation_choices.csv")
for _, r in prep.iterrows():
    rows.append(("preparation choice", f"{r['model']}, {r['alternative']} against main choice", r["gain from alternative"], r["p"], None))
tg = pd.read_csv(config.TABLES / "tuning_gain.csv")
for _, r in tg.iterrows():
    rows.append(("tuning", f"{r['model']} tuned against default", r["gain"], r["p"], f"{r['model']} tuned against {r['model']} default"))
imp = pd.read_csv(config.TABLES / "improvement_tests.csv").dropna(subset=["p"])
for _, r in imp.iterrows():
    c = f"{r['variant']} against {r['compared with']}"
    rows.append(("extension", c, r["gain"], r["p"], c))
pt = pd.read_csv(config.TABLES / "prospective_tests.csv")
for _, r in pt[pt["family"] == "beyond the 2025 rating"].iterrows():
    c = f"{r['a']} against {r['b']}"
    rows.append(("forward test", c, r["rmse gain"], r["p"], c))
pf = pd.read_csv(config.TABLES / "cache" / "prospective_folds.csv")
for a, b in [("random_forest | lag + sentiment", "carry forward"), ("random_forest | lag + attributes", "carry forward")]:
    ra, rb = pf[pf.config == a].sort_values(["repeat", "fold"]), pf[pf.config == b].sort_values(["repeat", "fold"])
    g, t, p = evaluation.corrected_resampled_ttest(rb["rmse"].to_numpy() - ra["rmse"].to_numpy(), ra["n_train"].mean(), ra["n_test"].mean())
    rows.append(("forward test", f"{a} against {b}", g, p, None))
eq = pd.DataFrame(rows, columns=["family", "comparison", "rmse gain", "p", "step 6 key"])
holm6 = pd.read_csv(config.TABLES / "secondary_tests_holm.csv").query("metric == 'rmse'").set_index("comparison")["p (Holm)"]
eq["p (Holm)"] = eq["step 6 key"].map(holm6)
rest = eq["p (Holm)"].isna()
eq.loc[rest, "p (Holm)"] = eq[rest].groupby("family")["p"].transform(lambda x: evaluation.holm(x.to_numpy()))
eq["Holm taken from"] = np.where(rest, "own group in this table", "Step 6 family")
eq = eq.drop(columns="step 6 key")
eq[["90% low", "90% high", "equivalence p", "reading"]] = [
    evaluation.equivalence_from_summary(g, p, p_significance=ph) for g, p, ph in zip(eq["rmse gain"], eq["p"], eq["p (Holm)"])]
eq["equivalent within 0.01"] = eq["reading"].str.startswith("equivalent")
eq.to_csv(config.TABLES / "equivalence_checks.csv", index=False)
print(eq["reading"].value_counts().to_string())
eq.round(4)"""),
    code("""# Market mean rating, September 2025 against September 2026, with a 90% interval from a bootstrap over listings
rng = np.random.default_rng(config.SEED)
ids_all = mt["id"].unique(); rows_by_id = mt.groupby("id").indices
snap, yv = mt["snapshot"].to_numpy(), mt[T].to_numpy()
def mean_change(rows):
    return yv[rows][snap[rows] == "2026-09"].mean() - yv[rows][snap[rows] == "2025-09"].mean()
boot = [mean_change(np.concatenate([rows_by_id[i] for i in rng.choice(ids_all, len(ids_all))])) for _ in range(1000)]
change = mean_change(np.arange(len(mt)))
lo, hi = np.percentile(boot, [5, 95])
year = pd.Series({"mean 2025": yv[snap == "2025-09"].mean(), "mean 2026": yv[snap == "2026-09"].mean(), "change": change,
                  "90% low": lo, "90% high": hi, "inside plus or minus 0.01": bool(-0.01 < lo and hi < 0.01)})
pd.DataFrame(year, columns=["market mean rating"]).T.to_csv(config.TABLES / "year_on_year_rating.csv", index=False)
year.to_frame("market mean rating").round(4)"""),
    FOUND["equiv"],
    md("""## Step 8. Run time benchmark

**In simple words.** Records how long each notebook takes, so a reader knows what computer is needed to repeat the study. A second run is much faster because finished results are saved and read back.

**Technical note.** Development machine with 2 processor cores and 8 GB of memory, the cloud workspace used to build the notebooks. Times marked `measured` come from the cell timings saved inside the executed notebooks. Times marked `timed in full run` were recorded during the full run of November 2026, and for 07f during its full run of December 2026. Notebooks 04, 05, 05b, 07, 07b, 07c, 07d and 07f save each finished result in `results/tables/cache` and read it back on a second run, which then takes about a minute each. The whole study ran within 8 GB of memory."""),
    code("""import os, platform, psutil, json
from datetime import datetime
machine = {"processor cores": os.cpu_count(), "memory (GB)": round(psutil.virtual_memory().total / 1e9, 1),
           "python": platform.python_version(), "system": platform.system()}
print(machine)

def measured_minutes(name):
    nb = json.load(open(config.ROOT / "notebooks" / f"{name}.ipynb"))
    stamps = [c["metadata"]["execution"] for c in nb["cells"] if "execution" in c.get("metadata", {})
              and "iopub.execute_input" in c["metadata"]["execution"]]
    if not stamps:
        return np.nan
    t0 = datetime.fromisoformat(stamps[0]["iopub.execute_input"].replace("Z", "+00:00"))
    t1 = datetime.fromisoformat(stamps[-1]["shell.execute_reply"].replace("Z", "+00:00"))
    return (t1 - t0).total_seconds() / 60

bench = pd.DataFrame([
    ("00_project_setup", "records versions and settings", 1, "timed in full run", 1),
    ("01_data_ingestion", "reads both snapshots and review files", 1, "timed in full run", 1),
    ("02_cleaning_and_eda", "cleaning, charts and tests", 1, "timed in full run", 1),
    ("03_sentiment_vader", "language check and VADER on 468,136 reviews", 15, "timed in full run", 1),
    ("04_feature_sets", "preparation choice tests over 15 folds", 3, "timed in full run", 1),
    ("05_modelling_and_ablation", "9 models x 15 folds x 20 tuning settings", 115, "timed in full run", 1),
    ("05b_all_metrics", "refits every fold for the full metric set", 10, "timed in full run", 1),
    ("06_shap_and_stability", "SHAP for the best model in each year", None, "measured", None),
    ("06b_model_agreement", "SHAP on a full Random Forest", 210, "timed in full run", None),
    ("07_robustness", "classification and sentiment target checks", 75, "timed in full run", 1),
    ("07b_robustness_checks", "no superhost, ten reviews, band weights", 75, "timed in full run", 1),
    ("07c_improvement_tests", "seven variants and complaint counting", None, "measured", None),
    ("07d_temporal_evaluation", "out of time and prospective tests", 2.1, "timed in full run", 1),
    ("07e_sample_and_multiple_tests", "this notebook", 1, "timed in full run", 1),
    ("07f_host_groups_and_stability", "host grouped folds and SHAP resampling", 113, "timed in full run", 1),
    ("08_artefact", "final model, cold start fallback and 15 automated tests", None, "measured", None),
    ("09_research_conclusions", "reads saved results", 1, "timed in full run", 1),
], columns=["notebook", "main work", "minutes", "basis", "_"]).drop(columns="_")
for i, r in bench.iterrows():
    if r["basis"] == "measured":
        bench.loc[i, "minutes"] = round(measured_minutes(r["notebook"]), 1)
bench["minutes"] = bench["minutes"].astype(float)
bench.to_csv(config.TABLES / "run_time_benchmark.csv", index=False)
print(f"Total first run about {bench['minutes'].sum() / 60:.1f} hours on {machine['processor cores']} cores")
bench"""),
    FOUND["bench"],
    md("""## Step 9. Summary for the report

**In simple words.** The numbers the Design, Results and Discussion chapters quote from this notebook.

**Technical note.** Values are read from the tables saved above."""),
    code("""summary = pd.Series({
    "rated listing rows": len(rated), "modelled rows": int((rated.group == "modelled").sum()),
    "excluded rows": int((rated.group == "excluded").sum()),
    "largest effect size, modelled against excluded": f"{rep.loc[rep['size'].abs().idxmax(), 'feature']} ({rep['size'].abs().max():.2f}, {size_word(rep['size'].abs().max())})",
    "English share of reviews, all rated listings": f"{overall:.0%}",
    "English share range across localities": f"{loc['english share'].min():.0%} to {loc['english share'].max():.0%}",
    "core tests significant after Holm": f"{int(core['significant after Holm'].sum())} of {len(core)}",
    "core tests above 0.01 stars": f"{int(core['practically important'].sum())} of {len(core)}",
    "secondary RMSE gains significant but below 0.01 stars": int(((sec['metric'] == 'rmse') & sec['significant after Holm'] & (sec['gain'] < PRACTICAL)).sum()),
    "comparisons shown equivalent within 0.01 stars": f"{int(eq['equivalent within 0.01'].sum())} of {len(eq)}",
    "of which also significantly better": int(eq['reading'].eq('equivalent, and significantly better').sum()),
    "inconclusive comparisons": int(eq['reading'].eq('inconclusive').sum()),
})
summary.to_frame("value")"""),
    FOUND["e_summary"],
]
