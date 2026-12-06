"""Cells for notebook 03b (VADER validation against blind manual labels)."""
from nb_common import md, code, SETUP, FOUND

CELLS = [
    md("""# 03b VADER Validation

**What this notebook is for.** VADER was built for short social media posts, not holiday reviews, so its scores need checking on this data. A stratified sample of 200 English reviews was labelled by hand as positive, neutral or negative without seeing VADER's score. This notebook compares VADER with those labels.

### Objectives

1. Measure how often VADER agrees with a person, overall and for each class.
2. Check for systematic bias, in particular whether VADER calls polite complaints positive.
3. Estimate agreement for the whole review set, not just the sample, using the sampling weights.

### Steps in this notebook

1. Load the tools
2. How the sample was drawn
3. Load the labels and the key
4. Agreement in the sample
5. Agreement for the whole review set
6. Where VADER goes wrong
7. Agreement between two people (if a second rater was used)
8. Summary for the report

**Link to the study.** Answers the tutor's and second marker's requests to validate VADER on a manually assessed sample (Design chapter, sentiment section). It supports the sentiment features behind H2."""),
    md("""## Step 1. Load the tools

**In simple words.** Opens the shared code and settings used by every notebook.

**Technical note.** Same project package `src` as the other notebooks."""),
    code(SETUP + """
from sklearn.metrics import confusion_matrix, classification_report, cohen_kappa_score, f1_score, accuracy_score
VAL = config.ROOT / "data" / "validation"
LABELS = VAL / "Maloul_2515705_VADER_Validation_Labelling.xlsx"   # the author's sheet, with review text
if not LABELS.exists():
    LABELS = VAL / "vader_labels_without_review_text.xlsx"         # shared copy, same labels, text removed
print("Labels read from", LABELS.name)
KEY = VAL / "vader_validation_key.csv"
CLASSES = ["negative", "neutral", "positive"]"""),
    md("""## Step 2. How the sample was drawn

**In simple words.** Almost all reviews are glowing, so a plain random sample of 200 would hold only a handful of neutral or negative reviews. The sample was therefore drawn in four layers by VADER score, with more neutral and negative reviews than their real share. Each review carries a weight equal to how many reviews it stands for, so results can be scaled back to the whole set.

**Technical note.** Population is the English reviews of modelled listings (276,726). Layers by compound score are strong positive (0.5 and above, 60 sampled), mild positive (0.05 to 0.5, 40), neutral (above minus 0.05 and below 0.05, 50) and negative (minus 0.05 and below, 50). Random draw with seed 42, order shuffled. The labelling sheet holds only an item number and the review text. The key with ids, layers, scores and weights was kept apart until labelling was finished. The sheet contains review text, so it stays on the author's laptop and is never shared or quoted, in line with the ethics approval. The shared copy of the project holds `vader_labels_without_review_text.xlsx` instead, with the same labels and the review text removed, and this notebook reads it when the original is absent."""),
    code("""key = pd.read_csv(KEY, dtype={"id": str, "listing_id": str})
design = key.groupby("stratum").agg(sampled=("item", "size"), weight=("weight", "first"))
design["reviews in population"] = (design["sampled"] * design["weight"]).round().astype(int)
design["share of population"] = design["reviews in population"] / design["reviews in population"].sum()
design.loc[["strong positive", "mild positive", "neutral", "negative"]]"""),
    FOUND["v_design"],
    md("""## Step 3. Load the labels and the key

**In simple words.** Reads the filled labelling sheet and joins it to the key by item number. Reviews marked unclear are set aside.

**Technical note.** The notebook needs at least 95% of rows labelled before computing anything, so no early partial result is reported. Rows left blank are listed and set aside in the same way as rows marked unclear."""),
    code("""sheet = pd.read_excel(LABELS, sheet_name="Labels")
sheet.columns = ["item", "text", "human", "note", "second"]
sheet["human"] = sheet["human"].astype(str).str.strip().str.lower().replace({"nan": np.nan})
sheet["second"] = sheet["second"].astype(str).str.strip().str.lower().replace({"nan": np.nan})
done = sheet["human"].notna().sum()
blank = sheet.loc[sheet["human"].isna(), "item"].tolist()
READY = done >= 0.95 * len(sheet)
print(f"{done} of {len(sheet)} reviews labelled")
if blank:
    print(f"Left blank and set aside like unclear rows: items {blank}")
if READY:
    val = key.merge(sheet[["item", "human", "note", "second"]], on="item")
    unclear = (val["human"] == "unclear").sum()
    val = val[val["human"].isin(CLASSES)].copy()
    print(f"{unclear} marked unclear and {len(blank)} left blank, both set aside, {len(val)} used")
    print(pd.crosstab(val["stratum"], val["human"]).loc[["strong positive", "mild positive", "neutral", "negative"]])
else:
    print("Labelling not finished. Fill column C of the Labels tab, save, and run the notebook again.")"""),
    FOUND["v_load"],
    md("""## Step 4. Agreement in the sample

**In simple words.** The table shows how VADER's label lines up with the person's label for every review in the sample. Accuracy is the share where they match. Cohen's kappa corrects for agreement expected by chance, where 0 means chance and 1 means perfect.

**Technical note.** VADER labels use its own cut offs (compound 0.05 and above positive, minus 0.05 and below negative). Macro F1 averages the three classes equally. Linear weighted kappa counts positive against negative as a bigger miss than positive against neutral. Ranges are 95% bootstrap intervals (2,000 resamples). These sample figures over represent neutral and negative reviews by design."""),
    code("""def agreement(frame, w=None):
    y, p = frame["human"], frame["vader_label"]
    return {"accuracy": accuracy_score(y, p, sample_weight=w), "macro F1": f1_score(y, p, average="macro", labels=CLASSES, sample_weight=w),
            "kappa": cohen_kappa_score(y, p, labels=CLASSES, sample_weight=w),
            "weighted kappa (linear)": cohen_kappa_score(y, p, labels=CLASSES, weights="linear", sample_weight=w)}
if READY:
    cm = pd.DataFrame(confusion_matrix(val["human"], val["vader_label"], labels=CLASSES),
                      index=[f"person {c}" for c in CLASSES], columns=[f"VADER {c}" for c in CLASSES])
    display(cm)
    rng = np.random.default_rng(config.SEED)
    boots = pd.DataFrame([agreement(val.iloc[rng.integers(0, len(val), len(val))]) for _ in range(2000)])
    sample_scores = pd.DataFrame({"sample": agreement(val), "low": boots.quantile(0.025), "high": boots.quantile(0.975)})
    report = pd.DataFrame(classification_report(val["human"], val["vader_label"], labels=CLASSES, output_dict=True, zero_division=0)).T
    display(sample_scores.round(3)); display(report.loc[CLASSES, ["precision", "recall", "f1-score", "support"]].round(3))
    cm.to_csv(config.TABLES / "vader_validation_confusion.csv")"""),
    FOUND["v_sample"],
    md("""## Step 5. Agreement for the whole review set

**In simple words.** The sample over represents unhappy reviews, so plain sample accuracy understates how often VADER is right across all reviews, where nearly every review is positive. Weighting each review by how many it stands for gives the estimate for the full set.

**Technical note.** Weighted accuracy, macro F1 and kappa use the stratum weights as sample weights (a Horvitz Thompson style estimate). Intervals come from bootstrapping within each layer, which keeps the sampling design."""),
    code("""if READY:
    def layered(frame, rng):
        return pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for _, g in frame.groupby("stratum")])
    rng = np.random.default_rng(config.SEED)
    wb = pd.DataFrame([agreement(b, b["weight"]) for b in (layered(val, rng) for _ in range(2000))])
    population = pd.DataFrame({"whole set (weighted)": agreement(val, val["weight"]), "low": wb.quantile(0.025), "high": wb.quantile(0.975)})
    out = pd.concat([sample_scores.rename(columns={"sample": "estimate"}).add_prefix("sample "), population], axis=1)
    out.to_csv(config.TABLES / "vader_validation_scores.csv")
    display(population.round(3))"""),
    FOUND["v_population"],
    md("""## Step 6. Where VADER goes wrong

**In simple words.** This step looks at the direction of VADER's mistakes. The main worry is that guests often complain politely, so VADER may read a complaint as positive and make listings look better than they are.

**Technical note.** Share of person negative reviews that VADER scored positive, and the reverse, in the sample and weighted to all English reviews, with 95% intervals from bootstrapping within each layer. Mean compound score for each person label. Notes written during labelling (for example mixed or sarcastic) are counted for the misclassified reviews. Review text is not printed."""),
    code("""if READY:
    bias = pd.Series({
        "person negative, VADER positive": ((val.human == "negative") & (val.vader_label == "positive")).sum() / (val.human == "negative").sum(),
        "person positive, VADER negative": ((val.human == "positive") & (val.vader_label == "negative")).sum() / (val.human == "positive").sum(),
        "person neutral, VADER positive": ((val.human == "neutral") & (val.vader_label == "positive")).sum() / max((val.human == "neutral").sum(), 1)})
    def wshare(frame, h, v):
        m = frame.human == h
        return frame.weight[m & (frame.vader_label == v)].sum() / frame.weight[m].sum()
    pairs = [("negative", "positive"), ("positive", "negative"), ("positive", "neutral")]
    rng = np.random.default_rng(config.SEED)
    wb = [[wshare(b, h, v) for h, v in pairs] for b in (layered(val, rng) for _ in range(2000))]
    bias = pd.DataFrame({"sample share": [((val.human == h) & (val.vader_label == v)).sum() / (val.human == h).sum() for h, v in pairs],
                         "all English reviews (weighted)": [wshare(val, h, v) for h, v in pairs],
                         "weighted low": np.percentile(wb, 2.5, axis=0), "weighted high": np.percentile(wb, 97.5, axis=0)},
                        index=[f"person {h}, VADER {v}" for h, v in pairs])
    bias.to_csv(config.TABLES / "vader_validation_errors.csv")
    display(bias.round(3))
    display(val.groupby("human")["compound"].describe()[["count", "mean", "25%", "50%", "75%"]].loc[CLASSES].round(3))
    wrong = val[val.human != val.vader_label]
    print("notes on misclassified reviews:", wrong["note"].dropna().astype(str).str.lower().value_counts().head(10).to_dict())
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.boxplot([val.loc[val.human == c, "compound"] for c in CLASSES], showfliers=True)
    ax.set_xticks([1, 2, 3], [f"person {c}" for c in CLASSES]); ax.axhline(0.05, ls="--", color="grey", lw=0.8)
    ax.axhline(-0.05, ls="--", color="grey", lw=0.8); ax.set_ylabel("VADER compound score")
    ax.set_title("VADER scores against the person's label")
    style.save(fig, config.FIGURES / "vader_validation.png"); plt.show()"""),
    FOUND["v_errors"],
    md("""## Step 7. Agreement between two people (if a second rater was used)

**In simple words.** If a second person labelled some reviews, their agreement with the first person shows how hard the task is. VADER cannot be expected to agree with a person more than two people agree with each other.

**Technical note.** Cohen's kappa on the rows both people labelled as positive, neutral or negative. Skipped when column E is empty."""),
    code("""if READY:
    both = val[val["second"].isin(CLASSES)]
    if len(both) >= 20:
        print(f"{len(both)} reviews labelled by both people, kappa {cohen_kappa_score(both.human, both.second, labels=CLASSES):.3f}, "
              f"VADER against person one on the same rows {cohen_kappa_score(both.human, both.vader_label, labels=CLASSES):.3f}")
    else:
        print("No second rater, step skipped.")"""),
    FOUND["v_second"],
    md("""## Step 8. Summary for the report

**In simple words.** The figures the Design and Discussion chapters quote.

**Technical note.** Kappa is read with Landis and Koch's (1977) bands, 0.41 to 0.60 moderate, 0.61 to 0.80 substantial, above 0.80 almost perfect."""),
    code("""if READY:
    display(out.round(3))"""),
    FOUND["v_summary"],
]
