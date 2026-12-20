# Explainable Prediction of Guest Satisfaction in Malta's Short Let Market

MSc dissertation code (7CS077 Dissertation), Mustafa Robert Maloul, 2515705.

The project predicts the overall Airbnb rating (out of 5) of Malta listings from host
controlled listing attributes, from VADER review sentiment and from both, compares the
three with listing grouped cross validation and a corrected resampled t test, and explains
the models with grouped SHAP values.

Data source: Inside Airbnb, Malta, snapshots of 26 September 2025 and 21 September 2026,
https://insideairbnb.com/get-the-data/, licensed under CC BY 4.0. The five raw files are included unchanged in `data/raw` under that licence, as Inside Airbnb keeps
about the last 12 months online and the 2025 snapshot may no longer be downloadable there. Credit Inside Airbnb and the snapshot dates
when using them.

## Start here (for markers)

Nothing needs to be installed to check the work.

1. **Read the results.** Open any notebook in the `notebooks` folder on GitHub. Each one is saved with the outputs of the
   reported run. A good order is `09_research_conclusions` (answers to RQ1 to RQ3 and H1 to H3), `05_modelling_and_ablation`,
   `06_shap_and_stability`, then `08_artefact`.
2. **Look at the data.** `data/processed/samples/` holds the first 50 rows of every processed file as CSV, which opens in
   Excel. The full files are Parquet (open with `pandas.read_parquet`). They hold listing features and review scores only,
   with no host names, reviewer names or review text.
3. **Find the tables and figures** quoted in the report in `results/tables` and `results/figures`.
4. **Rerun it** by following "How to run" below. The "Rerun the analysis, no download needed" route uses the files in this
   folder and needs no download.

## Folder structure

```
project/
├── data/raw/2025-09, 2026-09  Inside Airbnb files (listings.csv.gz, reviews), unchanged, CC BY 4.0
├── data/processed/            Parquet outputs of notebooks 01 to 04 (no review text)
├── notebooks/                 00 to 09, run in order (03b follows 03, and 05b, 06b, 07b to 07e follow 05, 06 and 07)
├── data/validation/           Hand labels without review text, and the key (the original sheet is never shared)
├── src/                       Shared code used by every notebook and by the artefact
│   ├── config.py              Every path, threshold and setting, each linked to the proposal
│   ├── data_prep.py           Loading and cleaning
│   ├── sentiment.py           Language detection, VADER, listing aggregation
│   ├── features.py            The three feature sets and the preprocessing pipeline
│   ├── evaluation.py          Grouped folds, nested tuning, baseline, band errors, corrected t test
│   ├── explain.py             Grouped SHAP rankings, the stability rule, model agreement
│   └── style.py               Shared chart and print style
├── artefact/predict.py        The artefact: rating plus SHAP explanation for one listing
├── artefact/test_predict.py   Tests on unseen and invalid inputs
├── artefact/example_*.json    A typical, a weak and an invalid listing to try the artefact on
├── models/                    Saved final model bundle (written by notebook 08)
└── results/                   Tables (CSV) and figures (PNG) for the dissertation
```

## Three ways to check the work

1. **Read only, nothing to install.** Every notebook is saved with the outputs of the reported run. Open them in
   Jupyter, or open the PDF and web page copies in the folders next to this project.
2. **Rerun the analysis, no download needed.** This folder includes the processed data (`data/processed`), the saved
   intermediate results (`results/tables/cache`) and the hand labels without review text (`data/validation`). After
   step 2 below, notebooks 00, 03b, 04 to 07b, 07e, 07f, 08 and 09 and the tests run straight away. With the saved
   results, 03b, 04, 05, 05b, 07e, 07f, 08 and 09 each finish in a few minutes. Notebooks 06 and 06b recompute SHAP
   values, which takes about one hour and three and a half hours (Table 24 of the report).
3. **Rerun everything from the raw data.** Notebooks 01, 02, 03, 07c and 07d read the raw Inside Airbnb files, which
   are included in `data/raw` both here and in the archive submitted for marking. Deleting `results/tables/cache` makes every model train again from scratch, which takes
   about 11.5 hours on two cores.

## How to run

These steps are for Windows with Anaconda or Miniconda. Run them in **Anaconda Prompt**, not PowerShell.

Extract the whole zip first and keep its folder structure. The notebooks must stay in the `notebooks` folder of this
project, next to `src`, `data` and `results`, as they load the shared code from `src`. A notebook copied or uploaded
somewhere else stops at its first cell with a message naming the folder it was opened from. In Jupyter, choose the
kernel **Python (malta)** (Kernel, Change Kernel) so the notebooks use the environment created in step 2.

1. Notebooks 01, 02, 03, 07c and 07d read the five Inside Airbnb files for Malta, which are already in place, still compressed,
   as shown below. Nothing needs downloading. Inside Airbnb publishes them under a CC BY 4.0 licence, so credit Inside Airbnb and
   the snapshot dates when using them.

```
data\raw\2025-09\listings.csv.gz    data\raw\2025-09\reviews.csv.gz
data\raw\2026-09\listings.csv.gz    data\raw\2026-09\reviews.csv.gz    data\raw\2026-09\listings_summary.csv
```

2. Create the environment once, from this folder.

```bat
conda create -n malta python=3.13 -y
conda activate malta
pip install -r requirements.txt
python -m ipykernel install --user --name malta --display-name "Python (malta)"
```

3. Run the 18 notebooks in order (several hours on a four core laptop, most of it in 05, 06, 06b, 07 and 07b).

```bat
cd notebooks
set OMP_WAIT_POLICY=PASSIVE
for %n in (00_project_setup 01_data_ingestion 02_cleaning_and_eda 03_sentiment_vader 03b_vader_validation 04_feature_sets 05_modelling_and_ablation 05b_all_metrics 06_shap_and_stability 06b_model_agreement 07_robustness 07b_robustness_checks 07c_improvement_tests 07d_temporal_evaluation 07e_sample_and_multiple_tests 07f_host_groups_and_stability 08_artefact 09_research_conclusions) do jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 %n.ipynb
cd ..
```

   The notebooks already contain the outputs of the reported run, so they can be read in Jupyter (`jupyter lab`),
   or as PDF or web pages in the folders next to this project, without running anything. Long steps save their progress, so a stopped run resumes.

4. Test and use the artefact, from this folder.

```bat
python -m pytest artefact -v
python artefact\predict.py artefact\example_listing.json
python artefact\predict.py artefact\example_weak_listing.json
python artefact\predict.py artefact\example_new_listing.json
python artefact\predict.py artefact\example_invalid_listing.json
```

   The tests should end with 15 passed. The first two commands print an estimated rating with the eight details
   that moved it most, and the offer based estimate from the attributes only model, so a host can see how far
   the reviews move the rating from what the listing's details alone suggest. The third scores a listing with no
   reviews through the attributes only fallback, whose accuracy on genuinely new listings is not validated, and
   the last is rejected with the reason. The tool explains and monitors ratings. It is not a forecast.

`src/config.py` has a `FAST_MODE` switch. When it is `True`, notebooks 05 to 08 use 3,000 listings, one repeat
and a small tuning budget, which is useful only to check the setup. It is `False` for every reported result.

The notebook text is kept in `nb_part1.py`, `nb_findings.py` and `commentary.py`, and `build_notebooks.py` writes
the notebooks from them. `refresh_text.py` updates the text of a notebook without rerunning it.
Notebooks 03b, 07d, 07e and 07f are written by `build_extra_notebooks.py` from `nb_03b.py`, `nb_07d.py`, `nb_07e.py`, `nb_07f.py`
and `nb_extra_findings.py`. Notebook 03b reads the hand labels without review text in `data/validation`.

## Notebook map

| Notebook | Proposal link | Main outputs |
|---|---|---|
| 00 Project setup | Business problem, methodology, hypotheses, target, reproducibility | `environment_versions.csv`, `proposal_settings.csv` |
| 01 Initial Data Analysis | Objective 2 | Snapshot overlap, `snapshot_missingness.csv`, `ida_rating_shape.csv`, `ida_numeric_shape.csv`, `ida_near_constant.csv`, `ida_consistency.csv` |
| 02 Exploratory Data Analysis | Objective 2, H1 and H3 evidence, leakage rule | `rating_ceiling.csv`, `snapshot_shift.csv`, `leakage_correlations.csv`, rating histogram |
| 03 Sentiment analysis (VADER) | Objective 3, H2 evidence | `review_scores.parquet` (no text), `listing_sentiment.parquet` |
| 03b VADER validation | Objective 3, accuracy of VADER against hand labels | `vader_validation_scores.csv`, `vader_validation_confusion.csv` (after the 200 reviews are labelled) |
| 04 Feature engineering and preprocessing | Objectives 2 and 3, ablation | `row_counts.csv` (Table 3), `feature_sets.csv`, `check_log_transform.csv`, `check_price_within_year.csv`, `modelling_table.parquet` |
| 05 Modelling and ablation | Objective 4, RQ1, RQ2, H1, H2 | `cv_results.csv`, `error_by_band.csv`, `hypothesis_tests.csv` |
| 05b All metrics | Objectives 4 and 6 | `regression_all_metrics.csv`, `classification_all_metrics.csv`, `flag_metrics.csv`, confusion matrices and ROC curves |
| 06 SHAP and stability | Objective 5, RQ3, H3 | `shap_by_snapshot.csv`, top 10 chart |
| 06b Model agreement | Objective 5, RQ3 | `shap_by_model.csv`, `model_agreement.csv` |
| 07 Robustness | Objective 6 | Median split classification, sentiment as second target |
| 07b Robustness checks | Objective 6 | No superhost model, ten review recheck, balanced rating band weights |
| 07c Improvement tests | Extension | `improvement_tests.csv`, `complaint_themes.csv` |
| 07d Temporal evaluation | Objective 6, estimation against prediction | `review_cutoffs.csv`, `out_of_time_results.csv`, `out_of_time_tests.csv`, `prospective_results.csv`, `prospective_tests.csv`, `prospective_change.csv`, `temporal_summary.csv` |
| 07e Sample checks and multiple tests | Objective 6, English only sample, multiple comparisons, run times | `representativeness.csv`, `english_share_by_locality.csv`, `error_by_english_share.csv`, `hypothesis_tests_holm.csv`, `secondary_tests_holm.csv`, `run_time_benchmark.csv` |
| 07f Host groups and stability | Objectives 5 and 6, dependence between a host's listings and between snapshots | `host_grouped_check.csv`, `host_grouped_tests.csv`, `stability_bootstrap_overlap.csv`, `stability_bootstrap_top5_share.csv` |
| 08 Artefact | Artefact | `models/final_model.joblib`, pytest results |
| 09 Research conclusions | All RQs and hypotheses | Answers, verdicts and what the study can and cannot claim |

## Data facts recorded by the notebooks

- **Snapshots.** 12,570 listings (scraped 26 and 27 September 2025) and 13,256 listings
  (scrape dated 21 September 2026, fetched 22 to 24 September). The same season one year
  apart, three months after the short let rules began on 15 June 2026. 9,096 listings
  appear in both (72.4% of 2025), so every split is grouped by listing.
- **Listing ids** exceed 2^53 and are read as text; read as numbers they round and break joins.
- **Reviews.** 764,624 review rows hold 468,136 unique reviews, because the 2026 file
  repeats most 2025 reviews. Each unique review is scored once and aggregated per snapshot.
  60.0% are English (langid), 3.8% are too short to classify.
- **Fields empty in the September 2026 export.** host_since, host_response_time,
  host_response_rate, host_acceptance_rate and instant_bookable are excluded. Host tenure
  is rebuilt for 2026 from hosts_time_as_user_years and months; for the 3,320 hosts in both
  snapshots it agrees with host_since within two months for 99.9%. Price is missing for
  8.5% of 2026 listings and is filled with the training fold median.
- **Localities.** The detailed files hold 367 free text neighbourhood spellings, so each
  listing is assigned to the nearest of 67 cleaned locality centroids.
- **Leakage.** The six category ratings correlate 0.45 to 0.78 (Spearman) with the overall
  rating. They are dropped in notebook 02 and refused by `get_feature_set`.
- **Modelling table.** 15,820 rows from 10,042 listings with a rating and 3 or more English
  reviews (7,416 from 2025, 8,404 from 2026); 9,669 rows have 10 or more (recheck).

## Decisions added after the proposal

- Error is reported by rating band (below 4.5, 4.5 to 4.75, 4.75 and above).
- The median split labels listings above the training fold median as high, and reports the class share.
- SHAP agreement between the three models is reported alongside the H3 snapshot test.
- The artefact saves whichever feature set won H2, so new listings without reviews can be
  scored when sentiment adds nothing.
- R squared is reported next to RMSE and MAE.
- A robustness check retrains the combined models with weights that give each rating band equal
  total weight (computed from the training fold only). Weighting was chosen over oversampling such
  as SMOTE, which would invent or copy rows and could place copies of one listing on both sides of a split.
- SHAP explanation was split into 06 (H3, by snapshot) and 06b (agreement between models) so
  each notebook finishes within two hours on a two core machine.
- Notebooks 00 to 04 follow a full IDA and EDA structure (business framing, formal hypotheses, data type,
  identifier, duplicate and missing value checks, outliers, statistical tests per feature, multicollinearity,
  and a step by step preprocessing record). Their written findings live in `nb_findings.py` and were written
  from the outputs of the full run.
- Notebook 03 writes `results/review_sentiment_scores.csv`, one row per English review with its review id,
  listing id, date, snapshots, VADER compound score and label. Review text is not included, as the ethics
  approval requires.
- Notebook 01 classifies all 86 columns by type and role (`ida_column_types.csv`) and checks the shape of the rating and every number column (skewness, excess kurtosis, D'Agostino K²
  normality test, QQ plot), columns that hardly vary, consistency of dates and counts, and whether price means the
  same in both years. The 2026 price comes from a stay quote (`price_quote_*` columns) and is about a third higher
  for the same listings.
- Notebook 02 measures how listings changed between years (KS statistic, chi square with Cramér's V).
- Notebook 04 records the mean or median choice for every gap and the ordinal or one hot choice for every category,
  and tests mean imputation, missing value flags and an ordinal room type (no difference). It also tests a log transform of the skewed features for Ridge and price measured within each year. The main
  comparison keeps the untransformed features fixed in the proposal, and both checks are reported as limitations.
- Notebook 07c tests ways to improve accuracy. Counting complaint themes in English reviews (dirt, noise, broken
  things, host problems) raises R squared from 0.48 to 0.53. It is an extension and does not change the H1 to H3 verdicts.
- Notebook 09 ends with a business breakdown for hosts, platforms and the tourism authority.
- All notebook text is written in the third person, and every code cell is followed by a note on what was found.
- Every notebook is organised as numbered steps, each with a plain explanation and a technical note, and
  ends with a summary of what was done, the results, an objectives check and the limitations.
