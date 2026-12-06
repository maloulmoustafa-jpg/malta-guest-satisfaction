"""Markdown for notebooks 05 to 08, placed into the executed notebooks by add_commentary.py.

Each code cell gets a numbered step header with an "In simple words" paragraph and a "Technical note".
Key outputs get a "What was found" note, and each notebook ends with a summary of what was done, the results,
an objectives check and the limitations. All numbers come from the full run on September 2025 and
September 2026. Notebooks 00 to 04 carry their markdown inline (nb_part1.py and nb_findings.py).
"""


def st(n, title, simple, tech):
    return f"## Step {n}. {title}\n\n**In simple words.** {simple}\n\n**Technical note.** {tech}"


def found(simple, tech, business=None):
    out = f"**What was found.** {simple}\n\n**Technical note.** {tech}"
    return out + (f"\n\n**What this means for the business.** {business}" if business else "")


def intro(title, purpose, objectives, steps, link):
    o = "\n".join(f"{i}. {x}" for i, x in enumerate(objectives, 1))
    s = "\n".join(f"{i}. {x}" for i, x in enumerate(steps, 1))
    return (f"# {title}\n\n**What this notebook is for.** {purpose}\n\n### Objectives\n\n{o}\n\n"
            f"### Steps in this notebook\n\n{s}\n\n**Link to the study.** {link}")


def summary(done, results, objectives, limits):
    d = "\n".join(f"* {x}" for x in done)
    r = "\n".join(f"* {x}" for x in results)
    o = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in objectives)
    l = "\n".join(f"* {x}" for x in limits)
    return (f"## Notebook Summary\n\n### What was done\n\n{d}\n\n### Results\n\n{r}\n\n### Objectives check\n\n"
            f"| Objective | Achieved? | Evidence |\n|---|---|---|\n{o}\n\n### Limitations and challenges\n\n{l}")


SETUP = st(1, "Load the tools",
           "The first step opens the toolbox before any work starts. It holds the code and the settings every notebook shares.",
           "Imports the libraries and the project package `src`, so every notebook prepares and splits the data in "
           "exactly the same way. The printed `FAST_MODE` must be False for reported results.")

SETUP_FOUND = found("The tools loaded and `FAST_MODE` is False, so every number in this notebook comes from the full data.",
                    "With `FAST_MODE` set to True, the notebook would use a 3,000 listing sample for code checks only.")
C, INTRO, RESULTS, OUTRO = {}, {}, {}, {}

# ══ 05 ══
INTRO["05_modelling_and_ablation"] = intro(
    "05 Modelling and Ablation",
    "This notebook trains three different models on three sets of information and tests, fairly, whether listing details beat a "
    "simple guess (H1) and whether adding reviews makes the guesses better (H2). Every step of the model building is shown, "
    "from the split and the preparation pipeline to tuning, cross validation scores and a check of the predictions.",
    ["Test H1, listing details against always guessing the average.",
     "Test H2, listing details plus reviews against listing details alone.",
     "Show that preparation, tuning and testing are done inside cross validation, and that tuning was worth it.",
     "Check how well the models do on weak, middle and strong listings."],
    ["Load the tools", "Split the data fairly", "Look inside the model pipeline", "Set up the tuning search",
     "Train, tune and test every model", "Look at the scores fold by fold", "Look at the tuned settings",
     "Check whether tuning was worth it", "Check errors by rating band", "Run the hypothesis tests", "Chart the results",
     "Compare predictions with actual ratings", "Show why the category scores are left out"],
    "Objective 4, RQ1, RQ2, H1 and H2.")
C["05_modelling_and_ablation"] = [
    SETUP,
    st(2, "Split the data fairly",
       "The listings are cut into five groups. Each time, the model learns from four groups and is tested on the fifth, "
       "like a quiz with questions it has not seen. This is done three times with different cuts, giving 15 tests.",
       "Five fold cross validation repeated three times (15 outer folds), grouped by listing id so a listing in both "
       "snapshots never sits in training and testing at once. A single random train and test split would be less "
       "reliable, since one lucky or unlucky split could decide the answer, and with listings appearing in both years a "
       "plain random split would place the same listing on both sides. The table shows each fold's size, that no listing "
       "is shared, and that weak listings are spread evenly."),
    st(3, "Look inside the model pipeline",
       "Each model is a recipe in two parts. The first part fills gaps, puts numbers on the same scale and turns "
       "categories into yes or no columns. The second part is the model itself. Both parts learn only from the training "
       "listings of each fold.",
       "A scikit-learn `Pipeline` of the `ColumnTransformer` from notebook 04 Step 15 (median imputation and scaling for "
       "numbers, constant imputation and one hot encoding for categories) and the model. Fitting the whole pipeline "
       "inside each fold means imputation medians, scaling and encoded levels never see test data (Cawley and Talbot, "
       "2010). The table lists every step of the XGBoost pipeline with the combined feature set, in the order it runs."),
    st(4, "Set up the tuning search",
       "Every model has dials, such as how deep each tree can grow. Instead of guessing, the computer tries 20 different "
       "dial settings for each model and keeps the one that does best on listings held back from training.",
       "`RandomizedSearchCV` with 20 settings drawn from the ranges below (Table 3.3 of the Design chapter), scored by "
       "RMSE on three inner `GroupKFold` folds inside each outer training fold. This is nested cross validation, so the "
       "outer test fold never influences the chosen settings. Random search was preferred to a full grid search, which "
       "would need thousands of fits for XGBoost's seven settings, and it finds good settings with far fewer tries "
       "(Bergstra and Bengio, 2012). The mean baseline has no settings to tune."),
    st(5, "Train, tune and test every model",
       "This step trains a simple model (Ridge), and two tree models (Random Forest and XGBoost) on listing details only, "
       "reviews only and both. It also includes a \"model\" that always guesses the average rating, as the bar to beat.",
       "For each of the 15 outer folds the search above picks settings on the training part, the best pipeline is "
       "refitted on the whole training part and scored on the test fold. RMSE, MAE and R squared are saved per fold. "
       "Each model and feature set saves its results when done, so an interrupted run resumes with identical numbers."),
    st(6, "Look at the scores fold by fold",
       "An average can hide a model that is great on one test and poor on another. This step shows all 15 scores for "
       "every model, so their spread can be judged.",
       "Mean, standard deviation, minimum and maximum RMSE and the mean and standard deviation of R squared across the "
       "15 outer folds, with a box plot per configuration. Saved to `cv_spread.csv`."),
    st(7, "Look at the tuned settings",
       "This step shows which dial settings the search chose for each model, and whether it chose similar settings "
       "every time.",
       "The `best_params_` of each outer fold for the combined feature set, read from `cv_results.csv`, summarised as the "
       "most common or median value and the range chosen. Saved to `tuned_settings_combined.csv`."),
    st(8, "Check whether tuning was worth it",
       "Each model is also run with its default settings on exactly the same 15 tests, to see whether the tuning "
       "actually improved the guesses.",
       "Default settings (Ridge alpha 1, Random Forest with 200 fully grown trees, XGBoost library defaults) against the "
       "tuned results, combined set, compared with the corrected resampled t test. Saved to `tuning_gain.csv`."),
    st(9, "Check errors by rating band",
       "This step checks how far off the guesses are for weak listings (below 4.5), middle listings and strong listings "
       "(4.75 and above), because a good overall score can hide poor guesses on weak listings.",
       "Mean absolute error within each rating band, averaged over the 15 test rounds."),
    st(10, "Run the hypothesis tests",
       "This step checks whether the improvements are big enough that they are not just luck.",
       "The corrected resampled t test (Nadeau and Bengio, 2003). Test rounds share training data, so a normal t test "
       "would be too confident. The correction widens the uncertainty. A gain counts only if p < 0.05."),
    st(11, "Chart the results",
       "One picture showing the error of every model and information set against the simple guess.",
       "Bar chart of mean RMSE by model and feature set, with the mean baseline as a dashed line."),
    st(12, "Compare predictions with actual ratings",
       "Each listing's predicted rating is plotted against its real rating, using a model that never saw that listing. "
       "Dots on the dashed line are perfect guesses.",
       "Out of fold predictions for the best combined model over the five folds of the first repeat, each fold refitted "
       "with the settings its own search chose. Shows actual against predicted, the distribution of errors, and errors "
       "by rating band. Predictions are saved so the chart can be redrawn without refitting."),
    st(13, "Show why the category scores are left out",
       "Airbnb guests also give small scores for value, accuracy, cleanliness and so on, at the same moment as the overall "
       "stars. Some studies feed these into the model and report very high accuracy. This step shows what happens if "
       "that is done here.",
       "XGBoost with the typical tuned settings from Step 7, five folds of the first repeat, combined set with and without "
       "the six `review_scores_*` sub scores. The sub scores are target leakage (Kaufman et al., 2012). They are recorded "
       "with the rating, so a model using them cannot be applied before guests have rated a stay, which is exactly when a "
       "host needs a prediction. This step is shown only as evidence, and the sub scores are never used in the study."),
]
RESULTS["05_modelling_and_ablation"] = {
    0: SETUP_FOUND,
    1: found("Each of the 15 tests learns from about 12,650 rows and is tested on about 3,150 rows from about 2,008 listings. No "
             "listing ever sits on both sides, and every test fold has a similar share of weak listings, so the tests are "
             "comparable.",
             "Grouped by listing id. The share below 4.5 in the test folds ranges from 0.118 to 0.143 against 0.131 overall, so "
             "no stratification is needed."),
    2: found("The table confirms that each model is the two part recipe, preparation then model, so filling gaps and one hot "
             "encoding happen inside every training fold.",
             "Same preprocessor as notebook 04 Step 15, giving 55 columns after encoding. Fitting it inside each fold stops "
             "test data from reaching the imputation medians, the scaling or the encoded levels."),
    3: found("The table lists every dial that is tuned and the range tried. Ridge has one dial, Random Forest three and XGBoost seven.",
             "Twenty random draws per outer fold, each scored on three inner grouped folds, so each model and feature set is "
             "fitted 60 times per outer fold, 900 times across the 15 folds, plus the 15 refits."),
    5: found("Scores are steady across the 15 tests. The best model's error ranges from 0.170 to 0.196, and R squared varies by "
             "only about 0.02, so no single lucky split drives the results. The gaps between feature sets are several times "
             "larger than this spread.",
             "RMSE standard deviation 0.007 to 0.009 for every configuration. Combined Random Forest R squared 0.482 (sd 0.016), "
             "combined XGBoost 0.480 (sd 0.016), combined Ridge 0.455 (sd 0.022). The H2 gain for Random Forest, 0.025, is "
             "about three times the fold spread."),
    6: found("The search made sensible and consistent choices. Ridge settled on a fairly strong penalty, Random Forest on deep "
             "trees that look at a fraction of the details at each split, and XGBoost on a slow learning rate with several "
             "hundred trees.",
             "Ridge alpha median 98.8 (26.7 to 180.9). Random Forest `max_depth` 24 in every fold, `min_samples_leaf` mostly 1 "
             "(1 to 5), `max_features` sqrt or 0.3. XGBoost learning rate median 0.020 (0.011 to 0.027), `n_estimators` median "
             "494, `max_depth` mostly 5 (4 to 8). Random Forest always chose the deepest option offered, so slightly deeper "
             "trees might help a little, which is noted as a limitation."),
    7: found("Tuning helps XGBoost a little and makes no real difference to Random Forest or Ridge. XGBoost improves most, from "
             "0.190 to 0.181, and Random Forest from 0.184 to 0.181, while Ridge gives the same result either way.",
             "Gains 0.0086 for XGBoost (p < 0.001) and 0.0030 for Random Forest (p = 0.048). After Holm's correction within the family of extension tests (notebook 07e), the Random Forest gain is no longer significant (adjusted p 0.31), and the XGBoost gain is significant but below the practical threshold of 0.01 stars. Ridge with the default alpha of 1 "
             "gives 0.1857 against 0.1856 tuned (p = 0.50), since with over 12,000 training rows the penalty matters little. "
             "Without tuning, XGBoost would have ranked behind Ridge, so tuning changes which model looks best."),
    4: found("Every model beats the simple guess. Listing details alone cut the error by up to 18%. Reviews alone do "
             "a little better. Using both does best, cutting the error by about 28%. The best models explain about "
             "half of the differences between listings.",
             "Mean baseline RMSE 0.252. Attributes 0.206 (Random Forest), 0.208 (XGBoost), 0.223 (Ridge). Sentiment about "
             "0.198. Combined 0.181 (Random Forest), 0.181 (XGBoost), 0.186 (Ridge). R squared 0.33 attributes, 0.38 "
             "sentiment, 0.48 combined. With both sources the simple Ridge model comes close to the tree models.",
             "A cheaper, easier to explain model would lose little accuracy once reviews are included."),
    8: found("The models help most on weak listings, where the simple guess is worst. But they still miss weak listings "
             "by almost 0.3 stars on average, because they pull low ratings towards the middle.",
             "MAE below 4.5 falls from 0.49 (baseline) to 0.34 (attributes) and 0.29 (combined). At 4.75 and above it falls "
             "from 0.15 to about 0.10. In the middle band all models sit near 0.11.",
             "The model is better at flagging listings likely to be rated poorly than at promising an exact score."),
    9: found("Both hypotheses are supported for all three models. Listing details beat the simple guess, and adding "
             "reviews beats listing details alone. None of these gains could reasonably be luck.",
             "H1 gains 0.029 to 0.046 RMSE. H2 gains over attributes 0.025 to 0.037 and over sentiment alone 0.012 to "
             "0.017. All p < 0.001. Reviews and ratings come from the same guests, so part of the sentiment gain reflects "
             "that shared source."),
    10: found("Every bar is below the dashed line, and the orange bars (both sources) are lowest for every model.",
             "Ranking for every model is baseline, then attributes, then sentiment, then combined."),
    11: found("Most dots sit close to the dashed line between 4.5 and 5, and the errors are centred on zero, so the model is not "
              "biased overall. But the cloud is flatter than the line, so the model pulls ratings towards the middle. Weak listings are predicted about 0.27 stars too high on average, and top listings "
              "about 0.08 stars too low.",
              "15,820 out of fold predictions, mean error minus 0.0008, RMSE 0.1805, correlation 0.70 (R squared about 0.49). "
              "Mean error plus 0.267 below 4.5, plus 0.042 between 4.5 and 4.75, minus 0.076 at 4.75 and above. This pull "
              "towards the mean is typical when the target is bunched, and is why notebook 07b tests band weighting.",
              "The prediction is best used to rank listings by risk rather than to promise an exact score. A predicted 4.6 "
              "marks a listing that is likely to be well below the market."),
    12: found("Adding the six category scores makes the model look far better, with R squared jumping from 0.48 to 0.86. That is "
              "not a better model. It copies part of the answer, since guests give those scores together with the overall stars.",
              "Spearman correlation with the rating from 0.39 (location) to 0.83 (value). RMSE falls from 0.181 to 0.093. The "
              "study keeps R squared 0.48 as an honest measure of what can be predicted before guests rate a stay, and the "
              "category scores are never used in any model.",
              "A model built on the category scores cannot help a host before reviews arrive. The study's model can, which is "
              "the point of the artefact."),
}
OUTRO["05_modelling_and_ablation"] = summary(
    ["Split 15,820 listing rows into grouped folds, five folds repeated three times.",
     "Trained and tuned Ridge, Random Forest and XGBoost on three feature sets, plus a mean baseline, with imputation, "
     "scaling and one hot encoding inside each fold and a nested random search for the settings.",
     "Compared tuned and default settings, looked at scores fold by fold, and plotted predictions against actual ratings.",
     "Showed what happens when the category scores are used, to explain why they are left out.",
     "Measured RMSE, MAE, R squared and error by rating band, and ran the corrected resampled t test."],
    ["H1 supported for all models (p < 0.001).", "H2 supported for all models (p < 0.001).",
     "Best model Random Forest with both sources, RMSE 0.181 and R squared 0.48, against 0.252 for the baseline.",
     "Error on weak listings falls by about 40% but stays near 0.3 stars.",
     "Tuning improves XGBoost (0.0086) and Random Forest (0.0030) significantly but not Ridge.",
     "Scores are stable across folds (RMSE sd under 0.01), and predictions are unbiased overall but pulled towards the middle.",
     "Using the category scores would raise R squared to 0.86 by copying the answer, so 0.48 is the honest figure."],
    [("Test H1", "Yes, supported", "Gains 0.029 to 0.046, p < 0.001"),
     ("Test H2", "Yes, supported", "Gains 0.025 to 0.037 over attributes, p < 0.001"),
     ("Check errors by band", "Yes", "MAE below 4.5 of 0.29 for the best model"),
     ("Show preparation, tuning and validation", "Yes", "Pipeline table, search ranges, chosen settings, tuning gain, fold scores")],
    ["The models still pull weak listings towards the average.",
     "Random Forest always chose the deepest trees offered (24), so a wider search might gain a little.",
     "Reviews and ratings come from the same guests, so part of the H2 gain is expected.",
     "A full run takes about two hours on a two core laptop, so results are saved as each model finishes."])

# ══ 06 ══
INTRO["05b_all_metrics"] = intro(
    "05b All Evaluation Metrics",
    "Notebook 05 judged the models mainly by RMSE. This notebook reports every standard measure of success, for both kinds "
    "of task. For predicting the star rating it adds MSE, median error, percentage error, the largest error and the share of "
    "listings predicted within a tenth and a quarter of a star. For the above or below median question it adds precision, "
    "recall, specificity, F1, balanced accuracy and the area under the precision recall curve, with confusion matrices and "
    "ROC curves. It also measures how well the rating predictions flag weak listings.",
    ["Report all regression measures for every model and feature set.",
     "Report all classification measures, with confusion matrices and ROC curves.",
     "Measure the precision and recall of flagging weak listings (below 4.5).",
     "Show that the measures come from exactly the same models as notebooks 05 and 07."],
    ["Load the tools", "Load the data and saved results", "Rebuild the predictions", "Report all regression measures",
     "Measure how well weak listings are flagged", "Report all classification measures", "Draw confusion matrices and ROC curves"],
    "Objective 4 and 6, RQ1, RQ2, H1 and H2, supporting Chapter 4.")
C["05b_all_metrics"] = [
    SETUP,
    st(2, "Load the data and saved results",
       "The same listings and the same tests as notebooks 05 and 07 are loaded, together with the settings each test chose.",
       "Modelling table, the 15 grouped regression folds, and `cv_results.csv` and `classification_results.csv`, which store "
       "the tuned settings of every outer fold."),
    st(3, "Rebuild the predictions",
       "Each model is trained again on each test round with the settings it chose before, so its guesses can be kept and "
       "scored in more ways. No new tuning is done, so the guesses are the same as before.",
       "`evaluation.refit_predictions` sets each fold's saved `best_params_` on a fresh pipeline and refits it on the same "
       "training rows with seed 42. The check compares the refitted fold RMSE with the original. Predictions are cached."),
    st(4, "Report all regression measures",
       "Several ways of measuring the error are shown side by side, each answering a slightly different question, such as "
       "how far off a typical guess is, how bad the worst guess is, and how often a guess lands within a quarter of a star.",
       "Mean over the 15 folds of RMSE, MSE, MAE, median absolute error, MAPE, R squared, maximum error and the share of "
       "predictions within 0.10 and 0.25 stars. Saved to `regression_all_metrics.csv`, fold values to "
       "`regression_all_metrics_folds.csv`."),
    st(5, "Measure how well weak listings are flagged",
       "A host or manager mostly wants to know which listings are at risk. Here the rating predictions are turned into a yes "
       "or no warning, flagging a listing when its predicted rating is low, and checked against which listings really are "
       "below 4.5.",
       "Positive class = actual rating below 4.5 (13.1% of rows). A listing is flagged when its prediction falls below 4.5, "
       "4.6 or 4.7. Accuracy, precision, recall, F1 and ROC AUC (with the prediction as the score) per fold, averaged over "
       "15 folds. Saved to `early_warning_metrics.csv`."),
    st(6, "Report all classification measures",
       "The above or below median question from notebook 07 is scored in every standard way, so a reader can see not just "
       "how often the model is right but which mistakes it makes.",
       "Five grouped folds, each fold's saved settings, threshold 0.5 on the predicted probability. Accuracy, balanced "
       "accuracy, precision, recall, specificity, F1, ROC AUC and PR AUC, positive class = above the training median. "
       "Ridge is logistic regression for this task. Saved to `classification_all_metrics.csv`."),
    st(7, "Draw confusion matrices and ROC curves",
       "The boxes count the right and wrong answers of each kind. The curves show how well each model ranks listings at "
       "every possible cut off, where a curve closer to the top left corner is better.",
       "Confusion matrices summed over the five folds, with row percentages, for the combined and attribute Random Forest "
       "and the baseline. ROC curves pool the five folds' out of fold probabilities."),
]

RESULTS["05b_all_metrics"] = {
    0: SETUP_FOUND,
    1: found("The same 15,820 rows and the same tests as notebooks 05 and 07 are used, with ten configurations in each task.",
             "Fifteen grouped regression folds and five grouped classification folds, the first repeat of the same split."),
    2: found("The rebuilt models give exactly the same guesses as the original run, so every new measure describes the models "
             "already reported.",
             "Largest fold RMSE difference 1.1e-16, which is rounding at the last decimal place."),
    3: found("Every measure tells the same story. The combined set is best on all of them, then sentiment, then attributes, then "
             "the average. The best models land within a quarter of a star for 88% of listings and within a tenth of a star "
             "for 56%, against 75% and 32% for always guessing the average. A typical guess is off by under a tenth of a star "
             "(median error 0.087), but a few guesses are off by almost two stars.",
             "Combined Random Forest RMSE 0.181, MSE 0.033, MAE 0.124, median absolute error 0.087, MAPE 2.7%, R squared 0.48, "
             "maximum error 1.85. The maximum error barely improves on the baseline (2.54), as the largest misses are listings "
             "rated far below their reviews and details suggest. MAPE is small for every model, since ratings sit between 1 and 5 "
             "and mostly near 5, so RMSE and MAE are the more telling measures."),
    4: found("The rating predictions work as an early warning. Flagging every listing predicted below 4.6 flags 16% of listings, "
             "catches 61% of the weak ones, and half of the flagged listings really are weak. A stricter cut of 4.5 is right "
             "two times in three but catches only 40%. Listing details alone catch fewer weak listings at every cut.",
             "Combined Random Forest at 4.6, precision 0.50, recall 0.61, F1 0.55, accuracy 0.87, ROC AUC 0.88. Attributes "
             "Random Forest at 4.6, precision 0.42, recall 0.52, F1 0.46, ROC AUC 0.84. The mean baseline flags nothing, so its "
             "accuracy of 0.87 equals the share of listings that are not weak, which shows why accuracy alone misleads here.",
             "The cut can be set by checking capacity. A manager able to check one listing in six uses 4.6, and one able to "
             "check one in three uses 4.7 and catches 84% of weak listings."),
    5: found("Measured every way, the combined models are best at telling higher rated from lower rated listings, right 77% of "
             "the time with balanced precision and recall. One result differs from the rating task. Here listing details beat "
             "review tone, while for the star rating review tone beat listing details.",
             "Combined Random Forest accuracy 0.772, balanced accuracy 0.772, precision 0.765, recall 0.776, specificity 0.768, "
             "F1 0.770, ROC AUC 0.853, PR AUC 0.846. Attributes Random Forest ROC AUC 0.812 against 0.793 for sentiment. Review "
             "tone mainly separates the weak tail, which dominates RMSE, while listing details separate listings around the "
             "median. The baseline always predicts the larger class, so its accuracy is 0.51 and its precision, recall and F1 are 0."),
    6: found("Both kinds of mistake are about equally common for the combined model, so it is not biased towards either answer. "
             "All three combined models trace almost the same ROC curve, well above chance, and the attribute and sentiment "
             "models sit just below.",
             "Combined Random Forest, 6,148 true negatives, 1,863 false positives, 1,750 false negatives and 6,059 true positives "
             "over 15,820 rows. False positive rate 23%, false negative rate 22%."),
}
OUTRO["05b_all_metrics"] = summary(
    ["Rebuilt the predictions of all ten regression and ten classification configurations from their saved settings.",
     "Reported every standard regression and classification measure, an early warning test and confusion matrices with ROC curves."],
    ["The rebuilt predictions match the original run exactly.",
     "Regression, combined Random Forest RMSE 0.181, MAE 0.124, median error 0.087, R squared 0.48, 88% within a quarter star.",
     "Classification, combined Random Forest accuracy 0.77, precision 0.77, recall 0.78, F1 0.77, ROC AUC 0.85.",
     "Early warning at 4.6, precision 0.50, recall 0.61, F1 0.55, against nothing caught by the baseline.",
     "Listing details beat review tone in the classification task, the reverse of the rating task."],
    [("Report all regression measures", "Yes", "Nine measures, combined set best on every one"),
     ("Report all classification measures", "Yes", "Eight measures, confusion matrices and ROC curves"),
     ("Measure flagging of weak listings", "Yes", "Precision, recall and F1 at three cut offs"),
     ("Use the same models as before", "Yes", "Differences of 1e-16 or less")],
    ["Classification uses one repeat of five folds, so its measures are less precise than the 15 fold regression results.",
     "The early warning cut offs were chosen as round values, not tuned, so a tuned cut could do slightly better."])

INTRO["06_shap_and_stability"] = intro(
    "06 SHAP and Stability",
    "This notebook asks the best model why it gives each rating, and checks whether the main reasons are the same in 2025 and 2026 (H3).",
    ["Find the most important reasons behind the predicted rating.", "Test H3, whether the top five reasons recur in both years."],
    ["Load the tools", "Pick the best model", "Explain each year and test H3", "Chart the top reasons"],
    "Objective 5, RQ3 and H3. Agreement between model types is in notebook 06b.")
C["06_shap_and_stability"] = [
    SETUP,
    st(2, "Pick the best model",
       "This step picks the model that made the smallest errors with both sources in notebook 05.",
       "Lowest mean combined RMSE from `cv_results.csv`, chosen automatically. Correlated features are grouped "
       "(|Spearman| above 0.7) so their importance is not split."),
    st(3, "Explain each year and test H3",
       "The model is trained on each year separately and asked how much each detail moved its guesses. The step then checks "
       "whether at least three of the top five reasons are the same in both years.",
       "SHAP values (Lundberg and Lee, 2017) on 2,000 listings per year, grouped by correlation. Importance is the mean "
       "absolute SHAP value, which shows how much a feature moves predictions, not whether up or down. The top five "
       "overlap rule was fixed in the proposal."),
    st(4, "Chart the top reasons",
       "A chart of the ten details that matter most in September 2026.",
       "Horizontal bars of mean absolute SHAP value, in rating points."),
]
RESULTS["06_shap_and_stability"] = {
    0: SETUP_FOUND,
    1: found("The best combined model from notebook 05 is Random Forest, so it is the one explained here.",
             "Lowest mean combined RMSE, 0.1810 against 0.1813 for XGBoost, chosen automatically from `cv_results.csv`. The two "
             "are almost tied, so notebook 06b checks that the other models agree."),
    2: found("The same five reasons lead in both years, in the same order. These are how happy the reviews sound, being "
             "a superhost, how many listings the host runs, how often guests were unhappy, and the number of amenities. "
             "H3 is supported.",
             "Top five overlap 5 of 5, against 3 needed. Across all 28 groups the rankings agree with a Spearman "
             "correlation of 0.97. Superhost status partly depends on past ratings, which notebook 07b tests.",
             "Advice built on these reasons held through a year and a change in the rules."),
    3: found("Review tone matters most, then superhost status and the host's number of listings. Location, price, size "
             "and host experience have smaller effects.",
             "Sentiment features account for about 37% of total importance in 2026, and the top five for about three "
             "quarters.",
             "Hosts should focus on the guest experience and how professional their hosting looks."),
}
OUTRO["06_shap_and_stability"] = summary(
    ["Picked the best model, Random Forest with both sources.", "Explained it separately for each year with grouped SHAP values.",
     "Tested H3 with the top five overlap rule."],
    ["H3 supported, top five identical in both years, rankings agree at 0.97.",
     "Review tone, superhost status and the host's number of listings lead."],
    [("Find the main reasons", "Yes", "Grouped SHAP ranking per year"),
     ("Test H3", "Yes, supported", "Overlap 5 of 5")],
    ["SHAP shows how much a detail matters, not whether it raises or lowers the rating.",
     "Three months after the rules is early, so stability now does not prove the rules have no effect.",
     "Explaining a large Random Forest is slow, which is why notebook 06b was split off."])

# ══ 06b ══
INTRO["06b_model_agreement"] = intro(
    "06b Model Agreement",
    "This notebook checks whether all three models agree on what matters most, so the answer does not depend on one model's habits.",
    ["Explain Ridge, Random Forest and XGBoost the same way.", "Compare their top five reasons."],
    ["Load the tools", "Load the data and groups", "Set up the explanation step", "Explain Ridge and XGBoost",
     "Explain Random Forest and compare"],
    "Objective 5 and RQ3. Agreement is reported as description, not as a hypothesis test.")
C["06b_model_agreement"] = [
    SETUP,
    st(2, "Load the data and groups",
       "This step loads the same listings and the same groups of related details as notebook 06.",
       "Same modelling table and correlation groups, so rankings are comparable."),
    st(3, "Set up the explanation step",
       "One recipe tunes, trains and explains a model, and saves its answer straight away.",
       "Tuning uses grouped folds. Each ranking, and each block of 250 SHAP rows, is saved, so an interrupted run "
       "resumes with identical results."),
    st(4, "Explain Ridge and XGBoost",
       "The two quicker models are explained first.",
       "Ridge uses a linear explainer and XGBoost a tree explainer with shallow trees."),
    st(5, "Explain Random Forest and compare",
       "The slowest model is explained, then the step counts how many of the top five reasons each pair of models shares.",
       "Top five overlap for every pair of models, saved to `model_agreement.csv`."),
]
RESULTS["06b_model_agreement"] = {
    0: SETUP_FOUND,
    1: found("The best combined model is Random Forest, the same as in notebook 06, and the same groups of related details are used.",
             "Same modelling table and correlation groups as notebook 06, so the three rankings can be compared directly."),
    2: found("Nothing is printed here. The recipe is only defined, and it runs in the next two steps.",
             "The function tunes with grouped folds, explains 250 rows at a time and saves each block, so a stopped run resumes."),
    3: found("The rankings for Ridge and XGBoost were saved by an earlier run, so they are read back instead of recomputed. This "
             "saves time and gives identical numbers.",
             "Cached files `shap_full_ridge.csv` and `shap_full_xgboost.csv` in `results/tables/cache`. Delete them to recompute."),
    4: found(
    "All three models put review tone first and superhost status second, and all three have amenities in their top five. "
    "The models disagree about hosts with many listings. The tree models rank this third, Ridge ranks it ninth.",
    "Pairwise top five overlap of 3 or 4. Rankings correlate at 0.80 to 0.92. Ridge only fits straight line effects, so "
    "the effect of the host's number of listings may not be a simple rise or fall.",
    "Review tone, superhost status and amenities are safe to act on. Advice about large operators needs more care.")}
OUTRO["06b_model_agreement"] = summary(
    ["Tuned, trained and explained all three models on all 15,820 rows.", "Compared their top five reasons."],
    ["Review tone and superhost status lead for every model.", "Pairwise overlap 3 or 4 of 5, rank correlation 0.80 to 0.92."],
    [("Compare the three models", "Yes", "Overlap 3 to 4, correlation 0.80 to 0.92")],
    ["Ridge cannot capture curved effects, which explains part of the disagreement.",
     "The run had to be saved in blocks to finish within time limits on a two core machine."])

# ══ 07 ══
INTRO["07_robustness"] = intro(
    "07 Robustness",
    "This notebook checks that the main results still hold when a different question is asked.",
    ["Test H1 and H2 as a yes or no question, above or below the middle rating.",
     "Check whether listing details can predict how happy the reviews sound."],
    ["Load the tools", "Split the data", "Above or below the middle rating", "Predict review tone from listing details"],
    "Objective 6. More checks are in notebook 07b.")
C["07_robustness"] = [
    SETUP,
    st(2, "Split the data",
       "The listings are split the same fair way as before, once instead of three times to save time.",
       "Grouped five fold split with one repeat. Each configuration saves its results so a stopped run resumes."),
    st(3, "Above or below the middle rating",
       "Instead of guessing the exact stars, the models answer a yes or no question. Is this listing above the middle rating?",
       "Median split taken from each training fold. Accuracy, F1 and ROC AUC, with the class share reported. ROC AUC is "
       "the chance a randomly chosen higher rated listing is ranked above a lower rated one."),
    st(4, "Predict review tone from listing details",
       "This step checks whether listing details alone can predict how happy the reviews will sound.",
       "Mean review sentiment as a second target, attributes only (Du et al., 2024)."),
]
RESULTS["07_robustness"] = {
    0: SETUP_FOUND,
    1: found("The listings are split into five grouped folds. Nothing is printed, as the folds are built the same way as those "
             "checked in notebook 05 Step 2.",
             "One repeat (`ROBUST_REPEATS` = 1) keeps run time practical. Each check is compared with the matching folds."),
    2: found("The yes and no groups are about equal, so no balancing tricks are needed. Listing details get the answer "
             "right about three times in four, and adding reviews raises this to 77%. Guessing the bigger group gets 51%.",
             "High class share 46% to 52% per fold. Accuracy 74% (attributes), 71% (sentiment), 77% (combined). ROC AUC "
             "0.81 to 0.85. H1 accuracy gains 20 to 23 points and H2 ROC AUC gains 0.04 to 0.07, all p < 0.001.",
             "A platform could flag listings likely to fall below the typical rating and be right about three times in four."),
    3: found("Listing details predict review tone a little better than guessing, but explain less than a quarter of it. "
             "Most of what guests write comes from the stay itself.",
             "RMSE falls from 0.126 to 0.111, significant for all models (p < 0.001), R squared about 0.23.",
             "This is why reviews add so much in H2. Hosts cannot predict reactions from their listing details alone."),
}
OUTRO["07_robustness"] = summary(
    ["Repeated the H1 and H2 comparison as a classification task.", "Predicted review tone from listing details."],
    ["H1 and H2 hold as classification, 77% accuracy and ROC AUC 0.85 with both sources.",
     "Listing details explain about 23% of review tone."],
    [("Check results with a yes or no target", "Yes", "All tests p < 0.001"),
     ("Check the second target", "Yes", "Significant gain, R squared 0.23")],
    ["One repeat instead of three, to keep run time manageable.",
     "Running two notebooks at once on two cores slowed both badly, so notebooks were run one at a time."])

# ══ 07b ══
INTRO["07b_robustness_checks"] = intro(
    "07b Robustness Checks",
    "This notebook checks that the main results do not depend on superhost status, on listings with very few reviews, or on the small "
    "number of weak listings.",
    ["Remove superhost status and retest H1 and H2.", "Retest H2 on listings with ten or more English reviews.",
     "Give weak listings more weight and see what changes."],
    ["Load the tools", "Split the data", "Without superhost status", "Listings with ten or more reviews", "Give weak listings more weight"],
    "Objective 6.")
C["07b_robustness_checks"] = [
    SETUP,
    st(2, "Split the data",
       "Same fair split as notebook 07.",
       "Grouped five fold split with one repeat, identical to the first repeat of notebook 05, so results can be paired."),
    st(3, "Without superhost status",
       "Superhost status partly depends on a host's past ratings, so it may give part of the answer away. It is removed "
       "and test again.",
       "Refit of attributes and combined models without `host_is_superhost_bin` (Gunter, 2018), with H1 and H2 retested "
       "against the same folds of notebook 05."),
    st(4, "Listings with ten or more reviews",
       "An average of three reviews can be shaky. The test is repeated using only listings with ten or more English reviews.",
       "9,669 rows. H2 retested with the corrected resampled t test."),
    st(5, "Give weak listings more weight",
       "Weak listings are rare, so the models mostly learn from strong ones. The models are told to pay as much attention "
       "to weak listings as to strong ones and see what happens.",
       "Sample weights give each rating band equal total weight, computed from the training fold only. Weighting was "
       "chosen over oversampling such as SMOTE, which invents or copies rows."),
]
RESULTS["07b_robustness_checks"] = {
    0: SETUP_FOUND,
    1: found("The listings are split into five grouped folds. Nothing is printed, as the folds are built the same way as those "
             "checked in notebook 05 Step 2.",
             "One repeat (`ROBUST_REPEATS` = 1), compared with the matching folds of the main run in notebook 05."),
    2: found("Removing superhost status makes the guesses only slightly worse, and both hypotheses still hold.",
             "Best attributes RMSE 0.206 to 0.211, best combined 0.180 to 0.185. H1 gains 0.018 to 0.040, H2 gains 0.026 "
             "to 0.042, all p < 0.001.",
             "The findings apply to all hosts, including new hosts without the badge."),
    3: found("With more reviews behind each listing, all models get more accurate, and reviews still add value.",
             "Best combined RMSE 0.114 against 0.132 for attributes. H2 gains 0.016 to 0.026, p of 0.0015 or below."),
    4: found("Giving weak listings more weight makes the guesses for weak listings better, but the guesses for strong "
             "listings get worse. For the tree models the overall cost is small.",
             "MAE below 4.5 falls from 0.289 to 0.255 (Random Forest), 0.291 to 0.261 (XGBoost) and 0.303 to 0.237 (Ridge), "
             "all significant. Overall RMSE rises 0.180 to 0.184 (Random Forest, not significant), 0.181 to 0.185 "
             "(XGBoost) and 0.185 to 0.202 (Ridge).",
             "A platform hunting for weak listings should use the weighted model. A host wanting an overall estimate should not."),
}
OUTRO["07b_robustness_checks"] = summary(
    ["Retested H1 and H2 without superhost status.", "Retested H2 on listings with ten or more English reviews.",
     "Tested rating band weights."],
    ["Both hypotheses hold without superhost status.", "H2 holds with ten or more reviews.",
     "Weighting improves weak listing guesses at a small overall cost for tree models."],
    [("Superhost check", "Yes", "H1 and H2 p < 0.001"), ("Ten review recheck", "Yes", "H2 p of 0.0015 or below"),
     ("Band weighting", "Yes", "Error below 4.5 down by 0.03 to 0.07")],
    ["Weighting moves errors from weak listings to strong ones rather than removing them.",
     "Each check used one repeat to keep run time manageable."])

# ══ 08 ══
INTRO["08_artefact"] = intro(
    "08 Artefact",
    "This notebook builds the final tool. A user gives it a listing's details and reviews, and it predicts the star rating and explains why.",
    ["Build the final model from the evidence.", "Test it on listings it has never seen.", "Test that it refuses bad inputs."],
    ["Load the tools", "Choose the model", "Hold back unseen listings and train", "Try one prediction",
     "Measure accuracy on unseen listings", "Run the tests"],
    "The testable artefact (Proposal 4).")
C["08_artefact"] = [
    SETUP,
    st(2, "Choose the model",
       "This step picks the model with the smallest errors, and include review details only because notebook 05 showed they help.",
       "Lowest combined RMSE, and the combined feature set only if H2 was significant, chosen automatically."),
    st(3, "Hold back unseen listings and train",
       "2% of listings are hidden before training, so the tool can later be tested on listings it has truly never seen.",
       "The model is tuned and trained on the rest and saved with its preprocessing in one bundle, so new inputs are "
       "prepared exactly as in training."),
    st(4, "Try one prediction",
       "The tool is given one unseen listing to show what it predicts and why.",
       "`predict()` returns the rating and SHAP contributions, which add up from the average prediction to the final one."),
    st(5, "Measure accuracy on unseen listings",
       "This step checks how close the tool's guesses are for all the hidden listings.",
       "RMSE, MAE and MAE below 4.5 against always guessing the training average. Saved to `artefact_holdout.csv`."),
    st(6, "Run the tests",
       "This step runs 15 automatic checks, including feeding the tool wrong inputs to make sure it refuses them.",
       "pytest on unseen listings and invalid inputs (missing fields, text in number fields, negative prices, locations "
       "outside Malta, sentiment outside the VADER scale, wrong types)."),
]
INTRO["07c_improvement_tests"] = intro(
    "07c Improvement Tests",
    "This notebook tests practical ways to make the guesses more accurate, beyond the design fixed in the proposal. It tries "
    "bigger forests, averaging the two tree models, extra measures of review tone, and counting specific complaints inside "
    "the reviews. The main results and hypothesis verdicts stay as they are, and these tests show where the next gains lie.",
    ["Find which changes improve accuracy, and by how much.",
     "Check whether the gains are larger than chance with the same corrected test.",
     "Explain what the best improvement means for hosts."],
    ["Load the tools", "Prepare the data and fixed settings", "Build extra sentiment measures", "Count complaint themes in reviews",
     "Run every variant", "Compare the variants", "Chart the variants", "Look at cleanliness complaints"],
    "Extension of Objective 4 and RQ2, discussed in the Results chapter and as future work.")
C["07c_improvement_tests"] = [
    SETUP,
    st(2, "Prepare the data and fixed settings",
       "The same listings and the same 15 tests as notebook 05 are used, so every result here can be compared with the main run.",
       "Random Forest and XGBoost use the typical settings the nested search chose in notebook 05 Step 7, fixed rather than "
       "retuned, so a difference between variants comes from the change being tested and not from tuning luck."),
    st(3, "Build extra sentiment measures",
       "The main study uses the average, the spread and the unhappy share of review tone. Here four more are tried, the tone of "
       "the ten most recent reviews, the single worst review, the share of happy reviews, and whether tone is getting better or worse.",
       "Computed per listing and snapshot from each snapshot's own English review scores. `sent_trend` is the recent ten "
       "mean minus the overall mean."),
    st(4, "Count complaint themes in reviews",
       "VADER gives each review one overall mood score. A review can sound happy overall but still mention a dirty bathroom or "
       "street noise. This step counts, for each listing, the share of English reviews that mention four common complaints, "
       "dirt, noise, broken things and host problems.",
       "Keyword patterns fixed before testing, on cleaned lower case text, matched with word boundaries. The text is used only "
       "to count mentions and is deleted straight after, in line with the ethics approval. Host problems include Airbnb's "
       "automated notice when a host cancels a booking."),
    st(5, "Run every variant",
       "Each variant is trained and tested on the same 15 tests. Results are saved as they finish, so a stopped run resumes.",
       "Out of fold predictions per variant. The averages of Random Forest and XGBoost are built from the saved predictions, "
       "so they need no extra training."),
    st(6, "Compare the variants",
       "This step lists every variant from most to least accurate and checks whether each gain is bigger than chance.",
       "Mean RMSE, R squared and MAE below 4.5 across 15 folds. Each variant is compared with the main settings of the same model "
       "(averages against Random Forest) using the corrected resampled t test."),
    st(7, "Chart the variants",
       "One picture of all the variants, with the complaint theme variants in gold.",
       "Horizontal bar chart of mean RMSE, labelled with R squared."),
    st(8, "Look at cleanliness complaints",
       "This step shows what a single cleanliness complaint is linked with, and where the complaint counts help the guesses most.",
       "Median rating and share below 4.5 for listings with and without a cleanliness mention, and MAE by rating band for "
       "XGBoost with and without the complaint themes, averaged over the three repeats."),
]

RESULTS["07c_improvement_tests"] = {
    0: SETUP_FOUND,
    1: found("The same 15,820 rows, the same 15 tests and the same 33 details as the main run are used.",
             "Random Forest 200 trees, depth 24, sqrt features. XGBoost 500 trees, learning rate 0.02, depth 5, the typical "
             "choices from notebook 05 Step 7."),
    2: found("The new tone measures look much like the existing average. The recent reviews and the overall average are almost "
             "the same for most listings (the typical trend is 0.00), so they add little new information.",
             "Median `sent_trend` 0.000, interquartile range minus 0.011 to 0.001. Median share of positive reviews 1.00."),
    3: found("Complaints are rare in single reviews but common across a listing's history. Only 2% of English reviews mention "
             "dirt, yet a third of listings have at least one such review. Cleanliness and broken things are linked most "
             "strongly with lower ratings, and their link with the overall mood score is weaker, so they carry new information.",
             "Spearman with the rating minus 0.35 (clean), minus 0.31 (broken), minus 0.17 (noise), minus 0.16 (host). With "
             "sentiment mean only minus 0.12 to minus 0.27, so the themes are not just restating tone.",
             "Guests who complain usually still write politely. A host who reads reviews only for their mood misses these signals."),
    4: found("All seven variants finished and were saved, so the comparison below can be rerun in seconds.",
             "Predictions from every fold are stored in `results/tables/cache`."),
    5: found("Only the complaint themes give a clear and large gain. XGBoost with the themes cuts the error from 0.182 to 0.173, "
             "and the share of differences explained rises from 0.48 to 0.52. Averaging both models with the themes does best "
             "of all, with R squared 0.53. Bigger forests and extra tone measures change almost nothing.",
             "Gains with themes 0.0082 (XGBoost) and 0.0066 (Random Forest), both p < 0.001. Averaging the main models 0.0009 "
             "(p = 0.015). 500 unlimited trees 0.0004 (p = 0.055). Extra sentiment 0.0006 (p = 0.17) and minus 0.0004 "
             "(p = 0.56). The theme gain is about as large as a third of the gain from adding sentiment in H2."),
    6: found("The gold bars, the complaint theme variants, are clearly the shortest. Every other change sits within a whisker "
             "of the main settings.",
             "Bars span RMSE 0.1725 to 0.1816."),
    7: found("Listings with at least one cleanliness complaint have a median rating of 4.71 and twice the share below 4.5 (21% "
             "against 10%). The complaint counts improve the guesses most for weak listings and for top listings.",
             "MAE below 4.5 falls from 0.290 to 0.274 and above 4.75 from 0.095 to 0.089, with no change in the middle band.",
             "Cleaning standards are the most practical lever the reviews point to, and a cleanliness mention is an early "
             "warning a host can act on within days."),
}
OUTRO["07c_improvement_tests"] = summary(
    ["Tested deeper forests, averaging the two tree models, four extra tone measures and four complaint themes from review text.",
     "Compared every variant on the same 15 grouped folds with the corrected resampled t test."],
    ["Complaint themes are the only large improvement, R squared 0.48 to 0.53 and error on weak listings down by 0.015 stars.",
     "Averaging the two models adds a small gain (0.0009), and bigger forests and extra tone measures add nothing meaningful.",
     "The model is close to the limit of what overall review mood and listing details can explain."],
    [("Find what improves accuracy", "Yes", "Complaint themes, then model averaging"),
     ("Check gains against chance", "Yes", "Corrected t test, complaint gains p < 0.001"),
     ("Explain the business meaning", "Yes", "Cleanliness complaints double the share of weak listings")],
    ["The themes use fixed keyword lists, which miss complaints worded differently and cannot read sarcasm.",
     "They were added after the proposal, so they are reported as an extension and do not change the H1 to H3 verdicts.",
     "A transformer model reading reviews by aspect, and scoring non English reviews, are the natural next steps."])

RESULTS["08_artefact"] = {
    0: SETUP_FOUND,
    2: found("The tool learned from 9,841 listings, and 201 listings (2%) were hidden before training so it can be tested on them later.",
             "Hold out by listing id with seed 42, so both snapshots of a hidden listing are hidden. Settings are tuned with "
             "grouped folds on the training listings only, then saved with the preprocessing in `models/final_model.joblib`."),
    1: found("The tool uses Random Forest with listing details and reviews.",
             "Lowest combined RMSE in notebook 05, and H2 was significant."),
    3: found("For one hidden listing the tool predicts 4.85 stars, and the real rating is 4.68. Happy reviews push the "
             "guess up by 0.08 stars, and not being a superhost pulls it down by 0.04.",
             "Starting value 4.74 (the average prediction). Amenities, location and a dishwasher add smaller amounts.",
             "A host sees what helps and what holds the listing back. Here the clearest lever is working towards superhost status."),
    4: found("On listings it had never seen, the tool is off by about a tenth of a star on a typical listing, and about a "
             "quarter of a star on weak listings, much better than guessing the average.",
             "312 rows from 201 listings. RMSE 0.159 against 0.211, MAE 0.114 against 0.164, MAE below 4.5 of 0.26 against "
             "0.43 (33 rows)."),
    5: found("All 15 checks pass. Good inputs get sensible answers, listings without reviews are scored by the fallback, and bad inputs are refused with a clear message.",
             "13 passed, covering range, unseen ids, named explanations, imputation and eight kinds of invalid input."),
}
OUTRO["08_artefact"] = summary(
    ["Chose the model from the evidence and trained it with 2% of listings held back.",
     "Showed one prediction with its explanation.", "Measured accuracy on unseen listings and ran 15 tests."],
    ["Unseen listing error 0.159 against 0.211 for the average.", "All 15 tests pass."],
    [("Build the tool from the evidence", "Yes", "Random Forest with both sources"),
     ("Test on unseen listings", "Yes", "RMSE 0.159"), ("Refuse bad inputs", "Yes", "15 of 15 tests pass")],
    ["The tool needs review history, so it cannot score brand new listings.",
     "It is less precise on weak listings (about 0.26 stars off).",
     "The saved model file is large (about 260 MB), because the Random Forest trees are fully grown."])

# ══ Research conclusions, placed at the end of the final notebook (08) ══
CONCLUSIONS = """# Research Conclusions

This section brings every notebook together and answers the research questions and hypotheses from the proposal.

**A note on "proving".** In simple words, a test can show that a result is very unlikely to be luck, but it cannot prove
a claim is true forever, so each hypothesis is called **supported** or **not supported**. **Technical note.** Each test
either rejects the null hypothesis H₀ at the 5% level or fails to reject it. Rejecting H₀ supports the claim for this
data, these models and this period only.

## RQ1. How accurately do listing attributes alone predict guest satisfaction?

**Answer.** Better than guessing the average, but only moderately. The best model cuts the error by about 18% and explains
about a third of the differences between listings.

**Technical note.** Attributes RMSE 0.206 (Random Forest) against 0.252 for the mean baseline, R squared 0.33 (notebook 05).

**H1. Listing attributes predict ratings more accurately than a model that always predicts the average.**
**Supported** for all three models, gains of 0.029 to 0.046 RMSE, all p < 0.001.

## RQ2. How accurately does review sentiment alone predict it, and does combining both improve on either?

**Answer.** Reviews alone do a little better than listing details alone. Using both does best of all, cutting the error by
about 28% and explaining about half of the differences between listings. Combining beats each one on its own.

**Technical note.** Sentiment RMSE about 0.198 (R squared 0.38), combined 0.181 (R squared 0.48) (notebook 05).

**H2. Adding review sentiment to listing attributes predicts ratings more accurately than attributes alone.**
**Supported** for all three models. Combined beats attributes by 0.025 to 0.037 and sentiment by 0.012 to 0.017, all
p < 0.001.

## RQ3. Which features matter most, and do they stay stable between the 2025 and 2026 snapshots?

**Answer.** The five details that matter most are how happy the reviews sound, being a superhost, how many listings the host
runs, how often guests were unhappy, and the number of amenities. They are exactly the same five, in the same order, in
both years, and all three models agree on the top two.

**Technical note.** Grouped SHAP top five overlap 5 of 5, rank agreement 0.97 across all 28 groups (notebook 06). Between
models the top five overlap by 3 or 4, and the host's number of listings ranks third for the tree models but ninth for
Ridge, so that driver is stated with more caution (notebook 06b).

**H3. At least three of the five most important features are the same in both snapshots.**
**Supported**, 5 of 5 shared.

## Do the answers hold up?

**In simple words.** Yes. The answers stay the same when the question is asked in different ways.

**Technical note.** All 15 robustness tests are significant at 5%, as a classification task, without superhost status
and with ten or more reviews (notebooks 07 and 07b). Giving weak listings more weight lowers their error at a small cost
overall, a trade off rather than a contradiction. On 201 unseen listings the artefact's RMSE is 0.159 against 0.211 for the
average (this notebook), matching the cross validated results.

## Summary of verdicts

| Claim | Verdict | Key evidence |
|---|---|---|
| RQ1 | Answered | Attributes cut error by about 18%, R squared 0.33 |
| H1 | **Supported** | All 3 models, p < 0.001, holds in every robustness check |
| RQ2 | Answered | Sentiment alone R squared 0.38, both together 0.48 |
| H2 | **Supported** | All 3 models beat attributes and sentiment alone, p < 0.001 |
| RQ3 | Answered | Review tone, superhost status, host's number of listings, negative reviews, amenities |
| H3 | **Supported** | Same top 5 in both years, rank agreement 0.97 |

**In simple words.** The results back up all three claims. Listing details help predict the stars, reviews help even more,
and the main reasons stayed the same across the year the new rules began.

## What the study can claim

* Listing details and review tone together predict Malta Airbnb ratings much better than guessing, for established
  listings with English reviews.
* What guests write adds information that listing details miss.
* The main drivers were stable between September 2025 and September 2026.

## What the study cannot claim

* **It does not show cause and effect.** It shows which details go with higher ratings, not that changing them will raise
  a rating. Superhosts are rated higher partly because the badge is earned through high ratings.
* **Part of the H2 gain is built in.** Reviews and ratings come from the same guests, so they are expected to agree.
* **It does not show the 2026 rules had no effect.** Three months is early, and stable drivers are not the same as no
  change in the market.
* **It does not cover every listing.** Newer and weaker listings with fewer than three English reviews are under
  represented, and four in ten reviews are not in English.
* **It is not precise for weak listings.** Errors of about a quarter to a third of a star remain below 4.5.

## Objectives check for the whole study

| Objective | Achieved? | Evidence |
|---|---|---|
| Prepare and check the data (Objective 2) | Yes | Notebooks 01, 02 and 04 |
| Score review sentiment (Objective 3) | Yes | Notebook 03, 281,089 English reviews scored |
| Compare models and feature sets (Objective 4) | Yes | Notebook 05, H1 and H2 supported |
| Explain predictions and test stability (Objective 5) | Yes | Notebooks 06 and 06b, H3 supported |
| Test robustness (Objective 6) | Yes | Notebooks 07 and 07b, all 15 tests significant |
| Build and test the artefact | Yes | This notebook, 15 of 15 tests pass |

## Limitations and challenges for the whole study

* Five host fields, such as response speed, were blank in the 2026 export and could not be studied.
* Filling missing 2026 prices with a typical value adds a small bias, since those listings rate slightly lower.
* The 2026 price comes from a stay quote and is about a third higher for the same listings. Measuring price within each year made no difference to the errors (notebook 04).
* Ridge uses untransformed features as fixed in the proposal. A log transform would cut its error by up to 0.005 stars, without changing the H2 answer (notebook 04).
* The full run is heavy for a two core laptop, so long steps save their progress and notebooks are run one at a time.
* Results describe one market, one season and two snapshots, so they should be retested as more snapshots appear."""

OUTRO["08_artefact"] = OUTRO["08_artefact"] + "\n\n---\n\n" + CONCLUSIONS
