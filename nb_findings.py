"""Findings and end summaries for notebooks 00 to 04, written from the outputs of the full run on
September 2025 and September 2026. Each finding has a plain sentence first and a technical note second.
If the data or code change, rerun the notebooks and update these texts."""


def f(simple, tech):
    return f"**What was found.** {simple}\n\n**Technical note.** {tech}"


def summary(done, results, objectives, limits):
    d = "\n".join(f"* {x}" for x in done)
    r = "\n".join(f"* {x}" for x in results)
    o = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in objectives)
    l = "\n".join(f"* {x}" for x in limits)
    return (f"### What was done\n\n{d}\n\n### Results\n\n{r}\n\n### Objectives check\n\n"
            f"| Objective | Achieved? | Evidence |\n|---|---|---|\n{o}\n\n### Limitations and challenges\n\n{l}")


F = {
# ══ 01 IDA ══
"column_types": f("The 86 columns fall into ten kinds. 30 are whole number counts, 15 are continuous numbers, 7 are categories "
                  "without an order, 5 are yes or no answers, and only one, host response time, has a natural order, which "
                  "is empty in 2026. Four numbers arrive as text, such as price, and must be converted. Only 17 columns feed "
                  "the models. The rest are excluded for a stated reason, such as being recorded after stays (14), being the "
                  "category scores given with the rating (6), or being empty (12).",
                  "Types are set by explicit rules, and count against continuous is decided by whether every value is whole. "
                  "The 17 source columns become 33 combined features after parsing, amenity flags and sentiment. "
                  "`hosts_time_as_user_*` is 48.7% missing because it exists only in 2026, where it replaces `host_since`. "
                  "Full table in `ida_column_types.csv`."),
"imputation_choice": f("Only five of the model details have gaps, and they are small, at most 4.2% for price. Price, beds and "
                       "bedrooms are lopsided, so filling with the mean would use a value pulled up by a few large listings, "
                       "for example 149 euro instead of the typical 120. The median is the right choice for them. For the yes "
                       "or no flags the median is simply the most common answer. Host experience is symmetric, so mean and "
                       "median agree (7.5 and 7.7 years). No category has any gaps.",
                       "Gaps in the modelling sample are price 4.2%, superhost 2.2%, beds 0.6%, and bedrooms and bathrooms "
                       "below 0.1%. Price skew 3.2 with 6.0% outliers, and its mean sits 0.25 standard deviations above the "
                       "median. Medians are learned inside each training fold, so the values used can differ slightly between folds."),
"encoding_choice": f("None of the three categories has a clear order. Property group and locality are simply names, so one hot "
                     "encoding, one yes or no column per level, is correct. Room type could be ranked by privacy, from shared "
                     "room to entire home, so it is tested both ways in the next step.",
                     "Room type has four levels, Entire home/apt (12,596), Private room (3,000), Shared room (149) and Hotel "
                     "room (75). Ordered details such as bedrooms, bathrooms and guests are already numbers, so their order "
                     "is kept without any encoding. Locality has 16 levels after grouping the rarest into Other."),
"prep_checks": f("None of the alternatives makes any real difference. Mean filling, adding columns that mark where a gap was, "
                 "and treating room type as an ordered number all give the same error to the third decimal place for both "
                 "models. The preparation choices are therefore safe, and the results do not depend on them.",
                 "Combined set, 15 grouped folds. All six comparisons have absolute gains of 0.0001 or less, with p between "
                 "0.30 and 0.996. Missing value flags do not help even for price, although missing prices were linked to "
                 "slightly lower ratings in notebook 01, as the gap is too small to matter once reviews are included."),
"c09_improve": f("Better tuning and bigger models barely help. The change that helps most is counting complaints inside "
                 "the reviews, such as dirt, noise and broken things. It lifts the share of differences explained from 0.48 "
                 "to 0.53, although the gain in typical error, under 0.01 stars, is below the practical threshold set in "
                 "notebook 07e. Guests often write a polite, positive review that still mentions a problem, and the overall mood "
                 "score misses it.",
                 "XGBoost with complaint themes RMSE 0.1733 against 0.1816 (gain 0.0082, p < 0.001), Random Forest 0.1742 "
                 "against 0.1808 (gain 0.0066, p < 0.001), the average of both 0.1725 (R squared 0.53). Averaging the main "
                 "models gains 0.0009 (p = 0.015), 500 unlimited trees 0.0004 (p = 0.055), extra sentiment measures nothing "
                 "significant. These are extensions, and the H1 to H3 verdicts rest on notebook 05. Notebook 07d adds that a listing's current rating is the best forecast of its rating a year later, so the main results describe estimation rather than forecasting."),
"c09_business": f("The tool separates weak listings well, which helps when tracking ratings. The tenth of listings with the lowest predictions contains 61% weak "
                  "listings, against 13% overall, and holds almost half (47%) of all listings rated below 4.5. The predictor "
                  "table shows large gaps. Only 2% of superhost listings are below 4.5 against 21% for other hosts, and 30% of "
                  "listings from hosts with over 100 listings are below 4.5 against 5% for single listing hosts.",
                  "Flagging every listing predicted below 4.6 flags 15.7% of listings with precision 0.51 and recall 0.61. A "
                  "cut of 4.5 gives precision 0.66 and recall 0.40, and 4.7 gives precision 0.34 and recall 0.84, so the cut "
                  "can be set by how much checking capacity a manager has. Predictor gaps are associations in the modelling "
                  "sample, not effects of changing a detail."),
"business_breakdown": """## Business breakdown

### The outcome in one paragraph
Guest ratings in Malta are high and tightly bunched, so the gap between a good and a weak listing is a fraction of a star, but
it can be predicted. Listing details explain about a third of the differences between listings, reviews about 38%, and both
together about half. Five signals lead in both 2025 and 2026, namely how guests write about their stay, superhost status, the
size of the host's portfolio, how often guests were unhappy, and the number of amenities.

### For hosts and property managers
* **Use the tool to monitor and explain, not as a forecast or a score promise.** Its typical error is about a tenth of a star. Flagging every
listing predicted below 4.6 flags about one listing in six. Half of those are truly below 4.5, and 61% of all weak listings
are caught. Checking the tenth of listings with the lowest predictions first finds almost half of all problems.
* **Fix cleanliness first.** A third of listings have at least one English review mentioning dirt or smells. Their median
rating is 4.71 with 21% below 4.5, against 4.85 and 10% for the rest. Complaint mentions predict ratings better than any
modelling change tested.
* **Treat one unhappy review as a signal.** Listings with at least one negative English review have a median of 4.67 and 26%
below 4.5, against 4.85 and 8.5% for listings with none.
* **Watch quality as portfolios grow.** Single listing hosts have a median of 4.88 and 5% below 4.5. Hosts with over 100
listings have 4.63 and 30% below 4.5.
* **Equip listings well.** The best equipped quarter of listings has a median of 4.875 and 6.5% below 4.5, against 4.75 and
17% for the least equipped quarter.
* **Superhost status reflects good service rather than causing it.** Only 2% of superhost listings are below 4.5 against 21%
for others, but the badge partly depends on past ratings, so it shows what good performance looks like.

### For platforms, agencies and investors
* Review text holds warnings that the star rating hides. Tracking complaint themes shows what guests dislike even where the average rating hides it.
* The same predictors led in both years and ratings did not change between them, so a screening rule built now should stay
valid for at least a year.
* Price ranks only seventh among the predictors, so how a listing is run matters more for its ratings than what it charges.

### For the Malta Tourism Authority
* Weak ratings are concentrated in large commercial portfolios and in the busy harbour localities, while Gozo rates highest
(notebook 02). Quality checks can be aimed at those segments instead of being spread evenly.

### What the numbers do not show
* These are associations across two snapshots, not proof of cause. Adding amenities or earning a badge will not by itself
raise a rating.
* The tool needs at least three English reviews, so it suits established listings rather than brand new ones.
* Only English reviews are scored, about 60% of all reviews, so guests writing in other languages are not heard.""",
"setup": f("The tools loaded and `FAST_MODE` is False, so every number in this notebook comes from the full data and can be reported.",
           "With `FAST_MODE` set to True, notebooks 05 to 08 would use a 3,000 listing sample for code checks only."),
"versions": f("All nine tools are recorded, so anyone rerunning the study can install the same editions and get the same numbers.",
              "Python 3.13.17, pandas 3.0.5, NumPy 2.5.3, scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1, SciPy 1.18.1, langid "
              "1.1.6 and vaderSentiment 3.3.2, saved to `environment_versions.csv` and pinned in `requirements.txt`."),
"settings": f("Eighteen rules are fixed before any results are seen, including seed 42, at least three English reviews per "
              "listing, caps of 1,000 euro and 365 nights, and five folds repeated three times. None of them is changed later.",
              "Saved to `proposal_settings.csv`. The values match Tables 3.1 to 3.4 of the Design chapter. `ROBUST_REPEATS` is "
              "1, so the robustness checks in notebooks 07 and 07b use one repeat of the five folds to keep run time practical."),
"ida_save": f("Both years are saved together as 25,826 listing rows. The review files hold 764,624 rows, of which 468,136 are "
              "different reviews, because the 2026 file repeats most 2025 reviews.",
              "`listings_raw.parquet` has 86 columns, the union of both years, with columns missing in 2025 left empty. It holds "
              "no host names, profile links or review text."),
"eda_prep": f("All 25,826 listing rows were turned into clean details and placed in one of 67 localities. 22,171 of them have "
              "a rating, and these are the listings studied in this notebook.",
              "Listings without a rating stay in the clean file for the row counts in notebook 04 but are left out of the "
              "charts and tests here."),
"s_dedup": f("Of 764,624 review rows, 296,488 were repeats from the cumulative 2026 file. Removing them leaves 468,136 reviews to "
             "score, which cuts the scoring work by almost 40%.",
             "Duplicates are removed by review id. Each snapshot's features later use only its own review file, so 2025 "
             "features never include reviews written after September 2025."),
"s_clean": f("The cleaning turns web code into normal text, as the example shows. More than a quarter of reviews (28.2%) "
             "contained line break tags, so this step matters.",
             "HTML tags are replaced by spaces and entities such as `&amp;` are decoded. Punctuation and capital letters are "
             "kept, since VADER uses both to judge how strong a feeling is."),
"s_lang": f("The checker gets English, German and the longer French sentence right. The short French phrase is wrongly labelled "
            "Walloon, a language close to French, and the one word review is marked too short to judge.",
            "langid is deterministic but less reliable on short text, which is why reviews under three words are set aside "
            "(3.8%). Mislabelled non English text matters little here, since only text labelled English is scored."),
"s_score": f("All 468,136 unique reviews already have a language and a score from the saved batches, so nothing had to be scored again.",
             "Scores are saved in batches of 20,000 in `review_scores.parquet`. A first run takes about 15 minutes on a two core "
             "laptop, and an interrupted run continues from the last saved batch."),
"s_export": f("The scores of all 281,089 English reviews are now in a file that anyone can open in Excel and check, with the date "
              "and listing of each review but none of its words.",
              "`results/review_sentiment_scores.csv` with review_id, listing_id, date, snapshots, vader_compound and label. The "
              "first rows show one listing with mostly very positive reviews, and one mildly positive review at 0.10."),
"s_join": f("15,820 listing rows have both a rating and at least three English reviews. The typical listing has 14 English "
            "reviews with a very happy average tone of 0.86, and at least half of the listings have no unhappy English review.",
            "Mean rating 4.742 (sd 0.252), mean sentiment 0.825 (sd 0.126), median negative share 0 and maximum 0.75. Sentiment "
            "is bunched near the top just like the rating, which is why rank based tests are used next."),
"rows": f("Starting from 25,826 listing rows, 22,171 have a rating and 15,820 also have at least three English reviews, from "
          "10,042 different listings. 9,669 rows have ten or more English reviews and form the recheck sample.",
          "Table 3 of the Design chapter. 2026 gives slightly more rows (8,404) than 2025 (7,416). Step 3 checks whether the "
          "dropped rows differ from those kept."),
"encode": f("The four yes or no details hold only 0 and 1, so they are ready as they are. The three category details are turned "
            "into yes or no columns by the pipeline in Step 15.",
            "Binary flags are not one hot encoded again, which avoids duplicate columns. `room_type`, `property_type_grouped` and "
            "`region_grouped` are encoded inside the pipeline, so rare levels are judged on training data only."),
"save04": f("The finished table has 15,820 rows from 10,042 listings and 33 details in the combined set, and every later "
            "notebook reads this same file.",
            "`modelling_table.parquet`. 30 attribute features (15 numeric, 12 amenity flags and 3 categories, which become 25 "
            "one hot columns) and 3 sentiment features."),
"c09_summary": f("The table puts every model and information set side by side. The best combined models cut the error by about "
                 "28% against always guessing the average and explain about 48% of the differences between listings. Reviews "
                 "alone beat listing details alone.",
                 "RMSE cut against average is 1 minus the model RMSE divided by the baseline RMSE (0.252). Notebook 05 Step 13 "
                 "shows that much higher R squared values, about 0.86, appear only when the category scores, which guests give "
                 "together with the rating, are used as inputs."),
"load": f("Both lists loaded correctly. September 2025 has 12,570 listings and September 2026 has 13,256. Both were "
          "collected in the same week of the year, so like is compared with like.",
          "76 columns in 2025 and 86 in 2026 after host names, profile links, photos and free text descriptions are dropped on reading, scraped 26 to 27 September 2025 and 22 to 24 September 2026."),
"dtypes": f("Several numbers are written as text. Prices have a dollar sign, bathrooms are written as words like "
            "\"2.5 baths\", and yes or no answers are written as \"t\" and \"f\". These are converted before use. A few host "
            "details are completely blank in 2026.",
            "Price, `bathrooms_text`, `amenities` (a list inside text) and the t or f flags are parsed in `data_prep.py`. "
            "`host_since`, `host_response_rate` and `instant_bookable` are fully empty in 2026."),
"columns": f("Nothing was removed from the 2026 file, and ten new columns were added (not counting the personal fields dropped on reading). Two of them show how long "
             "each host has been on Airbnb, which is used later.",
             "New 2026 columns include `hosts_time_as_user_years` and `hosts_time_as_user_months`, used to rebuild host "
             "tenure, and five `price_quote` columns, which Step 17 shows are the source of the 2026 price."),
"ids": f("Most listing ids are so long that a normal number format rounds them. If that happened, reviews would be "
         "attached to the wrong listings. Keeping ids as text avoids this.",
         "9,142 of 12,570 ids exceed 2^53 and 9,092 change when cast to float, for example 507665223944662446 becomes "
         "507665223944662464. A spreadsheet copy of this data would break the review to listing link."),
"dups": f("Nothing is counted twice. About seven in ten listings from 2025 are still there in 2026, about 3,500 left and "
          "about 4,200 are new.",
          "No duplicated rows or ids within a snapshot. 9,096 listings are in both (72.4% of 2025), 3,474 left and 4,160 "
          "joined. Because most listings appear twice, every split keeps all rows of a listing together (grouped folds)."),
"missing": f("53 columns have some gaps. Most gaps have a simple reason. Some host details were left blank in 2026, "
             "listings with no reviews have no review scores, and a few prices, beds and bedrooms are missing.",
             "Three causes, fields empty for every 2026 listing, review fields missing for listings without reviews "
             "(15.7% in 2025, 12.7% in 2026), and small genuine gaps such as price (8.5%, 2026 only). Personal and free text fields "
             "are dropped on reading."),
"miss_rating": f("Every listing without stars has zero reviews. So a missing rating just means nobody has reviewed it "
                 "yet. These listings are left out instead of having their stars guessed.",
                 "Missing `review_scores_rating` matches `number_of_reviews` equal to 0 exactly in both snapshots, so the "
                 "gap is structural and is not imputed."),
"gaps": f("Five host details are completely blank in 2026, so they cannot be used at all. Superhost status has a few "
          "gaps in 2025 and price has some gaps in 2026.",
          "`host_since`, `host_response_time`, `host_response_rate`, `host_acceptance_rate` and `instant_bookable` are "
          "100% missing in 2026 and excluded from every feature set. Superhost is 4.7% missing in 2025, price 8.5% in 2026."),
"tenure": f("Both ways of measuring host experience give the same answer for almost every host, so it can be kept.",
            "For the 3,320 hosts in both snapshots, tenure rebuilt from the 2026 fields matches the 2025 start date "
            "within two months for 99.9%."),
"price_missing": f("Missing prices appear in every kind of listing, not just one. Listings without a price have slightly "
                   "lower stars (4.77 against 4.81). The difference is small, so missing prices are filled with a typical "
                   "value, and this is noted as a weakness.",
                   "Missing share by room type runs from 2.9% (hotel rooms) to 8.9% (entire homes). Mann Whitney p = 0.0025. "
                   "Median imputation is fitted inside each training fold, and this is recorded as a limitation."),
"validity": f("Nothing impossible was found. Every listing is in Malta and every rating is between 1 and 5. A few "
              "prices are extreme, up to 80,000 euro a night, and three listings require stays of over a year. These "
              "are real asking values, so they are capped later rather than deleted.",
              "37 listings in 2025 and 64 in 2026 are priced above 1,000 euro. Zero bedrooms (258 and 321) are studios. "
              "Zero beds appear 206 times in 2025 but never in 2026, where 1.1% of beds are missing instead, which "
              "suggests Inside Airbnb now records unknown beds as missing."),
"cardinality": f("There are only 4 room types but about 60 property types, too many to use as they are, so they are "
                 "grouped into 5. Place names are typed freely with 367 spellings, so map coordinates are used instead.",
                 "`property_type` has 60 levels in 2025 and 64 in 2026. The free text `neighbourhood` field is empty in "
                 "2026, so localities are assigned by distance to 67 cleaned locality centres."),
"reviews": f("Every review belongs to a real listing and no review is counted twice in a file. Most 2026 reviews are "
             "copies of 2025 reviews, so each review is scored once. A typical listing has 14 reviews.",
             "350,353 reviews in 2025 and 414,271 in 2026, 296,488 in both, giving 468,136 unique reviews. 16 and 24 "
             "empty comments, no orphan reviews. The busiest listing has 776 reviews."),
"rating_shape": f("The ratings are far from a bell shape. They pile up between 4.5 and 5 with a long thin tail of low ratings, "
                  "and the shape is the same in both years. Tests that assume a bell shape, such as the ordinary t test, "
                  "would be unreliable here, so the study compares groups with tests based on ranks instead.",
                  "Skew minus 3.82 (2025) and minus 3.68 (2026), excess kurtosis about 20.5 in both, D'Agostino K² p < 0.001. The "
                  "QQ plot bends away from the line in the lower tail. Hence Mann Whitney U, Kruskal Wallis and Spearman are "
                  "used in notebooks 01 to 03, error by rating band is reported, and median based summaries are given. "
                  "Normality of the target is not required by the models themselves."),
"numeric_shape": f("Almost every number column is lopsided, with most listings small and a few very large. Price is the "
                   "most extreme, with a typical price of 124 euro but one of 80,000. Taking the log evens out price, guests, "
                   "bedrooms and beds, but not minimum stay, where most listings sit at one to three nights. Only the "
                   "amenities count is close to symmetric.",
                   "Absolute skew above 1 for eight of nine columns. Price skew 103.9 with excess kurtosis 13,473, minimum "
                   "nights 42.1, host listing count 3.7. After log(1 + x) skew falls below 0.5 for price, guests, bedrooms, "
                   "beds and reviews, to 0.85 for host listing count and 1.1 for bathrooms, and stays at 2.7 for minimum "
                   "nights. Two decisions follow, caps of 1,000 euro and 365 nights (notebook 04 Step 5), and a test of a log "
                   "transform for Ridge (notebook 04 Step 17). Trees are unaffected by skew."),
"near_constant": f("Two model inputs barely vary. About 96% of hosts have a profile photo and 98% to 99.5% have a verified "
                   "identity, so these two details can only say something about the few hosts without them. The other "
                   "flagged columns are already excluded because they are empty or hold one value.",
                   "14 columns flagged in 2025 and 23 in 2026 (single valued, fully empty or above 95% one value). "
                   "`host_identity_verified` is 99.5% one value in 2026. Both inputs are kept, since a rare value can still "
                   "carry signal and Ridge's penalty and the trees give little weight to near constant inputs, but their "
                   "SHAP importance is expected to be small."),
"price_definition": f("The price does not mean exactly the same thing in both years. In 2026 Inside Airbnb took the price "
                      "from a quote for a short stay starting within a few weeks of the scrape, mostly in late September or "
                      "October. The same listings show a 2026 price about a third higher than in 2025. Part of that may be "
                      "real price rises and part is the new way of measuring, and the data cannot separate the two.",
                      "Median 103 euro (2025) against 145 euro (2026). For 8,267 listings priced in both, the median ratio is "
                      "1.31 (middle half 1.11 to 1.61). The 2026 `price` equals `price_quote_price_per_night` for 100% of "
                      "listings with both, quotes start between 22 September 2026 and 23 September 2027, 80% in September or "
                      "October, median two nights. KS statistic 0.268. Price is therefore not comparable across snapshots. "
                      "Notebook 04 Step 18 tests price measured relative to its own year, and the limitation is recorded."),
"consistency": f("The details agree with each other. No review is dated after the data was collected, first and last "
                 "reviews are in the right order, and the review count on every listing matches the review file exactly. "
                 "A small number of listings list more bedrooms than guests or many beds, which is unusual but possible, "
                 "for example a large house let to a small group.",
                 "Zero date conflicts in either snapshot. 70 listings in 2025 show a host start date after the first review, "
                 "probably accounts that were merged or recreated, and this cannot be checked in 2026, where `host_since` is "
                 "empty. Bedrooms above guests in 86 and 58 listings, beds above twice the guests in 114 and 63. These "
                 "are kept, as they are plausible and the trees are robust to them. `number_of_reviews` matches the "
                 "review file for 100% of listings, so the review files are complete."),
"sum01": summary(
    ["Loaded both snapshots and checked their structure, data types, ids, duplicates and missing values.",
     "Classified all 86 columns by type (count, continuous, binary, nominal, ordinal, text coded number, list, date, id, empty) "
     "and by role in the study.",
     "Explained the cause of every important gap and checked whether missing prices could bias the results.",
     "Checked for impossible values, the shape and skewness of the rating and every number column, and columns that hardly vary.",
     "Checked that price means the same in both years, counted categories, and checked the review files and the "
     "consistency of dates and counts."],
    ["The data is usable. No impossible values, no duplicates, no date conflicts and every review links to a listing.",
     "The rating is strongly skewed (skew about minus 3.7, excess kurtosis about 20) and not normal, so rank based tests are used.",
     "Eight of nine number columns are heavily skewed. A log evens most of them out, which is tested for Ridge in notebook 04.",
     "The 2026 price comes from a stay quote and is about a third higher for the same listings, so price is not fully "
     "comparable across years.",
     "Missing ratings simply mean no reviews, so those listings are left out.",
     "Five host fields are blank in 2026 and are excluded. Host experience is rebuilt reliably (99.9% agreement).",
     "9,092 ids would be broken by rounding, so ids are kept as text.",
     "468,136 unique reviews are available for scoring."],
    [("Load both snapshots from the same season", "Yes", "Scraped in the same September week"),
     ("Know every feature's type and role", "Yes", "86 columns typed, 17 feed the models, every exclusion has a reason"),
     ("Find data problems", "Yes", "Text coded numbers, long ids, blank 2026 fields, extreme prices, a changed price definition"),
     ("Explain gaps and decide treatment", "Yes", "Structural, export gaps and small genuine gaps, each with an action"),
     ("Check shape, skewness and normality", "Yes", "Rating and all number columns, test choice and transforms decided"),
     ("Check consistency across fields and years", "Yes", "Dates and counts agree, price definition change found"),
     ("Check reviews link to listings", "Yes", "No orphan reviews, counts match exactly, each review scored once")],
    ["Inside Airbnb left five host fields blank in 2026, so response speed, which hosts often care about, cannot be studied.",
     "Missing 2026 prices are linked to slightly lower ratings, so filling them with a typical value is a small source of bias.",
     "The 2026 price is measured from a stay quote, so a price change between the years mixes real change with the new method.",
     "The data is collected by Inside Airbnb from public pages, so errors in Airbnb's own pages cannot be checked."]),

# ══ 02 EDA ══
"ceiling": f("Most listings are rated very highly. The middle rating is 4.81, almost one in four listings has a perfect 5, "
             "and only about one in six is below 4.5. A computer that always guesses high would look good, so "
             "every model is compared with a simple average and its errors are checked on weak listings separately.",
             "Of 22,171 rated listings, median 4.81, 23.3% exactly 5, 60.1% at 4.75 or above, 82.7% at 4.5 or above."),
"skew": f("The ratings are very lopsided. One transformation (the reflected log) would make them much more even, but the study "
          "keeps the stars as they are so results stay in stars that hosts understand.",
          "Skew is minus 3.76 for the rating, minus 6.65 for its log and minus 0.46 for log(5.01 minus rating). The "
          "rating stays untransformed because two of the three models are trees, which ignore transformations, and the "
          "reflected log reverses the scale, which makes explanations harder to read. Ridge may lose some accuracy, "
          "which is recorded as a limitation."),
"snapshot_rating": f("Guests gave the same stars in both years. The middle rating is 4.81 in 2025 and in 2026. So the "
                     "new rules did not change overall satisfaction in the first three months.",
                     "Means 4.679 and 4.686, Mann Whitney p = 0.45. Pooling both snapshots in one model is reasonable."),
"shift": f("Apart from price, the listings changed very little between the two years. Size, bedrooms, ratings and the "
           "mix of room types, property types and places are almost the same. Minimum stays got a little shorter, as "
           "many three night minimums became two nights. Price moved the most, mainly because of the new way it was "
           "measured in 2026 (notebook 01 Step 17). Pooling both years is reasonable for every detail except price, "
           "which notebook 04 tests separately.",
           "KS statistic 0.285 for price, 0.151 for minimum nights (share at three nights 28.7% to 19.0%, at two nights "
           "23.0% to 34.4%), 0.087 for host tenure, which rises as hosts age by a year, and below 0.07 for everything "
           "else, including the rating (0.015, p = 0.18). Cramér's V is 0.020 for room type, 0.017 for property group "
           "and 0.030 for locality, all negligible."),
"numeric": f("Most details look normal, but price and minimum stay have a few huge values that stretch the charts. "
             "Most listings host 2 to 6 guests, and the typical host runs 6 listings, although one runs 608.",
             "Price skew 26.2 (maximum 10,011 euro among rated listings), minimum nights skew 48.4 (maximum 1,125). "
             "Amenities count and host tenure are close to symmetric."),
"outliers": f("Many listings look unusual on paper, but most are real, like luxury villas or big rental companies. The "
              "real problems are 64 silly prices above 1,000 euro and 3 minimum stays of over a year. These are capped "
              "rather than delete the listings.",
              "The IQR rule flags 1,241 prices and 3,221 host listing counts, mostly genuine. Caps of 1,000 euro and 365 "
              "nights were fixed in the proposal. Host listing counts are left as they are."),
"spearman": f("The clearest pattern is that listings run by big operators get lower stars. Hosts with one listing "
              "average 4.80, while hosts with over 100 listings average 4.49. More amenities go with slightly higher "
              "stars. Size, price and host experience barely matter on their own.",
              "Spearman rho minus 0.28 for host listing count, 0.11 for amenities count, minus 0.10 for longitude "
              "(listings further east rate slightly lower). All links are weak, as expected with ratings bunched near 5, "
              "which is why models are needed to combine many small effects."),
"binary": f("Superhosts get clearly better ratings, 4.85 on average against 4.60. A verified identity and wifi also "
            "help, though nearly every listing has them. A dishwasher, air conditioning and a sea view help a little. "
            "Self check in goes with slightly lower ratings, maybe because it feels less personal.",
            "Rank biserial 0.34 for superhost, 0.26 for verified identity, 0.21 for wifi, minus 0.09 for self check in. "
            "Shared bathrooms and workspace show no difference. Superhost status partly depends on past ratings, so "
            "notebook 07b tests the models without it."),
"categorical": f("Where the listing is matters most among the categories. Shared rooms get lower ratings than other "
                 "room types, and houses and villas do a bit better than apartments.",
                 "Kruskal Wallis H = 681.6 for locality, 143.0 for property group, 57.4 for room type, all p < 0.001. "
                 "Shared rooms average 4.43 against about 4.69 for other types. The smallest group has 104 listings, "
                 "so group results are reliable."),
"geo": f("Busy harbour and nightlife areas get the lowest stars, with Swieqi lowest at 4.54. Quiet places like Gozo, "
         "Mellieha and the smaller villages get the highest. Guests seem to value peace and space.",
         "Lowest means Swieqi 4.54, Msida, San Giljan, Gzira, Valletta and Sliema. Highest Xaghra 4.79, Other 4.76, "
         "Mellieha 4.75, Zebbug (Gozo) 4.74. Location features are kept."),
"vif": f("Some details move together. Map position (north and east) and size (guests, bedrooms, beds) do. None move "
         "together so much that they cause problems.",
         "Highest VIF about 7.4 for latitude and longitude, 3 to 4 for guests, bedrooms and beds, below 2.5 for the "
         "rest. Correlated features are kept and explained as groups in SHAP."),
"leak": f("The small category scores follow the overall stars very closely, especially value and accuracy. They are "
          "removed so the model cannot copy the answer.",
          "Spearman correlation with the rating from 0.45 (location) to 0.78 (value)."),
"h3_preview": f("The same details matter most in both years, and none changed direction. This is an early sign that H3 "
                "will hold.",
                "Agreement between the two rankings of absolute Spearman correlations is 0.96. Host listing count, "
                "amenities and location lead in both years."),
"sum02": summary(
    ["Looked at how ratings are spread and tested a transformation.",
     "Compared ratings and every listing detail between the two years.",
     "Summarised every number column, found extreme values and decided how to treat them.",
     "Tested how every listing detail relates to the rating, with Spearman, Mann Whitney and Kruskal Wallis tests.",
     "Mapped ratings, checked details that move together and removed details that leak the answer."],
    ["Ratings are bunched near the top (median 4.81, 23.3% are a perfect 5).",
     "Ratings did not change between 2025 and 2026 (p = 0.45), and listings changed very little apart from price "
     "(KS 0.285, mainly a new measuring method) and shorter minimum stays (KS 0.151).",
     "The strongest single links are host listing count (negative), superhost status (positive) and location.",
     "Each link is weak on its own, which supports using models that combine many details.",
     "The same details lead in both years (agreement 0.96)."],
    [("Understand the rating distribution", "Yes", "Median 4.81, skew minus 3.76"),
     ("Find and decide on extreme values", "Yes", "Price capped at 1,000 euro, stays at 365 nights"),
     ("Early evidence for H1", "Yes", "Significant links for most details, all weak alone"),
     ("Remove leakage and check overlap between details", "Yes", "Six category scores removed, highest VIF 7.4"),
     ("Early look at H3", "Yes", "Agreement 0.96 between years")],
    ["These are one detail at a time checks. They do not control for other details, which the models do in notebook 05.",
     "With over 22,000 listings almost everything is statistically significant, so effect sizes matter more than p values.",
     "The rating is kept untransformed, which may cost Ridge regression a little accuracy.",
     "Price is not fully comparable between the years, which notebook 04 tests."]),

# ══ 03 Sentiment ══
"s_load": f("The two files hold 764,624 review rows, written for about 10,600 listings in 2025 and 11,600 in 2026. "
            "The typical review is 34 words long. No names or review text are shown.",
            "Columns `listing_id`, `id`, `date`, `comments` and `snapshot`, all kept as text. Reviews run from 17 July "
            "2011 to 23 September 2026."),
"s_demo": f("VADER behaves sensibly. A happy sentence scores 0.76. Adding \"not\" flips it to minus 0.31. Capitals and "
            "exclamation marks are read as stronger feeling. A mixed sentence about a dirty, noisy room scores minus 0.61, "
            "and a plain fact scores 0. In Step 5, a short French sentence was wrongly guessed as Walloon, while a longer "
            "one was correctly French, which shows why very short reviews are not scored.",
            "Compound scores 0.758, minus 0.309, 0.681, minus 0.612 and 0.000 for the five made up reviews."),
"lang": f("Six in ten reviews are in English and can be scored. French, German and Italian are the next most common. "
          "The English share is almost the same in both years, so the choice treats both years fairly.",
          "Of 468,136 unique reviews, 60.0% English, 13.3% French, 6.4% German, 5.0% Italian and 3.8% too short. English "
          "share 61.6% in 2025 and 60.5% in 2026."),
"vader": f("Almost every English review is happy. 97.6% are positive, 1.6% negative and 0.8% neutral. Like the star "
           "ratings, reviews are overwhelmingly positive, so the rare unhappy review carries a lot of information.",
           "281,089 English reviews, median compound 0.932, with 274,310 positive, 4,549 negative and 2,230 neutral."),
"listing_sent": f("Each listing now has three numbers, how happy its reviews are on average, how much they "
                  "disagree, and how often guests were unhappy. Most listings have no unhappy English review at all.",
                  "Mean compound averages 0.81 with spread 0.21. The 75th percentile of the negative share is 0. "
                  "Rated listings have a median of 14 reviews, of which 7 are English."),
"sent_test": f("Yes. Listings with happier reviews clearly have higher stars. This link is much stronger than any "
               "listing detail in notebook 02. Listings whose reviews disagree more, or include unhappy ones, get lower "
               "stars.",
               "Spearman 0.57 for mean sentiment (moderate), minus 0.49 for spread and minus 0.40 for negative share, all "
               "p < 0.001, so H₀ is rejected. Listings with more English reviews also rate a little higher (0.20), which "
               "is noted as a possible bias of English only scoring."),
"sent_groups": f("Stars climb steadily as reviews get happier, from 4.17 for the least happy group to 4.88 for the "
                 "happiest. Listings with at least one unhappy English review average 4.60, against 4.79 for those with "
                 "none. Only 29 listings are neutral or negative on average, so most of the difference is between "
                 "happy and very happy listings.",
                 "Groups below 0.5 (464 listings, mean 4.17), 0.5 to 0.7 (4.50), 0.7 to 0.8 (4.65), 0.8 to 0.9 (4.78), "
                 "0.9 and above (4.88). At listing level, 15,791 positive, 14 neutral and 15 negative."),
"sent_conclusion": "**Answer.** The hypothesis is supported. Listings with happier reviews receive higher star ratings, "
                   "and listings with even one unhappy review are rated about 0.2 stars lower.\n\n"
                   "**For hosts.** Unhappy reviews are rare, so each one is worth reading and acting on.\n\n"
                   "**For the platform.** Review tone can flag listings at risk without anyone reading every review.\n\n"
                   "**Caution.** Reviews and ratings come from the same guests, so this link is partly expected. "
                   "Notebook 05 tests whether reviews add information beyond listing details (H2).",
"sum03": summary(
    ["Loaded both review files and removed 296,488 repeated reviews.",
     "Cleaned the text, detected the language of every review and scored 281,089 English reviews with VADER.",
     "Labelled each review positive, neutral or negative and saved the scores to `results/review_sentiment_scores.csv`.",
     "Built three sentiment features per listing and tested their link with the rating."],
    ["60% of reviews are English. 97.6% of English reviews are positive.",
     "Mean review sentiment correlates with the rating at 0.57, much stronger than any listing detail.",
     "Stars rise from 4.17 to 4.88 across sentiment groups.",
     "Listings with at least one unhappy review are rated about 0.2 stars lower."],
    [("Score English reviews with VADER", "Yes", "281,089 reviews scored, each once"),
     ("Label reviews and save the scores", "Yes", "`review_sentiment_scores.csv`, without review text"),
     ("Build listing sentiment features", "Yes", "Mean, spread and negative share per listing and snapshot"),
     ("Early evidence for H2", "Yes", "Spearman 0.57, p < 0.001, H₀ rejected")],
    ["Four in ten reviews are not in English and are not scored, which affects hosts whose guests write in other languages.",
     "VADER reads overall tone, not topics, so it cannot say whether guests were unhappy about cleaning or noise.",
     "Language detection can misread very short texts, which is why reviews under three words are skipped.",
     "Reviews and ratings come from the same guests, so part of the link is built in.",
     "Scoring all reviews is slow on a laptop, so the work is saved in batches and can resume."]),

# ══ 04 Preprocessing ══
"carry": "* Listings without stars have no reviews, so they are left out (notebook 01).\n"
         "* Five host fields are blank in 2026 and are left out. Host experience is rebuilt (notebook 01).\n"
         "* Some prices and minimum stays are extreme but real (notebooks 01 and 02).\n"
         "* Ratings are bunched near 5, strongly skewed and not normal, so rank based tests are used (notebooks 01 and 02).\n"
         "* Most number details are heavily skewed, and the 2026 price is measured from a stay quote (notebook 01).\n"
         "* The small category scores copy the answer (notebook 02).\n"
         "* Location and size details move together (notebook 02).\n"
         "* Review tone is strongly linked to the rating (notebook 03).",
"sample_bias": f("This choice matters. The dropped listings have lower stars, 4.54 on average against 4.74, and "
                 "about twice as many of them are below 4.5. So the results describe established listings with "
                 "English reviews, and newer or weaker listings are under represented.",
                 "Kept 15,820 rows (13.1% below 4.5), dropped 6,351 (27.7% below 4.5), Mann Whitney p < 0.001. This is "
                 "stated as a limitation, and the artefact is presented as a tool for listings with review history."),
"removed": f("None of the answer copying scores, blank 2026 columns or after stay columns reach any model.",
             "0 of 6 category ratings, 0 of 5 empty fields and 0 of 12 post stay fields are in any feature set. The "
             "guard in `get_feature_set` also refuses the first two groups."),
"caps": f("Capping changed 48 prices and 3 minimum stays, and made prices far less lopsided. Minimum stays stay "
          "lopsided because most listings need 1 to 3 nights and a few need weeks, which is real.",
          "Price skew fell from 26.8 to 3.3, minimum nights from 48.2 to 30.0."),
"engineered": f("Hosts have about 7.5 years of experience on average. The typical listing has 39 amenities. Wifi, air "
                "conditioning and a kitchen are almost everywhere, so they tell listings apart less than a sea view, a "
                "pool or a dishwasher do. Most listings are apartments.",
                "Shared bathrooms 7.1%. Wifi 99.2%, air conditioning 95.5%, kitchen 92.1%, sea view 13.0%, pool 16.1%, "
                "dishwasher 35.7%. Apartments are 11,709 of 15,820 rows. Mean sentiment averages 0.83."),
"rare": f("After grouping, every category has at least 75 listings, so none is too rare to learn from.",
          "Smallest levels are hotel rooms (75), Other property type (87) and Pieta (249). No level is below the encoder "
          "minimum of 20."),
"missing_final": f("Only three details have gaps left, and each gap is in one year only. Price is missing for 7.9% of "
                   "2026 rows, superhost status for 4.6% of 2025 rows and beds for 1.1% of 2026 rows.",
                   "Gaps are filled with the training fold median, so test listings never influence the filled value."),
"vif_final": f("Three groups of details move together, size, map position and review tone. None move together so much "
               "that it causes problems. All are kept and explained as groups.",
               "Groups with absolute Spearman above 0.7 are guests plus bathrooms plus bedrooms plus beds, latitude plus "
               "longitude, and sentiment mean plus spread. Highest VIF 7.9 (longitude), about 5 for the sentiment pair."),
"class_balance": f("The yes and no groups are almost exactly equal, so no balancing tricks are needed.",
                   "Median 4.80, 49.8% above it (49.4% in 2025, 50.1% in 2026), 2.5% exactly on it."),
"bands": f("Only about one listing in eight is rated below 4.5, while six in ten are 4.75 or above. Weak listings are "
           "the small group that matters most.",
           "13.1% below 4.5, 25.8% from 4.5 to 4.75, 61.1% at 4.75 or above. Error is reported by band, and band "
           "weighting is tested in notebook 07b."),
"pipeline": f("No listing is in both the learning and the test part of any fold. Scaling is learned only from the "
              "learning part, which is why the test part's average is slightly off zero.",
              "Largest overlap 0 across 5 folds. 33 features become 55 columns (30 numeric, 25 one hot). Scaled price has "
              "mean 0.000 and sd 1.000 in the training fold and mean minus 0.027 in the test fold."),
"pipeline_demo": f("The recipe works as intended. Before it runs, the training listings have 895 empty boxes spread over nine "
                  "details, and afterwards none are left. Each gap is filled with the typical value from the training "
                  "listings, for example a price of 121 euro. The three category details become 25 yes or no columns, so "
                  "the models see 55 columns in total, and every number column ends up on the same scale.",
                  "Fitted on the first training fold. Median imputation for nine numeric columns (price, bedrooms, beds, "
                  "bathrooms, shared bathroom, superhost, identity, profile photo, host tenure). No category values are "
                  "missing, so the constant imputer is a safeguard for new inputs to the artefact. One hot encoding gives 4 "
                  "room types, 5 property groups and 16 localities. After scaling every numeric column has mean 0 and "
                  "standard deviation 1. The same object is refitted inside every fold of notebooks 05 to 08."),
"log_check": f("Taking the log of the lopsided details does help the straight line model a little. Its typical error "
               "falls by about 0.005 stars with listing details alone and by about 0.002 stars with reviews added. That "
               "is small next to the 0.034 to 0.037 stars that reviews add, and reviews still help just as clearly after "
               "the log, so the answer to H2 does not depend on this choice.",
               "Same 15 grouped folds, RidgeCV. Attributes RMSE 0.2227 to 0.2178 (gain 0.0049, corrected t test p < 0.001), "
               "combined 0.1856 to 0.1840 (gain 0.0017, p < 0.001). Combined beats attributes by 0.0371 untransformed and "
               "0.0338 with logs, both p < 0.001. The main comparison in notebook 05 keeps the untransformed features "
               "fixed in the proposal, so Ridge there is slightly handicapped. Ridge is the transparent baseline and not "
               "the best model, so H1 and H2 verdicts are unaffected, and this is reported as a limitation."),
"price_check": f("Measuring each price against the typical price of its own year makes no difference. The errors stay "
                 "the same for both the straight line model and XGBoost. The change in how price was measured in 2026 "
                 "therefore does not distort the pooled models, and the raw capped price is kept.",
                 "Combined set, 15 grouped folds. Ridge 0.1856 against 0.1856 (p = 0.47), XGBoost with fixed settings "
                 "0.1824 against 0.1818 (gain 0.0007, p = 0.16). Neither is significant. Price ranks seventh in SHAP in "
                 "both years (notebook 06), outside the top five tested for H3, and H3 compares rankings within each "
                 "year, so the price definition change cannot affect it."),
"sum04": summary(
    ["Chose the listings to model and checked the choice for bias.",
     "Removed answer copying, blank and after stay columns.",
     "Capped extreme values, built new features, grouped rare categories and encoded categories.",
     "Checked missing values and details that move together, and built one pipeline for imputation, scaling and one hot encoding.",
     "Chose mean or median for each gap and ordinal or one hot encoding for each category, and tested the alternatives.",
     "Prepared the targets for regression and classification and checked the balance of each.",
     "Tested a log transform for Ridge and a price measured within each year, against the main choices.",
     "Proved the test data stays separate, and saved the modelling table."],
    ["The modelling table has 15,820 rows from 10,042 listings and 33 features.",
     "The models never see leaked, blank or after stay columns.",
     "Classification classes are balanced (49.8% above the median), so no resampling is needed.",
     "Low rated listings are 13.1% of rows, which is handled by band errors and tested with band weighting.",
     "No listing appears in both training and test parts of any fold.",
     "Median imputation and one hot encoding are justified by the data, and mean imputation, missing flags or ordinal room "
     "type change the error by 0.0001 or less.",
     "A log transform improves Ridge slightly (0.005 stars with attributes) but does not change the H2 answer, and "
     "measuring price within each year makes no difference (p = 0.47 and 0.16)."],
    [("Choose listings and check for bias", "Yes, with a limitation", "Dropped listings rate lower, stated as a limitation"),
     ("Remove unusable columns", "Yes", "0 of 23 unusable columns in any feature set"),
     ("Treat outliers, build and encode features", "Yes", "48 prices capped, 33 features, 55 columns after encoding"),
     ("Prepare regression and classification targets", "Yes", "Rating untransformed, median split balanced"),
     ("Test alternative treatments", "Yes", "Log transform and price within year tested with the corrected t test"),
     ("Justify imputation and encoding", "Yes", "Median for skewed and binary details, one hot for nominal categories, alternatives make no difference"),
     ("Keep test data separate", "Yes", "Zero overlap, scaling learned from training only")],
    ["Requiring three English reviews leaves out newer and weaker listings, so results describe established listings.",
     "Filling missing prices with a typical value adds a small bias, since those listings rate slightly lower.",
     "Ridge in notebook 05 uses untransformed features as fixed in the proposal, so its errors are about 0.002 to "
     "0.005 stars higher than they could be.",
     "Amenities are found by keyword search, so unusual wording of an amenity may be missed.",
     "Locality is assigned by distance to a locality centre, so listings near a border may be placed in the next town."]),

# ══ 00 Setup ══
"sum00": summary(
    ["Set out the business problem, who it affects and why it matters.",
     "Defined the method, the measures of success and how testing is kept fair.",
     "Stated hypotheses H1 to H3 with their null and alternative forms and success criteria.",
     "Defined the target and the data files used and not used.",
     "Recorded software versions and saved every fixed rule."],
    ["The study predicts the overall rating with three models and three feature sets.",
     "All rules were fixed before modelling and saved in `proposal_settings.csv`."],
    [("Frame the business problem", "Yes", "Problem, stakeholders and impact set out"),
     ("State testable hypotheses", "Yes", "H1 to H3 with success criteria"),
     ("Make the study repeatable", "Yes", "Versions and settings saved")],
    ["The calendar file is not used, so demand and occupancy are outside the study.",
     "Results depend on the library versions recorded, and may shift slightly with newer versions."]),
}
