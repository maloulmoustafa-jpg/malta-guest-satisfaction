"""'What was found' text for notebooks 03b, 07d and 07e, written after the full run."""

FINDINGS = {
# ── 07d ──────────────────────────────────────────────────────
"setup": """**What was found.** The tools loaded and `FAST_MODE` is False, so every number below comes from the full data.""",

"cutoff": """**What was found.** The 2025 snapshot holds reviews up to 26 September 2025 and the 2026 snapshot holds reviews up to 23 September 2026. Between the two cut off dates 104,634 new reviews were written. Every 2025 feature and rating therefore describes the market on or before 26 September 2025, and every 2026 rating includes reviews up to 23 September 2026.

**Technical note.** The config date for 2026 (21 September) is the first day of a scrape that ran from 21 to 24 September, which is why the latest review is two days later. The earliest review in both files is from July 2011, which confirms that ratings and review files are cumulative.

**What this means for the business.** A rating on Airbnb is a running total over many years, not a score for the last few months.""",

"oot": """**What was found.** A model trained only on 2025 still works on 2026. Random Forest with combined features scores RMSE 0.169 on all 2026 listings, slightly better than the 0.181 of the main run, but that figure is flattered by returning listings whose rating barely moved (RMSE 0.122). On the 2,626 **new listings**, which the model never saw, RMSE rises to 0.242 against 0.314 for the mean baseline, an R squared of 0.40. New listings are harder for every method, the baseline included, because they have fewer reviews (median 11 against 40) and their ratings vary more (standard deviation 0.31 against 0.22).

**Technical note.** The gain over the baseline on new listings is 23% of RMSE, against 28% in the main run, so most of the advantage carries forward a year. The returning listing result should not be read as forecasting skill, as the model has seen the same listing in training with a rating built from mostly the same reviews.

**What this means for the business.** A model built on one year can score listings that appear the next year, with an error of about a quarter of a star for brand new listings.""",

"oot_tests": """**What was found.** Combining still wins out of time. For all three models and both test groups, combined features beat attributes alone by 0.027 to 0.046 stars and beat sentiment alone by 0.012 to 0.026 stars, and every gain survives Holm's correction (adjusted p 0.006). H2 therefore holds when the model is trained a year earlier.

**Technical note.** The p value floor of 0.001 comes from 1,000 bootstrap resamples, none of which showed a gain of zero or below. Every 95% interval for the gain lies above zero.""",

"panel": """**What was found.** 5,778 listings from 2,511 hosts appear in both modelled snapshots. The typical listing gained 9 reviews in the year, and 27% kept exactly the same rating. The 2025 and 2026 ratings correlate at 0.91, and the one year change has a standard deviation of only 0.094 stars, less than half the spread of the ratings themselves (0.218).

**What this means for the business.** Ratings are sticky. A listing's rating next year is mostly its rating this year.""",

"prospective": """**What was found.** Without the 2025 rating, the forward models behave much like the main study. Combined features predict the 2026 rating with RMSE 0.157 to 0.166 and R squared 0.42 to 0.48, close to the contemporaneous result. But simply carrying the 2025 rating forward gives RMSE 0.095, far better than any model without the lag. Adding the 2025 rating to the combined features gives the best result, RMSE 0.087 for XGBoost, a skill of 0.15 over carrying forward. Sentiment adds nothing once the 2025 rating is known (lag plus sentiment 0.0946 against carry forward 0.0945), while attributes add almost all of the gain (lag plus attributes 0.0882).

**Technical note.** Carrying forward has the lowest MAE (0.046 against 0.048), because it is exactly right for the 27% of listings whose rating did not move, while the models spread small corrections across every listing. RMSE, the main metric fixed in the proposal, favours the models because they avoid the larger misses. Both are reported so the trade off is visible.

**What this means for the business.** The current rating is by far the best guide to next year's rating. The listing details help a little with which ratings will drift, and the tone of past reviews tells nothing extra once the rating itself is known, because both come from the same guests.""",

"ptests": """**What was found.** Forward versions of H1 and H2 hold. Attributes beat the mean for all three models, and combined beats each single source for all three models, all with Holm adjusted p below 0.001. Against carrying the rating forward, every model with the 2025 rating is significantly better (adjusted p 0.009 or below), and lag plus combined beats lag only for all three models (adjusted p 0.025 to 0.050). These last gains are only 0.002 to 0.003 stars, below the practical threshold of 0.01 stars fixed in the Design chapter, so they are statistically real but too small to matter in practice.

**Technical note.** The XGBoost gain over carry forward (0.0075 stars) is also below 0.01, so no forecasting configuration clears the practical threshold against carrying the rating forward.""",

"moved": """**What was found.** For listings that gained ten or more reviews in the year, where the rating had a real chance to move, the features help more. XGBoost with the 2025 rating and combined features explains 22% of the one year change and has a skill of 0.24 over carrying forward, against 14% and 0.16 across all panel listings. Without the lag, the combined model is still worse than carrying the rating forward.

**Technical note.** Carry forward has a change R squared just below zero because it always predicts no change, while the mean change was slightly negative (minus 0.015 stars).

**What this means for the business.** For busy listings the model can flag likely drift a year ahead, but the size of that drift is small, about a tenth of a star.""",

"chart": """**What was found.** The left chart shows the same order out of time as in time, with combined lowest in every group, and higher errors for new listings for every method including the baseline. The right chart shows a clear split. Every model that knows the 2025 rating sits near or below the carry forward line, and every model without it sits far above.""",

"summary": """**What was found.** The study's core results describe **contemporaneous estimation**. They carry forward a year for new listings with somewhat larger errors, and the ranking of feature sets holds. For **prospective prediction** of a listing's own future rating, the current rating dominates, the features add a statistically significant but practically small gain, and review tone adds nothing beyond the rating. The Results chapter reports the core analysis first and this notebook as a secondary check, and the Discussion uses it to limit the claims to estimation.""",
# ── 07e ──────────────────────────────────────────────────────
"e_setup": """**What was found.** The tools loaded and `FAST_MODE` is False.""",

"rep": """**What was found.** Of 22,171 rated listing rows, 15,820 are modelled and 6,351 are left out. The two groups are alike on price (median 120 against 124 euro), guests (median 4 in both) and the snapshot year, with negligible effect sizes. The rating gap is also negligible (r 0.09). Small differences appear for locality (V 0.15), room type (V 0.11), property type (V 0.11), superhost status (V 0.23), host portfolio size (r 0.18) and amenities (r 0.28). Excluded listings more often belong to hosts with many listings, have fewer amenities and are less often run by a superhost. The only large gap is total reviews (median 25 against 2), which follows directly from the rule itself, as a listing needs reviews to have three English ones.

**Technical note.** Effect sizes are positive when the modelled group ranks higher. Every p value is below 0.001 except price and guests, which shows why effect sizes rather than p values are used for this check.

**What this means for the business.** The results describe established listings with a track record of reviews. They say less about brand new listings and about large operators' newest units, which make up much of the excluded group.""",

"rep_detail": """**What was found.** Excluded listings are more often private or shared rooms (29% against 20%). Their ratings are more spread out, with more listings below 4.5 (28% against 13%) and a median of exactly 5.00. Both patterns fit listings with very few reviews, where one or two guests decide the whole rating.""",

"loc": """**What was found.** 61% of reviews of rated listings are in English. The share ranges from 46% in Swieqi to 73% in Valletta, and the share of listings kept by the three English review rule follows it closely (correlation 0.78), from 50% of rated listings in Swieqi to 83% in Valletta and Mellieha. The English only rule therefore covers some localities better than others.

**Technical note.** The five localities with the lowest English share (Swieqi, San Gwann, Msida, San Giljan and Gzira) lie next to each other in the central urban area around St Julian's.

**What this means for the business.** Findings about guest tone are strongest for Valletta, Mellieha and Sliema and weakest for Swieqi and San Gwann, where half of guests write in other languages.""",

"by_share": """**What was found.** The model is slightly less accurate where English reviews are a minority. Mean absolute error is 0.137 stars in the lowest English share third, against 0.112 and 0.122 in the other two, and the model guesses slightly too high there (mean error plus 0.009 against minus 0.010 in the highest third). The difference is statistically clear but the effect size is negligible (epsilon squared 0.008). The lowest third also has lower ratings (4.70 against 4.78) and lower English tone (0.80 against 0.85), so part of the gap reflects harder listings rather than bias.

**Technical note.** A systematic VADER bias would show as a large mean error of one sign in the low English group. The observed bias of 0.009 stars is below the practical threshold of 0.01.""",

"core": """**What was found.** All nine core tests stay significant after Holm's correction (every adjusted p below 0.001), and every gain is above the practical threshold of 0.01 stars. The smallest gain is combined against sentiment for Ridge (0.012 stars), and the largest is attributes against the baseline for Random Forest (0.046 stars). H1 and H2 are supported on both statistical and practical grounds.

**Technical note.** The threshold of 0.01 stars is the smallest step in which ratings are recorded, and about 4% of the mean baseline error (0.252).""",

"sec": """**What was found.** All robustness checks stay significant after Holm, and every RMSE gain among them clears 0.01 stars. Among the extensions, the picture changes. The Random Forest tuning gain (0.003 stars) is no longer significant once corrected (adjusted p 0.31, raw p 0.048), and the XGBoost tuning gain (0.0086) and the complaint theme gains (0.0066 to 0.0083) are significant but below 0.01 stars. Band weighting improves errors for low rated listings for Ridge and Random Forest but not for XGBoost after correction. In the temporal tests, every forward H1 and H2 comparison clears both bars, while every gain over carrying the 2025 rating forward is significant but below 0.01 stars.

**Technical note.** 11 RMSE gains are significant but below the practical threshold. They are reported in the Results chapter as small improvements, not as findings.

**What this means for the business.** The core message, that listing details and review tone together beat either alone, is both real and large enough to matter. Fine tuning and extra features give real but very small gains.""",

"bench": """**What was found.** A first full run takes about 11.5 hours on a 2 core machine with 8 GB of memory. Four parts take most of the time, the main modelling (115 minutes), the SHAP comparison across models (about 3.5 hours), the two robustness notebooks (75 minutes each) and the host and resampling checks of notebook 07f (113 minutes). A laptop with 4 cores should finish in roughly half the time.

**Technical note.** The 4 core estimate assumes the tree models scale with cores through `n_jobs=-1`, and should be checked against the actual times on the target laptop.""",

"e_summary": """**What was found.** The modelled sample matches the excluded rated listings on price, size and rating, with small differences in location, room type, host size and superhost status. English coverage varies by locality from 46% to 73%. All nine core tests survive Holm's correction and clear the practical threshold, while 11 secondary gains are real but too small to matter. Equivalence checks show 23 of 25 small comparisons to be inside the 0.01 star margin, 10 of them also significantly better, and two are inconclusive.""",

"equiv": """**What was found.** All 25 small or non significant comparisons were tested for equivalence within plus or minus 0.01 stars. 23 are equivalent. Of these, 13 show no significant difference and 10 are also significantly better, such as the complaint themes and the forward gains over the 2025 rating, so a gain can be real yet known to be smaller than the margin. The significance verdicts use the same Holm adjusted p values as Step 6, so each comparison reads the same in both tables. Every preparation choice, Ridge tuning and the extra sentiment measures make no practical difference. Random Forest tuning, which is no longer significant after Holm's correction, is still known to be worth less than 0.01 stars. Adding review tone to the 2025 rating is equivalent to carrying the rating forward (interval minus 0.004 to 0.004 stars). Two comparisons cannot be settled, the XGBoost tuning gain and XGBoost with the 2025 rating against carrying it forward, whose intervals reach 0.010 stars. The market's mean rating moved by 0.002 stars between the two Septembers, with a 90% interval of minus 0.003 to 0.007, so the two years are equivalent within 0.01 stars. This describes the market, and says nothing about what caused it.

**Technical note.** Equivalence is shown when the whole 90% interval lies inside the margin, which equals both one sided tests passing at 5%. Where a test is not significant and the interval crosses the margin, the report says that no gain was found, not that there is none.""",
# ── 03b ──────────────────────────────────────────────────────
"f_setup": """**What was found.** The tools loaded and `FAST_MODE` is False, so every number below comes from the full data.""",

"f_hosts": """**What was found.** The 15,820 listing rows come from 10,042 listings run by 3,714 hosts. 2,316 hosts run a single listing, but 77% of listings belong to hosts with two or more, and the largest host runs 447. In the main folds, grouped by listing, 74% of test rows have another listing of the same host in training. Under host grouped folds this falls to 0%, as intended.

**What this means for the business.** Much of the Maltese market is run by multi listing hosts and management companies, so the main results mostly describe listings whose host the model has already seen.""",

"f_compare": """**What was found.** Grouping by host barely changes the combined models. Random Forest moves from RMSE 0.181 to 0.184, XGBoost from 0.182 to 0.184 and Ridge from 0.186 to 0.188. Sentiment alone does not change at all (about 0.196 to 0.198 under both schemes). Attributes alone lose the most. Random Forest rises from 0.206 to 0.220 and its R squared falls from 0.33 to 0.21, with similar rises for Ridge and XGBoost (about 0.012 stars). The baseline is unaffected.

**Technical note.** Both schemes use the same fixed settings, so the gap is due only to how listings are split. Part of what attributes explain under listing folds is therefore specific to hosts, for example the house style of a management company, which a model can learn from a host's other listings.

**What this means for the business.** For a host the model has never seen, listing details alone say noticeably less about the rating, while review tone keeps its value.""",

"f_tests": """**What was found.** Under listing folds with the fixed settings, all nine core tests pass both bars, matching the main run. Under host folds seven of nine pass. Random Forest and XGBoost pass H1 and both H2 comparisons. Ridge fails H1 (gain 0.015 stars, Holm p 0.46), as its attribute model did worse than the baseline in one host fold and varied widely across the others, and it fails combined against sentiment (gain 0.0075 stars, below the threshold and not significant). Ridge still passes combined against attributes.

**What this means for the report.** The rule fixed beforehand requires all three models to agree, so under host grouped folds H1 and H2 would not be fully supported. The verdicts are therefore stated for unseen listings, which is what the main design tests, and not for unseen hosts.""",

"f_stability": """**What was found.** Across 20 listing bootstrap resamples, the two years shared all five top groups in 13 resamples and four of five in the other 7, so the overlap never fell below the three required. Rank agreement over all 28 groups stayed between 0.96 and 0.99 (median 0.98). Review tone, superhost status, the host's number of listings and the share of unhappy reviews were in the top five of every resample in both years. Only the fifth place moved, between the number of amenities and location.

**Technical note.** Listings were drawn once for both years, which keeps the dependence between the snapshots that a chance probability would ignore. This is a description of sampling stability, not a significance test, and it uses 250 SHAP rows per snapshot against 2,000 in notebook 06.

**What this means for the business.** The four leading predictors are robust to which listings happen to be in the data. The fifth is a near tie and should not be read as a firm ranking.""",

"f_summary": """**What was found.** In the main folds 74% of test rows share a host with training rows. Grouping folds by host barely moves the combined Random Forest (RMSE 0.181 to 0.184) but cuts what attributes alone explain (R squared 0.33 to 0.21), and seven of nine core tests pass, both failures for Ridge. The results therefore hold for unseen listings and largely, but not fully, for unseen hosts. The top five predictors are stable under resampling, sharing at least four of five groups in every resample.""",

"v_design": """**What was found.** VADER calls 94% of English reviews strongly positive, 4% mildly positive, 0.8% neutral and 1.6% negative. Each sampled negative review stands for about 86 reviews and each strong positive one for about 4,300, which is why the whole set estimate in Step 5 uses weights.""",
"v_load": """**What was found.** All 200 reviews were labelled (147 positive, 46 negative, 7 neutral), and none was marked unclear or left blank. Every strongly positive review was labelled positive by the person, while VADER's neutral layer turned out to be mostly positive reviews (37 of 50).""",
"v_sample": """**What was found.** In the sample VADER agrees with the person on 70.5% of reviews (95% interval 64.0% to 76.5%), with macro F1 0.60 and Cohen's kappa 0.48, which is moderate agreement (Landis and Koch, 1977). VADER finds complaints well, catching 80% of the reviews the person called negative with a precision of 0.74, and when VADER calls a review positive it is right 97% of the time. Its main weakness is the other way round. It scores a quarter of the reviews the person called positive (37 of 147) as neutral, and 9% as negative.

**Technical note.** The sample deliberately over represents the hard layers, so these figures are a stress test rather than an estimate for all reviews. Neutral precision is only 0.14, as VADER's neutral score of 0 usually means it found no sentiment words rather than that the guest had no opinion.""",
"v_population": """**What was found.** Scaled to all 276,726 English reviews, VADER agrees with a person on an estimated 98.6% of reviews (98.2% to 99.0%), with Cohen's kappa 0.65, which is substantial agreement, and macro F1 0.66. The high accuracy mostly reflects how many reviews are plainly glowing, which is why kappa and macro F1, which correct for that, are the measures to quote.""",
"v_errors": """**What was found.** The sample and the whole set tell different stories, and the whole set is the one that matters. In the sample only 3 of the 46 reviews the person called negative (6.5%) were scored positive, while 9% of positive reviews were scored negative. But all three missed complaints came from the mildly positive layer, which stands for about 10,800 reviews. Weighted to all English reviews, VADER scores an estimated 19% of negative reviews as positive (95% interval 0% to 35%), against only 0.4% of positive reviews scored negative. Across the whole review set VADER therefore does read some polite complaints as praise, which biases listings upwards.\n\n**Technical note.** The weighted estimate rests on three reviews, so its interval is wide. A larger check focused on mildly positive reviews would narrow it.\n\n**What this means for the business.** Some unhappy reviews look positive to VADER, an estimated 19% but with a wide interval, so the share of unhappy reviews, the fourth strongest predictor, may undercount problems. Listings with politely worded complaints may look better than they are.""",
"v_second": """**What was found.** All 200 reviews were labelled by the author alone. No second rater was used, so agreement between two people cannot be reported. This is a limitation, as the difficulty of the task for people themselves is unknown.""",
"v_summary": """**What was found.** VADER shows moderate agreement with a person on a deliberately hard sample (kappa 0.48) and substantial agreement across all English reviews (kappa 0.65). Across all reviews it reads an estimated 19% of negative reviews as positive, an uncertain figure resting on three mild complaints (interval 0% to 35%), so the sentiment features likely understate unhappiness and are a noisy measure. This noise works against H2 rather than for it, since a noisier predictor adds less, so the gain from sentiment is more likely understated than inflated. Under the reporting rule fixed beforehand, the sample kappa of 0.48 counts as moderate, so the result is reported in Section 4.2 and added to the limitations table.""",
}
