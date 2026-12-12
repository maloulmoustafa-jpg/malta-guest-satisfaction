Outputs of notebooks 01 to 04, supplied so that notebooks 03b, 04 to 09 (except 07c and 07d) and the
tests run without downloading anything. They hold listing features and review scores, with no host
names, reviewer names or review text. Listing and host identifiers, listing coordinates and the other
listing columns are those published openly by Inside Airbnb (CC BY 4.0, https://insideairbnb.com/get-the-data/).
Rerunning notebooks 01 to 03, 07c or 07d needs the raw Inside Airbnb files in data/raw (see the README).

Files
  listings_raw.parquet      Both snapshots' listing files joined (86 columns), written by notebook 01.
  listings_clean.parquet    Cleaned listing attributes (40 columns), written by notebook 02.
  review_scores.parquet     One row per review: listing id, language, VADER compound score (no text), notebook 03.
  listing_sentiment.parquet One row per listing and snapshot: review counts and sentiment summaries, notebook 03.
  modelling_table.parquet   The table the models are trained on (47 columns), written by notebook 04.

samples/ holds the first 50 rows of each file as CSV, for quick viewing only. Open the full files with
  import pandas as pd; df = pd.read_parquet("data/processed/modelling_table.parquet")
