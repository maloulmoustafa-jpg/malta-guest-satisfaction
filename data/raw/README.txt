RAW DATA FOLDER

This folder holds the five raw Inside Airbnb files for Malta, unchanged, as downloaded from
Inside Airbnb. They are included because Inside Airbnb keeps only about the last 12 months
online and the 2025 snapshot may no longer be downloadable there. Notebooks 01, 02, 03, 07c
and 07d read them. Every other notebook runs from data/processed.

Source:   Inside Airbnb, Malta, https://insideairbnb.com/get-the-data/
Licence:  Creative Commons Attribution 4.0 International (CC BY 4.0),
          https://creativecommons.org/licenses/by/4.0/
Credit:   Data from Inside Airbnb (https://insideairbnb.com), Malta, snapshots of
          26 September 2025 and 21 September 2026.
Changes:  None. The summary file listings.csv was only renamed to listings_summary.csv.

The files contain host and reviewer names and review text as published by Inside Airbnb.
This project never loads reviewer names, drops host names and profile links on reading,
and reports results only at market level.

Files, five in total

  Folder      Snapshot             File                      Notes
  2025-09     26 September 2025    listings.csv.gz           detailed listings
  2025-09     26 September 2025    reviews.csv.gz            detailed reviews
  2026-09     21 September 2026    listings.csv.gz           detailed listings
  2026-09     21 September 2026    reviews.csv.gz            detailed reviews
  2026-09     21 September 2026    listings_summary.csv      the summary file listings.csv,
                                                             renamed. Supplies the 67
                                                             locality names.

Keep the .gz files compressed, as the code reads them directly.
