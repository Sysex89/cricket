# ledger

Reads bank entries from CSV files and reports on them.

    python3 -m ledger report FILE MONTH    total and categories for a month (2026-03)
    python3 -m ledger export FILE          cents per day, as JSON

How the numbers work:

- Amounts are euros with two decimals. They are kept as whole cents and no
  cent may be lost.
- Every timestamp carries its UTC offset. Months and days are always UTC, in
  every report and export.
- The bank corrects an entry by sending a later line with the same id. The
  last line counts.

Run the tests with `python3 -m unittest`.
