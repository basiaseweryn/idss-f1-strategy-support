# Data cleaning

This folder keeps each cleaning step small and separate.

## Scripts

- `missing_values.py`: removes rows where required result fields (`position`, `grid`) are empty or null-like.
- `dnf.py`: keeps only finishers (`Finished` and `+N Lap` statuses), removing DNFs and other non-finish statuses.
- `run_cleaning.py`: applies both steps in order on every race file from `dataset/raw/<year>/` and writes cleaned files to `dataset/<year>/`.
- `quality_report.py`: checks coverage, cleaning results, duplicates, pit records and weather; it reports possible issues without changing race data. Run `python -m data_cleaning.quality_report --start-year 2011 --end-year 2025` from the project root. See the main README for how to interpret the output.
