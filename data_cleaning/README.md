# Data cleaning

This folder keeps each cleaning step small and separate.

## Scripts

- `missing_values.py`: removes rows where required result fields (`position`, `grid`) are empty or null-like.
- `dnf.py`: keeps only finishers (`Finished` and `+N Lap` statuses), removing DNFs and other non-finish statuses.
- `run_cleaning.py`: applies both steps in order on every race file from `dataset/raw/<year>/` and writes cleaned files to `dataset/<year>/`.
