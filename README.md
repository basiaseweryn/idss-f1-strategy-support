# F1 places-gained model

Predicts how many places a Formula 1 driver gains (or loses) between the grid and the finish, using pit stops (how many and when) and race weather. Validation is walk-forward by season.

## Quick start

Use the `.venv-1` interpreter (pandas, scikit-learn and matplotlib are installed there). Run commands from the project root.

```
.venv-1/bin/python -m unittest discover -s tests                                  # tests
.venv-1/bin/python -m data_cleaning.quality_report --start-year 2011 --end-year 2025
.venv-1/bin/python -m modeling.walk_forward                                       # walk-forward results
.venv-1/bin/python -m modeling.feature_experiments                                # feature comparison
```

Or open `notebooks/pipeline_f1_data.ipynb` and run the cells in order. It covers download, cleaning, the model and the charts, with a description above each step.

The full download is slow on purpose (see "Rate limiting"). Set `START_YEAR` and `END_YEAR` in the notebook to a single season to test first.

## Project layout

| Path | Purpose |
|---|---|
| `data_downloading/download_f1.py` | Downloads results, pit stops and weather |
| `data_cleaning/missing_values.py` | Drops rows with a missing `position` or `grid` |
| `data_cleaning/dnf.py` | Keeps only finishers (`Finished` and `+N Lap`) |
| `data_cleaning/run_cleaning.py` | Runs both cleaning steps in order |
| `data_cleaning/quality_report.py` | Reports race-level coverage and cleaning checks |
| `modeling/features.py` | Builds one row per finisher with features and target |
| `modeling/walk_forward.py` | Random forest with walk-forward validation |
| `modeling/feature_experiments.py` | Matched-sample walk-forward comparison of candidate features |
| `modeling/plots.py` | Six charts, saved to `figures/` |
| `notebooks/pipeline_f1_data.ipynb` | Runs the whole pipeline |
| `tests/` | Unit tests for cleaning, weather windows and the no-lookahead rule |

## Data

All data is written under `dataset/`, one CSV per race, named after the race (for example `bahrain.csv`).

| Folder | Content | Source |
|---|---|---|
| `dataset/raw/<year>/` | Raw race results (`position`, `grid`, `driver_id`, `status`, ...) | Jolpica API (Ergast compatible) |
| `dataset/pit_stops/<year>/` | One row per pit stop (`driver_id`, `stop`, `lap`, `time`, `duration`) | Jolpica API |
| `dataset/weather/<year>/` | Hourly weather at the circuit | Open-Meteo archive API |
| `dataset/<year>/` | Cleaned results (finishers only) | Output of `data_cleaning` |

`dataset/` also contains older canonical tables (`pit_events.csv`, `race_drivers.csv`, `stints.csv`, ...) that were there before this pipeline. They are described in `dataset/README.md`. The model no longer reads them, but `stints.csv` (tyre compounds, 2023 onwards) is a candidate for future work.

Weather variables: temperature, relative humidity, precipitation, wind speed (plus wind direction and surface pressure, which the model does not use). For races with a known start time we keep four hourly rows from the scheduled UTC start hour. If Jolpica has no start time (common before about 2005), the downloader warns and saves the whole local race day.

### Rate limiting

Jolpica returns `429 Too Many Requests` if called too fast. The downloader waits 8 seconds between Jolpica calls (`JOLPICA_MIN_INTERVAL`), retries with growing backoff, and skips races that are already fully downloaded, so an interrupted run can simply be restarted. A full 2011–2025 download takes an hour or more.

## Cleaning rules

1. `missing_values.py` removes rows where `position` or `grid` is empty or null-like.
2. `dnf.py` keeps only `Finished` and `+N Lap(s)` statuses. All retirements, disqualifications and other statuses are removed.

The raw files are never modified, so cleaning can be re-run at any time. If you re-download, re-run cleaning too, otherwise the cleaned files go stale.

### Race-by-race quality report

Run the command in Quick start or the independent **Data quality report** notebook cell. It saves `dataset/quality_report.csv` (overwriting a previous report), with one row per downloaded raw race file. To choose another destination, pass `--output path/to/report.csv`. No API calls or changes to race files are made.

- `missing_by_column` counts blank or null-like values in each raw column; `removed_missing_positions` and `removed_non_finishers` count the two cleaning steps in order. `removed_statuses` breaks down the latter by status. A row failing both rules is counted in the first step only. These breakdowns are JSON objects inside CSV cells.
- `clean_status` is `current` when the saved file exactly matches the current cleaning rules, `different` if its contents or columns differ, and `missing_file` if it is absent. Re-run cleaning after reviewing the data if necessary.
- `driver_id_column` flags older raw files that lack driver IDs. `duplicate_driver_rows` counts extra result rows sharing a non-empty driver ID; the count is blank when the column is missing. `invalid_grid_rows` flags non-integer, negative or larger-than-field grid values; grid 0 is retained as a pit-lane start. These checks are warnings, not automatic deletions.
- `pit_status` distinguishes `missing_file`, `empty`, `available` and `not_expected` (no file before 2011). The report also counts pit rows without a matching raw driver ID (blank if that column is missing), laps outside 1 to the maximum recorded race laps, and drivers with duplicate/invalid stop numbers or decreasing stop laps. A missing file or empty file is **not** evidence of zero stops; even a non-empty file may be incomplete.
- `weather_status` distinguishes `missing_file`, `empty`, `incomplete` and `available`; incomplete means at least one temperature, humidity, precipitation or wind value is missing or non-numeric. Weather availability does not verify that all expected hours are present.

The report covers only raw files already downloaded, not races missing entirely from disk. Its checks highlight issues for review and do not prove data is correct, complete or suitable for a pre-race prediction. Do not equate every classified non-finisher status with a driver who physically stopped racing: the project intentionally retains only `Finished` and `+N Lap(s)`.

**Snapshot from the local data:** a report run over 2000–2025 found 503 raw race files. Of these, 433 cleaned files match the current rules and 70 differ (all in 2023–2025). The 2021 Belgian Grand Prix pit file is empty, and one 2002 San Marino grid value was flagged for review. The 193 older raw files without driver IDs cannot be checked for duplicate or unmatched driver IDs. All 503 weather files have numeric values in the checked columns, but this does not establish complete hourly coverage. These numbers describe the files present at the time of the run; regenerate the report as data changes.

## Model

- **Target:** `places_gained = grid_position - classified_position`. Positive means places gained. A pit-lane start (grid 0) is treated as starting behind the whole field.
- **Scope:** finishers only, seasons 2011 onwards (the first season with pit-stop data).
- **Features:** grid position; number of stops; first, last and mean stop lap, also as a fraction of race distance (`-1` means the driver never stopped); race-level mean temperature, humidity and wind; total and peak precipitation over the race window.
- **Algorithm:** `RandomForestRegressor` (300 trees, `min_samples_leaf=5`).
- **Walk-forward:** for each test season the model is trained only on earlier seasons (expanding window, first test season is the fourth available). It is compared with a baseline that always predicts the training mean. `tests/test_walk_forward.py` checks that no fold sees future data.

### Results so far

Measured on 2014–2025 before the switch to API-downloaded pit stops, and equal to the new data on the seasons we compared (2014–2020):

- Mean absolute error about 2.5 places, against about 2.9 for the baseline. The forest beat the baseline in every test season.
- Adding weather improved the error only slightly (2.55 to 2.53), and not in every season.
- Grid position is by far the most important feature. The number of stops is the least important.

These numbers should be re-measured once the full re-download finishes.

### Feature exploration experiment

Run `python -m modeling.feature_experiments` from the project root, or run the notebook's **Feature exploration and walk-forward comparison** cell by itself. Use `--start-year`, `--end-year` and `--output` to choose another period or destination. The experiment rebuilds the quality report from files on disk and does not change the existing production model, cleaning or race files.

The same driver-results and expanding-window season folds are used for each random forest (300 trees, minimum leaf size 5, seed 0): grid only; current features; current plus pit; current plus weather; and current plus both. Each test season is trained only on earlier seasons. The summary averages **season MAEs equally**, not individual driver errors equally; lower is better. The per-season CSV includes the training-mean baseline and the paired change against the current feature set.

Candidate features:
- **Pit:** `mean_stop_gap`, the average number of laps between consecutive stops, with `-1` for fewer than two stops.
- **Weather:** ranges (maximum minus minimum) for temperature, humidity and wind, plus `wet_hours`, the number of saved hourly observations with precipitation greater than zero. They describe the saved window, not precise race or tyre-change timing. A full local day may be used when the race start is unknown.

**Local run, 2011–2025 requested:** 4,123 finisher results from 239 races were included. The 70 differing cleaned files in 2023–2025 and the empty 2021 Belgian pit file were excluded; the actual test seasons were 2014–2022, trained from 2011 onward. Inclusion requires current cleaning, available driver IDs, pit and weather files, and no flags for the listed grid, driver or pit checks. The experiment validates the selected files' season and round; an inclusion does **not** prove weather-window or pit-stop completeness. The report lists each race and its exclusion reasons.

| Feature set | Mean season MAE (places) | Change vs current | Seasons improved / 9 |
|---|---:|---:|---:|
| Grid only | 2.4764 | -0.0275 | 7 |
| Current | 2.5039 | 0.0000 | — |
| Current + pit gap | 2.5097 | +0.0058 | 5 |
| Current + weather | 2.4861 | -0.0178 | 6 |
| Current + both | 2.4947 | -0.0092 | 5 |

These are small, mixed differences, not evidence that an extra feature is useful in future seasons. Here grid alone performed best on average; adding the stop gap alone was slightly worse. Among the included races, 74 had at least one saved wet hour, and 1,274 driver-results had fewer than two recorded stops. Weather summaries are repeated for each driver in the feature distribution output. Pit and weather data are not guaranteed complete, and a driver with no recorded stop in a race with some pit data is currently treated as having zero stops. Pit-lane starting positions and completed-race distance use the existing model's approximations. The results are **retrospective**, not a pre-race forecast, and cannot establish that a pit strategy caused gains. Since these seasons were used to explore features, keep later seasons as a genuinely untouched evaluation after the data is reviewed.

![Feature experiment comparison](dataset/feature_experiments/feature_comparison.png)

Outputs are in `dataset/feature_experiments/`: `race_inclusion.csv`, `feature_distributions.csv`, `walk_forward_comparison.csv`, `summary.csv`, and `feature_comparison.png`. Re-running overwrites these files. Regenerate after the data changes; the table above is a snapshot, not a live result.

### Charts

`modeling/plots.py` saves six PNGs to `figures/`. The ones below cover seasons 2011–2022 only, so regenerate them after reviewing and refreshing the data. On this data the forest averages 2.51 places of error against 2.94 for the baseline.

**Walk-forward error.** The forest beats the "always predict the average" baseline in every test season.

![Walk-forward error](figures/walk_forward_error.png)

**Predicted vs actual.** Points on the dashed line would be perfect predictions. The model captures the trend but not the extremes.

![Predicted vs actual](figures/predicted_vs_actual.png)

**Feature importance.** Grid position dominates. Weather and stop timing follow; the number of stops matters least.

![Feature importance](figures/feature_importance.png)

**Places gained by number of stops.**

![Places gained by number of stops](figures/gain_by_stops.png)

**Places gained by timing of the first stop.** Association only: late first stops are rare and often belong to drivers who started far back.

![Places gained by first-stop timing](figures/gain_by_stop_timing.png)

**Dry vs wet races.** Wet races (rain in the race window) have slightly more stops and more places gained on average.

![Dry vs wet races](figures/weather_effect.png)

## Limitations (say these when presenting)

- **Not a pre-race forecast.** Pit stops are only known during the race, so the model explains places gained after the fact.
- **Stop-timing chart shows association, not cause.** Late first stops are rare and often belong to drivers who started far back.
- **Weather is race-wide, not per driver.** It comes from the circuit coordinates, so it cannot say whether a particular stop was a wet-to-dry tyre change.
- **Pit data starts in 2011.** Earlier seasons are excluded. Missing data is not the same as zero stops, so races with no pit rows are dropped rather than counted as zero.
- **Finishers only.** Drivers who retired are excluded by design.
- **Weather range.** Weather and the API download cover 2000–2025, so 2026 races are not in the model.

## To do

Status at the time of writing; tick items off as they are finished.

**Data**
- [x] Add a race-by-race coverage and cleaning quality report.
- [ ] Review flagged races and verify downloaded race coverage against the official schedule; investigate missing, empty or incomplete pit and weather files.
- [ ] Add further domain checks, including race identity joins and expected weather-window coverage.
- [ ] Verify the throttled download for 2011–2025 against the race schedule; raw and pit files now exist through 2025, but the report does not verify calendar completeness.
- [ ] Review the 70 differing cleaned files, then re-run `clean_seasons(2023, 2025)` if the current raw data and cleaning rules are intended.
- [ ] Decide whether to add 2026: needs `END_YEAR = 2026`, which also means downloading weather for it.
- [ ] Investigate the empty 2021 Belgian Grand Prix pit file and the flagged 2002 San Marino grid value.

**Model**
- [x] Explore weather variation and stop-gap features using matched walk-forward folds; document their availability.
- [ ] Review the flagged 2023–2025 cleaned data and evaluate the proposed features on later untouched seasons before adopting them.
- [ ] Add exploration of feature distributions, missingness and cleaning losses, with separate model-interpretation checks.
- [ ] Re-run walk-forward on the full API data and record the final numbers in this README.
- [ ] Tune the forest (number of trees, leaf size, depth) inside the walk-forward loop, never on the test season.
- [ ] Try extra features: tyre compounds from `dataset/stints.csv` (2023 onwards only), pit-stop duration, team, qualifying gap.
- [ ] Compare against a simple baseline that uses grid position only, to show what pit stops and weather add.

**Presentation**
- [ ] Regenerate the charts in `figures/` on the final data (current ones cover 2011–2022) and update the numbers in the Charts section.
- [ ] Run the notebook top to bottom in a fresh kernel (select `.venv-1`) to confirm it works end to end.
- [ ] Agree on how to explain the "explains, does not forecast" limitation.

**Housekeeping**
- [ ] Add a `requirements.txt` (pandas, scikit-learn, matplotlib).
- [ ] Remove the stale `figures/` and `__pycache__` folders before sharing, if wanted.
