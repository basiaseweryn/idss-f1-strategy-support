# F1 places-gained model

Predicts how many places a Formula 1 driver gains (or loses) between the grid and the finish, using pit stops (how many and when) and race weather. Validation is walk-forward by season.

## Quick start

Use the `.venv-1` interpreter (pandas, scikit-learn and matplotlib are installed there). Run commands from the project root.

```
.venv-1/bin/python -m unittest tests.test_walk_forward tests.test_data_cleaning   # tests
.venv-1/bin/python -m modeling.walk_forward                                       # walk-forward results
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
| `modeling/features.py` | Builds one row per finisher with features and target |
| `modeling/walk_forward.py` | Random forest with walk-forward validation |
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

### Charts

`modeling/plots.py` saves six PNGs to `figures/`. The ones below cover seasons 2011–2022 only (2023–2025 are still downloading), so regenerate them after the download completes. On this data the forest averages 2.51 places of error against 2.94 for the baseline.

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
- [ ] Finish the throttled download for 2011–2025 (2023 partly done, 2024 and 2025 not started). Check `ls dataset/pit_stops` for progress.
- [ ] Run `clean_seasons(2011, 2025)` once the download finishes (2021 onwards cleaned files are stale or missing).
- [ ] Decide whether to add 2026: needs `END_YEAR = 2026`, which also means downloading weather for it.
- [ ] Check the 2021 season: one round had no pit-stop data in the old file and was excluded.

**Model**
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
