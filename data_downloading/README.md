# Data downloading

This folder contains the race + weather downloader.

## Script

- `download_f1.py`:
  - Downloads Formula 1 race results from Jolpica for each race in each season.
  - Downloads hourly weather from Open-Meteo at the race circuit location.
  - Writes:
    - Raw race results to `dataset/raw/<year>/<race>.csv`
    - Weather to `dataset/weather/<year>/<race>.csv`

## Weather variables

The weather export includes:

- `temperature_2m`
- `relative_humidity_2m`
- `precipitation`
- `wind_speed_10m`

For races with a known start time, weather rows are limited to the 4-hour window from the race UTC start hour. If a race has no start time in the API, the full local race day is downloaded and a warning is emitted.
