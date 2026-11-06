"""Build one row per finisher with places gained, pit-stop and weather features."""

import glob
from pathlib import Path

import pandas as pd

DATASET = Path(__file__).resolve().parents[1] / "dataset"
FIRST_PIT_SEASON = 2011
FEATURES = [
    "grid_position",
    "n_stops",
    "first_stop_frac",
    "last_stop_frac",
    "mean_stop_frac",
    "first_stop_lap",
    "last_stop_lap",
    "temperature_mean",
    "humidity_mean",
    "wind_mean",
    "precipitation_sum",
    "precipitation_max",
]
TARGET = "places_gained"
RACE = ["season", "round_number"]


def _read(dataset, pattern):
    frames = [pd.read_csv(f) for f in glob.glob(str(Path(dataset) / pattern))]
    return pd.concat(frames, ignore_index=True).rename(columns={"round": "round_number"})


def _race_weather(dataset):
    return _read(dataset, "weather/*/*.csv").groupby(RACE).agg(
        temperature_mean=("temperature_2m", "mean"),
        humidity_mean=("relative_humidity_2m", "mean"),
        wind_mean=("wind_speed_10m", "mean"),
        precipitation_sum=("precipitation", "sum"),
        precipitation_max=("precipitation", "max"),
    ).reset_index()


def build_features(dataset=DATASET):
    # Cleaned results already contain finishers only (see data_cleaning).
    drivers = _read(dataset, "[0-9][0-9][0-9][0-9]/*.csv").rename(
        columns={"grid": "grid_position", "position": "classified_position", "laps": "laps_completed"}
    )
    drivers = drivers[drivers["season"] >= FIRST_PIT_SEASON]
    pits = _read(dataset, "pit_stops/*/*.csv")

    # Races without any pit rows are unavailable data, not zero stops.
    drivers = drivers.merge(pits[RACE].drop_duplicates(), on=RACE)
    # Races without downloaded weather are dropped.
    drivers = drivers.merge(_race_weather(dataset), on=RACE)

    race_laps = drivers.groupby(RACE)["laps_completed"].max().rename("race_laps").reset_index()
    field_size = drivers.groupby(RACE)["grid_position"].transform("max")
    drivers["grid_position"] = drivers["grid_position"].where(
        drivers["grid_position"] > 0, field_size + 1
    )  # grid 0 means a pit-lane start
    drivers[TARGET] = drivers["grid_position"] - drivers["classified_position"]

    pits = pits.merge(race_laps, on=RACE)
    pits["stop_frac"] = pits["lap"] / pits["race_laps"]
    stops = pits.groupby([*RACE, "driver_id"]).agg(
        n_stops=("lap", "size"),
        first_stop_lap=("lap", "min"),
        last_stop_lap=("lap", "max"),
        first_stop_frac=("stop_frac", "min"),
        last_stop_frac=("stop_frac", "max"),
        mean_stop_frac=("stop_frac", "mean"),
    )
    data = drivers.merge(stops.reset_index(), on=[*RACE, "driver_id"], how="left")
    data["n_stops"] = data["n_stops"].fillna(0)
    # Timing is undefined without a stop; -1 marks "never stopped" for the trees.
    stop_features = [f for f in FEATURES if "stop" in f]
    data[stop_features] = data[stop_features].fillna(-1)
    return data[[*RACE, "driver_id", *FEATURES, TARGET]].sort_values(RACE).reset_index(drop=True)
