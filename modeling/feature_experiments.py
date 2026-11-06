"""Explore extra race features with matched-sample walk-forward comparisons."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from data_cleaning.quality_report import build_quality_report
from modeling.features import DATASET, FEATURES, FIRST_PIT_SEASON, RACE, TARGET, build_features


PIT_EXTRA = ["mean_stop_gap"]
WEATHER_EXTRA = ["temperature_range", "humidity_range", "wind_range", "wet_hours"]
FEATURE_SETS = {
    "grid_only": ["grid_position"],
    "current": FEATURES,
    "current_plus_pit": [*FEATURES, *PIT_EXTRA],
    "current_plus_weather": [*FEATURES, *WEATHER_EXTRA],
    "current_plus_both": [*FEATURES, *PIT_EXTRA, *WEATHER_EXTRA],
}
KEY = [*RACE, "driver_id"]


def _exclusion_reasons(row):
    checks = {
        "clean_status": "current",
        "driver_id_column": "available",
        "pit_status": "available",
        "weather_status": "available",
        "duplicate_driver_rows": 0,
        "invalid_grid_rows": 0,
        "unmatched_pit_rows": 0,
        "invalid_pit_lap_rows": 0,
        "drivers_with_invalid_stop_sequence": 0,
    }
    return "; ".join(f"{key}={row[key]}" for key, expected in checks.items() if row[key] != expected)


def _race_file(dataset, folder, report_row):
    path = dataset / folder / str(report_row["season"]) / report_row["race_file"]
    data = pd.read_csv(path).rename(columns={"round": "round_number"})
    expected = (int(report_row["season"]), int(report_row["round"]))
    if data.empty or not all(column in data for column in RACE):
        raise ValueError(f"{path}: missing race data or race identity")
    identities = data[RACE].drop_duplicates()
    if len(identities) != 1 or tuple(identities.iloc[0]) != expected:
        raise ValueError(f"{path}: race identity does not match raw results {expected}")
    return data


def build_experiment_data(dataset=DATASET, start_year=2011, end_year=2025):
    """Return a matched feature table and per-race inclusion decisions."""
    dataset = Path(dataset)
    if start_year < FIRST_PIT_SEASON:
        raise ValueError(f"Pit-stop experiments start in {FIRST_PIT_SEASON}")
    quality = build_quality_report(start_year, end_year, dataset.parent)
    if not quality:
        raise ValueError("No raw races found for the requested seasons")
    decisions = pd.DataFrame([
        {"season": row["season"], "round_number": row["round"], "race_name": row["race_name"],
         "race_file": row["race_file"], "exclusion_reasons": _exclusion_reasons(row)}
        for row in quality
    ])
    included = [row for row in quality if not _exclusion_reasons(row)]
    if not included:
        raise ValueError("No races passed the quality checks")
    identities = [(int(row["season"]), int(row["round"])) for row in included]
    if len(set(identities)) != len(identities):
        raise ValueError("Multiple raw files have the same season and round")

    pit_frames, weather_frames, clean_keys = [], [], []
    for row in included:
        clean = _race_file(dataset, "", row)
        if clean["driver_id"].isna().any() or clean["driver_id"].duplicated().any():
            raise ValueError(f"{row['race_file']}: missing or duplicate cleaned driver IDs")
        clean_keys.append(clean[KEY])
        pit_frames.append(_race_file(dataset, "pit_stops", row))
        weather_frames.append(_race_file(dataset, "weather", row))

    selected = pd.DataFrame(identities, columns=RACE)
    base = build_features(dataset).merge(selected, on=RACE, validate="many_to_one")
    if base.empty or base[KEY].isna().any().any() or base.duplicated(KEY).any():
        raise ValueError("Selected model rows are empty or have missing/duplicate driver identities")
    if set(map(tuple, base[RACE].drop_duplicates().to_numpy())) != set(identities):
        raise ValueError("Some selected races are missing from the existing feature table")
    expected_keys = set(map(tuple, pd.concat(clean_keys, ignore_index=True).to_numpy()))
    if set(map(tuple, base[KEY].to_numpy())) != expected_keys:
        raise ValueError("Model driver identities do not match selected cleaned race files")

    pits = pd.concat(pit_frames, ignore_index=True).sort_values([*KEY, "lap"])
    pits["stop_gap"] = pits.groupby(KEY)["lap"].diff()
    gaps = pits.groupby(KEY)["stop_gap"].mean().rename("mean_stop_gap").reset_index()
    weather = pd.concat(weather_frames, ignore_index=True)
    weather["wet_hour"] = (weather["precipitation"] > 0).astype(int)
    weather_features = weather.groupby(RACE).agg(
        temperature_range=("temperature_2m", lambda x: x.max() - x.min()),
        humidity_range=("relative_humidity_2m", lambda x: x.max() - x.min()),
        wind_range=("wind_speed_10m", lambda x: x.max() - x.min()),
        wet_hours=("wet_hour", "sum"),
    ).reset_index()
    data = base.merge(gaps, on=KEY, how="left", validate="one_to_one")
    data["mean_stop_gap"] = data["mean_stop_gap"].fillna(-1)
    data = data.merge(weather_features, on=RACE, validate="many_to_one")
    numeric = [*FEATURES, *PIT_EXTRA, *WEATHER_EXTRA, TARGET]
    if not np.isfinite(data[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Selected model rows contain missing or non-finite numeric values")
    return data.sort_values(KEY).reset_index(drop=True), decisions


def evaluate_feature_sets(data, min_train_seasons=3, **forest_params):
    """Compare fixed feature sets on identical expanding-window season folds."""
    if min_train_seasons < 1:
        raise ValueError("min_train_seasons must be positive")
    seasons = sorted(data["season"].unique())
    if len(seasons) <= min_train_seasons:
        raise ValueError("Not enough seasons for walk-forward evaluation")
    params = {"n_estimators": 300, "min_samples_leaf": 5, "random_state": 0, "n_jobs": -1}
    params.update(forest_params)
    rows = []
    for season in seasons[min_train_seasons:]:
        train, test = data[data["season"] < season], data[data["season"] == season]
        mean_mae = mean_absolute_error(test[TARGET], np.full(len(test), train[TARGET].mean()))
        for name, features in FEATURE_SETS.items():
            model = RandomForestRegressor(**params).fit(train[features], train[TARGET])
            predictions = model.predict(test[features])
            rows.append({"test_season": season, "feature_set": name, "train_rows": len(train),
                         "test_rows": len(test), "mae": mean_absolute_error(test[TARGET], predictions),
                         "mean_baseline_mae": mean_mae})
    results = pd.DataFrame(rows)
    reference = results.loc[results["feature_set"] == "current", ["test_season", "mae"]].rename(
        columns={"mae": "current_mae"}
    )
    results = results.merge(reference, on="test_season", validate="many_to_one")
    results["mae_change_vs_current"] = results["mae"] - results["current_mae"]
    return results


def save_results(data, decisions, results, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(output / "race_inclusion.csv", index=False)
    results.to_csv(output / "walk_forward_comparison.csv", index=False)
    summary = results.groupby("feature_set", sort=False).agg(
        test_seasons=("test_season", "size"), mean_season_mae=("mae", "mean"),
        mean_change_vs_current=("mae_change_vs_current", "mean"),
        seasons_improved=("mae_change_vs_current", lambda values: (values < 0).sum()),
    ).reset_index()
    summary.to_csv(output / "summary.csv", index=False)
    data[[*PIT_EXTRA, *WEATHER_EXTRA]].describe().to_csv(output / "feature_distributions.csv")
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, group in results.groupby("feature_set", sort=False):
        ax.plot(group["test_season"], group["mae"], marker="o", label=name)
    ax.set(title="Feature experiments: walk-forward MAE", xlabel="Test season",
           ylabel="Mean absolute error (places)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "feature_comparison.png", dpi=150)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2011)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--output", type=Path, default=DATASET / "feature_experiments")
    args = parser.parse_args()
    data, decisions = build_experiment_data(DATASET, args.start_year, args.end_year)
    results = evaluate_feature_sets(data)
    summary = save_results(data, decisions, results, args.output)
    print(f"Included {len(data)} driver-results in {data[RACE].drop_duplicates().shape[0]} races; "
          f"excluded {(decisions['exclusion_reasons'] != '').sum()} raw races.")
    print(summary.round(4).to_string(index=False))
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()
