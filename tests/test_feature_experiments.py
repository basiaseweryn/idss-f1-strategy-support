import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_cleaning.run_cleaning import clean_seasons
from modeling.feature_experiments import (
    FEATURE_SETS, build_experiment_data, evaluate_feature_sets, save_results,
)
from modeling.features import FEATURES, TARGET


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


class FeatureExperimentTests(unittest.TestCase):
    def test_feature_building_and_excluding_stale_cleaned_races(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for season in range(2011, 2015):
                meta = {"season": season, "round": 1, "race_name": "Test"}
                results = [
                    {**meta, "position": 1, "grid": 2, "status": "Finished", "driver_id": "a", "laps": 50},
                    {**meta, "position": 2, "grid": 1, "status": "+1 Lap", "driver_id": "b", "laps": 49},
                ]
                pits = [
                    {**meta, "driver_id": "a", "stop": 1, "lap": 10},
                    {**meta, "driver_id": "a", "stop": 2, "lap": 30},
                ]
                weather = [
                    {**meta, "temperature_2m": 10, "relative_humidity_2m": 40,
                     "wind_speed_10m": 3, "precipitation": 0},
                    {**meta, "temperature_2m": 14, "relative_humidity_2m": 70,
                     "wind_speed_10m": 9, "precipitation": 1},
                ]
                for folder, rows in (("raw", results), ("pit_stops", pits), ("weather", weather)):
                    write_rows(root / "dataset" / folder / str(season) / "test.csv", rows)
            clean_seasons(2011, 2014, root)
            (root / "dataset/2014/test.csv").write_text("position\n1\n", encoding="utf-8")
            data, decisions = build_experiment_data(root / "dataset", 2011, 2014)
            self.assertEqual(len(data), 6)
            self.assertEqual(decisions.loc[3, "exclusion_reasons"], "clean_status=different")
            first = data[(data["season"] == 2011) & (data["driver_id"] == "a")].iloc[0]
            self.assertEqual(first["mean_stop_gap"], 20)
            self.assertEqual(first["temperature_range"], 4)
            self.assertEqual(first["humidity_range"], 30)
            self.assertEqual(first["wind_range"], 6)
            self.assertEqual(first["wet_hours"], 1)
            self.assertEqual(first[TARGET], 1)
            no_stop = data[(data["season"] == 2011) & (data["driver_id"] == "b")].iloc[0]
            self.assertEqual(no_stop["mean_stop_gap"], -1)
            self.assertEqual(no_stop["n_stops"], 0)
            with self.assertRaisesRegex(ValueError, "Not enough seasons"):
                evaluate_feature_sets(data, min_train_seasons=3)

            wrong_race = [{**meta, "season": 2011, "round": 2, "driver_id": "a", "stop": 1, "lap": 10}]
            write_rows(root / "dataset/pit_stops/2011/test.csv", wrong_race)
            with self.assertRaisesRegex(ValueError, "race identity"):
                build_experiment_data(root / "dataset", 2011, 2014)

    def test_walk_forward_uses_same_folds_and_only_earlier_seasons(self):
        rows = [
            {"season": season, TARGET: float(i),
             **{name: float(season) for name in set(FEATURES + ["mean_stop_gap",
                 "temperature_range", "humidity_range", "wind_range", "wet_hours"])}}
            for season in range(2011, 2016) for i in range(3)
        ]
        data = pd.DataFrame(rows)
        fitted_years = []

        class RecordingModel:
            def __init__(self, **kwargs):
                pass

            def fit(self, x, y):
                fitted_years.append(set(x["grid_position"]))
                return self

            def predict(self, x):
                return np.zeros(len(x))

        with patch("modeling.feature_experiments.RandomForestRegressor", RecordingModel):
            results = evaluate_feature_sets(data, min_train_seasons=2)
        self.assertEqual(len(results), 3 * len(FEATURE_SETS))
        for index, row in results.iterrows():
            self.assertTrue(all(year < row["test_season"] for year in fitted_years[index]))
            self.assertEqual(row["test_rows"], 3)
            self.assertEqual(row["train_rows"], (row["test_season"] - 2011) * 3)
            self.assertEqual(row["mae_change_vs_current"], 0)
        with tempfile.TemporaryDirectory() as directory:
            decisions = pd.DataFrame([{"season": 2011, "exclusion_reasons": ""}])
            summary = save_results(data, decisions, results, directory)
            self.assertEqual(len(summary), len(FEATURE_SETS))
            self.assertTrue((Path(directory) / "feature_comparison.png").is_file())
            self.assertTrue((Path(directory) / "walk_forward_comparison.csv").is_file())


if __name__ == "__main__":
    unittest.main()
