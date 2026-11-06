import csv
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from data_downloading.download_f1 import _weather_rows
from data_cleaning.dnf import remove_dnf
from data_cleaning.missing_values import clean_missing_values


class DataCleaningTests(unittest.TestCase):
    def test_missing_fields_and_dnf_are_removed_but_lapped_finishers_remain(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "raw.csv"
            without_missing = Path(temporary_directory) / "without_missing.csv"
            cleaned = Path(temporary_directory) / "cleaned.csv"
            with source.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=("position", "grid", "status"))
                writer.writeheader()
                writer.writerows(
                    (
                        {"position": "1", "grid": "1", "status": "Finished"},
                        {"position": "2", "grid": "2", "status": "+1 Lap"},
                        {"position": "3", "grid": "", "status": "Finished"},
                        {"position": "4", "grid": "4", "status": "Engine"},
                    )
                )

            clean_missing_values(source, without_missing)
            remove_dnf(without_missing, cleaned)

            with cleaned.open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["status"] for row in rows], ["Finished", "+1 Lap"])

    def test_missing_required_column_is_reported(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "raw.csv"
            source.write_text("position,status\n1,Finished\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "grid"):
                clean_missing_values(source, Path(temporary_directory) / "clean.csv")

    def test_weather_is_filtered_to_four_hours_from_race_start(self):
        times = [f"2020-07-05T{hour:02}:00" for hour in range(24)]
        response = {
            "timezone": "GMT",
            "hourly": {
                "time": times,
                "temperature_2m": list(range(24)),
                "relative_humidity_2m": [50] * 24,
                "precipitation": [0] * 24,
                "wind_speed_10m": [5] * 24,
            },
        }
        race = {
            "season": "2020",
            "round": "1",
            "raceName": "Austrian Grand Prix",
            "date": "2020-07-05",
            "time": "13:10:00Z",
            "Circuit": {"Location": {"lat": "47.2", "long": "14.7"}},
        }
        requested_urls = []

        with patch(
            "data_downloading.download_f1._get_json",
            side_effect=lambda url: requested_urls.append(url) or response,
        ):
            rows = _weather_rows(race)

        self.assertEqual([row["observed_at"] for row in rows], times[13:17])
        self.assertEqual(parse_qs(urlsplit(requested_urls[0]).query)["timezone"], ["UTC"])

    def test_missing_race_time_warns_and_uses_local_day(self):
        response = {
            "timezone": "Europe/Vienna",
            "hourly": {
                "time": ["2020-07-05T00:00", "2020-07-05T01:00"],
                "temperature_2m": [20, 21],
                "relative_humidity_2m": [50, 50],
                "precipitation": [0, 0],
                "wind_speed_10m": [5, 5],
            },
        }
        race = {
            "season": "2020",
            "round": "1",
            "raceName": "Austrian Grand Prix",
            "date": "2020-07-05",
            "Circuit": {"Location": {"lat": "47.2", "long": "14.7"}},
        }
        requested_urls = []

        with patch(
            "data_downloading.download_f1._get_json",
            side_effect=lambda url: requested_urls.append(url) or response,
        ), warnings.catch_warnings(record=True) as caught:
            rows = _weather_rows(race)

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["timezone"], "Europe/Vienna")
        self.assertEqual(parse_qs(urlsplit(requested_urls[0]).query)["timezone"], ["auto"])
        self.assertTrue(any("no start time" in str(warning.message) for warning in caught))


if __name__ == "__main__":
    unittest.main()