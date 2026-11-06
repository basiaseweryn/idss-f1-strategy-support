import csv
import json
import tempfile
import unittest
from pathlib import Path

from data_cleaning.quality_report import build_quality_report, write_quality_report
from data_cleaning.run_cleaning import clean_seasons


def write_rows(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


class QualityReportTests(unittest.TestCase):
    def test_quality_report_matches_cleaning_and_flags_pit_and_weather_issues(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            results = [
                {"position": "1", "grid": "0", "status": "Finished", "driver_id": "a", "laps": "50"},
                {"position": "2", "grid": "2", "status": "+1 Lap", "driver_id": "b", "laps": "49"},
                {"position": "3", "grid": "", "status": "Engine", "driver_id": "c", "laps": "12"},
                {"position": "4", "grid": "4", "status": "Engine", "driver_id": "a", "laps": "20"},
            ]
            write_rows(dataset / "raw/2020/race.csv", results[0].keys(), results)
            pits = [
                {"driver_id": "a", "stop": "1", "lap": "25"},
                {"driver_id": "a", "stop": "1", "lap": "51"},
                {"driver_id": "unknown", "stop": "1", "lap": "0"},
            ]
            write_rows(dataset / "pit_stops/2020/race.csv", pits[0].keys(), pits)
            weather = [{"temperature_2m": "20", "relative_humidity_2m": "50",
                        "precipitation": "", "wind_speed_10m": "5"}]
            write_rows(dataset / "weather/2020/race.csv", weather[0].keys(), weather)

            before = build_quality_report(2020, 2020, root)[0]
            self.assertEqual(before["clean_status"], "missing_file")
            self.assertEqual(before["removed_missing_positions"], 1)
            self.assertEqual(before["removed_non_finishers"], 1)
            self.assertEqual(json.loads(before["removed_statuses"]), {"Engine": 1})
            self.assertEqual(json.loads(before["missing_by_column"])["grid"], 1)
            self.assertEqual(before["duplicate_driver_rows"], 1)
            self.assertEqual(before["invalid_grid_rows"], 0)  # Grid zero is a pit-lane start.
            self.assertEqual(before["unmatched_pit_rows"], 1)
            self.assertEqual(before["invalid_pit_lap_rows"], 2)
            self.assertEqual(before["drivers_with_invalid_stop_sequence"], 1)
            self.assertEqual(before["weather_status"], "incomplete")
            self.assertEqual(before["invalid_weather_values"], 1)

            clean_seasons(2020, 2020, root)
            after = build_quality_report(2020, 2020, root)[0]
            self.assertEqual(after["expected_clean_rows"], 2)
            self.assertEqual(after["clean_status"], "current")
            self.assertEqual(after["clean_rows"], 2)
            (dataset / "2020/race.csv").write_text("position\n1\n", encoding="utf-8")
            self.assertEqual(build_quality_report(2020, 2020, root)[0]["clean_status"], "different")

    def test_missing_and_empty_data_are_distinguished(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fields = ("position", "grid", "status", "driver_id", "laps")
            for season in (2010, 2020):
                write_rows(root / f"dataset/raw/{season}/race.csv", fields, [])
            write_rows(root / "dataset/pit_stops/2020/race.csv", ("driver_id", "stop", "lap"), [])
            report = build_quality_report(2010, 2020, root)
            self.assertEqual([row["pit_status"] for row in report], ["not_expected", "empty"])
            self.assertEqual(report[1]["weather_status"], "missing_file")
            output = root / "report.csv"
            write_quality_report(report, output)
            with output.open(newline="", encoding="utf-8") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 2)

    def test_empty_report_and_bad_schema_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "No raw race files"):
                write_quality_report([], root / "report.csv")
            write_rows(root / "dataset/raw/2020/race.csv", ("position",), [])
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                build_quality_report(2020, 2020, root)
            with self.assertRaisesRegex(ValueError, "start_year"):
                build_quality_report(2021, 2020, root)

    def test_old_schema_does_not_claim_driver_checks_passed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = [{"position": "1", "grid": "1", "status": "Finished", "laps": "10"}]
            write_rows(root / "dataset/raw/2020/race.csv", results[0].keys(), results)
            pits = [{"driver_id": "a", "stop": "1", "lap": "5"}]
            write_rows(root / "dataset/pit_stops/2020/race.csv", pits[0].keys(), pits)
            row = build_quality_report(2020, 2020, root)[0]
            self.assertEqual(row["driver_id_column"], "missing")
            self.assertEqual(row["duplicate_driver_rows"], "")
            self.assertEqual(row["unmatched_pit_rows"], "")


if __name__ == "__main__":
    unittest.main()
