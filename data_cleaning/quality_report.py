"""Report race-level data coverage and cleaning checks without changing source files."""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from data_cleaning.dnf import is_finisher
from data_cleaning.missing_values import REQUIRED_FIELDS, is_missing
from data_downloading.download_f1 import HOURLY_VARIABLES


def _read_csv(path, required=()):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        missing = set(required) - set(fields)
        if missing:
            raise ValueError(f"{path}: missing required columns: {', '.join(sorted(missing))}")
        return fields, list(reader)


def _integer(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _valid_number(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _pit_checks(path, season, drivers, race_laps):
    if not path.exists():
        return ("not_expected" if season < 2011 else "missing_file", 0, 0, 0, 0)
    _, pits = _read_csv(path, ("driver_id", "stop", "lap"))
    if not pits:
        return "empty", 0, 0, 0, 0
    orphans = (
        sum(is_missing(row["driver_id"]) or row["driver_id"] not in drivers for row in pits)
        if drivers is not None else ""
    )
    invalid_laps = sum(
        (lap := _integer(row["lap"])) is None
        or lap < 1
        or (race_laps is not None and lap > race_laps)
        for row in pits
    )
    by_driver = defaultdict(list)
    for row in pits:
        by_driver[row["driver_id"]].append((_integer(row["stop"]), _integer(row["lap"])))
    bad_sequences = 0
    for stops in by_driver.values():
        if any(stop is None or stop < 1 for stop, _ in stops):
            bad_sequences += 1
            continue
        stops.sort(key=lambda item: item[0])
        numbers = [stop for stop, _ in stops]
        laps = [lap for _, lap in stops]
        if len(set(numbers)) != len(numbers) or (
            all(lap is not None for lap in laps)
            and any(a > b for a, b in zip(laps, laps[1:]))
        ):
            bad_sequences += 1
    return "available", len(pits), orphans, invalid_laps, bad_sequences


def _weather_checks(path):
    if not path.exists():
        return "missing_file", 0, 0
    _, rows = _read_csv(path, HOURLY_VARIABLES)
    if not rows:
        return "empty", 0, 0
    invalid = sum(not _valid_number(row[field]) for row in rows for field in HOURLY_VARIABLES)
    return ("incomplete" if invalid else "available"), len(rows), invalid


def build_quality_report(start_year=2000, end_year=2025, project_root=None):
    """Return one report row per downloaded raw race, in season and filename order."""
    if start_year > end_year:
        raise ValueError("start_year must not be greater than end_year")
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    dataset = root / "dataset"
    report = []
    for season in range(start_year, end_year + 1):
        for source in sorted((dataset / "raw" / str(season)).glob("*.csv")):
            fields, rows = _read_csv(source, (*REQUIRED_FIELDS, "status", "laps"))
            after_missing = [row for row in rows if all(not is_missing(row[f]) for f in REQUIRED_FIELDS)]
            expected = [row for row in after_missing if is_finisher(row["status"])]
            removed_statuses = Counter((row["status"] or "").strip() or "<missing>"
                                       for row in after_missing if not is_finisher(row["status"]))
            drivers = (
                [row["driver_id"] for row in rows if not is_missing(row["driver_id"])]
                if "driver_id" in fields else None
            )
            lap_counts = [_integer(row["laps"]) for row in rows]
            race_laps = max((lap for lap in lap_counts if lap is not None and lap > 0), default=None)
            pit = _pit_checks(
                dataset / "pit_stops" / str(season) / source.name, season,
                set(drivers) if drivers is not None else None, race_laps,
            )
            weather = _weather_checks(dataset / "weather" / str(season) / source.name)
            clean_path = dataset / str(season) / source.name
            if clean_path.exists():
                clean_fields, cleaned = _read_csv(clean_path)
                clean_status = "current" if clean_fields == fields and cleaned == expected else "different"
                clean_count = len(cleaned)
            else:
                clean_status, clean_count = "missing_file", ""
            invalid_grid = sum(
                (grid := _integer(row["grid"])) is None or grid < 0 or grid > len(rows)
                for row in rows if not is_missing(row["grid"])
            )
            report.append({
                "season": season,
                "race_file": source.name,
                "round": rows[0].get("round", "") if rows else "",
                "race_name": rows[0].get("race_name", "") if rows else "",
                "raw_rows": len(rows),
                "missing_by_column": json.dumps(
                    {field: sum(is_missing(row.get(field)) for row in rows) for field in fields},
                    sort_keys=True,
                ),
                "removed_missing_positions": len(rows) - len(after_missing),
                "removed_non_finishers": len(after_missing) - len(expected),
                "removed_statuses": json.dumps(dict(sorted(removed_statuses.items()))),
                "expected_clean_rows": len(expected),
                "clean_status": clean_status,
                "clean_rows": clean_count,
                "driver_id_column": "available" if drivers is not None else "missing",
                "duplicate_driver_rows": len(drivers) - len(set(drivers)) if drivers is not None else "",
                "invalid_grid_rows": invalid_grid,
                "pit_status": pit[0],
                "pit_rows": pit[1],
                "unmatched_pit_rows": pit[2],
                "invalid_pit_lap_rows": pit[3],
                "drivers_with_invalid_stop_sequence": pit[4],
                "weather_status": weather[0],
                "weather_rows": weather[1],
                "invalid_weather_values": weather[2],
            })
    return report


def write_quality_report(report, output_path):
    if not report:
        raise ValueError("No raw race files found; no quality report was written")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-year", type=int, default=2000)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--output", type=Path, default=Path("dataset/quality_report.csv"))
    args = parser.parse_args()
    report = build_quality_report(args.start_year, args.end_year)
    write_quality_report(report, args.output)
    print(f"Wrote {len(report)} race records to {args.output}")


if __name__ == "__main__":
    main()
