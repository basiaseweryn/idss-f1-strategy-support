"""Remove race-result rows missing required finishing or starting positions."""

import csv
from pathlib import Path


REQUIRED_FIELDS = ("position", "grid")


def is_missing(value):
    return value is None or value.strip().casefold() in ("", "nan", "none", "null")


def clean_missing_values(input_path, output_path):
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        missing_fields = set(REQUIRED_FIELDS) - set(fields)
        if missing_fields:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing_fields))}")
        rows = [
            row
            for row in reader
            if all(not is_missing(row[field]) for field in REQUIRED_FIELDS)
        ]
    with output_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)