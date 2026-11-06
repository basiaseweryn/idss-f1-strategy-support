"""Remove drivers who did not finish, retaining classified lapped finishers."""

import csv
import re
from pathlib import Path


FINISHED_STATUS = re.compile(r"\+\d+\s+laps?", re.IGNORECASE)


def is_finisher(status):
    status = (status or "").strip()
    return status.casefold() == "finished" or bool(FINISHED_STATUS.fullmatch(status))


def remove_dnf(input_path, output_path):
    input_path, output_path = Path(input_path), Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if "status" not in fields:
            raise ValueError("Missing required column: status")
        rows = [
            row
            for row in reader
            if is_finisher(row["status"])
        ]
    with output_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)