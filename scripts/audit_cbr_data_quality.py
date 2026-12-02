"""Reproducible, descriptive quality audit for the CBR historical case data.

This is a non-destructive audit (no interpolation or imputation). It supports
Preprocessing lecture requirements: inspect metadata and missings; identify
structural vs non-structural missingness; verify the selected analysis matrix.

Run from the repository root:
    python scripts/audit_cbr_data_quality.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KEY = ["Year", "GrandPrix", "Driver", "LapNumber"]
SCORED = [
    "GrandPrix", "LapNumber", "Compound", "TyreLife", "IncidentStatus",
    "Rainfall", "Position", "GapToCarAhead", "TrackTemp",
]
ALLOWED_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}


def audit(df: pd.DataFrame) -> dict:
    missing_columns = sorted(set(KEY + SCORED + ["PittedThisLap", "GapToCarBehind"]) - set(df.columns))
    if missing_columns:
        raise ValueError(f"CBR data columns missing: {missing_columns}")
    is_p1 = pd.to_numeric(df["Position"], errors="coerce").eq(1)
    front_gap = pd.to_numeric(df["GapToCarAhead"], errors="coerce")
    rear_gap = pd.to_numeric(df["GapToCarBehind"], errors="coerce")
    year = pd.to_numeric(df["Year"], errors="coerce")
    lap = pd.to_numeric(df["LapNumber"], errors="coerce")
    position = pd.to_numeric(df["Position"], errors="coerce")
    tyre_life = pd.to_numeric(df["TyreLife"], errors="coerce")
    track_temp = pd.to_numeric(df["TrackTemp"], errors="coerce")

    return {
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "n_distinct_driver_races": int(df.groupby(["Year", "GrandPrix", "Driver"], dropna=False).ngroups),
        "duplicate_year_gp_driver_lap": int(df.duplicated(KEY).sum()),
        "rows_by_year": {str(int(y)): int(n) for y, n in year.value_counts().sort_index().items()},
        "grand_prix_by_year": {str(int(y)): int(n) for y, n in df.groupby("Year")["GrandPrix"].nunique().sort_index().items()},
        "missing_by_field": {col: int(df[col].isna().sum()) for col in SCORED + ["GapToCarBehind"]},
        "gap_ahead_missing_p1_structural_candidate": int((is_p1 & front_gap.isna()).sum()),
        "gap_ahead_missing_non_p1_requires_investigation": int((~is_p1 & front_gap.isna()).sum()),
        "gap_behind_missing": int(rear_gap.isna().sum()),
        "gap_ahead_over_120_seconds": int(front_gap.gt(120).sum()),
        "gap_ahead_negative": int(front_gap.lt(0).sum()),
        "unknown_or_unrecognised_compound": int((~df["Compound"].isin(ALLOWED_COMPOUNDS)).sum()),
        "negative_tyre_age": int(tyre_life.lt(0).sum()),
        "nonpositive_lap": int(lap.le(0).sum()),
        "invalid_position_outside_1_to_22": int((position.lt(1) | position.gt(22)).sum()),
        "missing_numeric_track_temp": int(track_temp.isna().sum()),
        "incident_status_counts": {str(x): int(n) for x, n in df["IncidentStatus"].value_counts(dropna=False).items()},
        "rain_counts": {str(x): int(n) for x, n in df["Rainfall"].value_counts(dropna=False).items()},
        "interpretation_notes": [
            "A missing gap ahead at P1 is structurally inapplicable; other missing gaps require investigation.",
            "Historical year coverage is uneven. The audit cannot establish which races should have been available or why they are absent.",
            "The production CBR scorer fills historical missing ahead gaps with the user-query gap, artificially awarding a perfect match on that feature.",
            "Unknown compounds may be displayed in historical data but cannot be scored like a known compound.",
            "These checks verify data content; they do not prove source provenance, optimal decisions, or stakeholder acceptance.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/f1_race_states_combined_2021_2026.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "documentation/cbr_data_quality_audit.json")
    args = parser.parse_args()
    result = audit(pd.read_csv(args.data, low_memory=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Audited {result['n_rows']:,} rows; results saved to {args.out}")
    print(f"Missing ahead gaps: P1={result['gap_ahead_missing_p1_structural_candidate']}, non-P1={result['gap_ahead_missing_non_p1_requires_investigation']}")
    print(f"GP coverage by year: {result['grand_prix_by_year']}")


if __name__ == "__main__":
    main()
