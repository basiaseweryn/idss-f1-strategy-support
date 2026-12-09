"""Data and utilities shared by the phase A scripts (NN vs RF simulator).

Loads the pre-split datasets:
  - f1_race_states_combined_2021_2026_training.csv
  - f1_race_states_combined_2021_2026_validation.csv
  - f1_race_states_combined_2021_2026_test.csv
and builds lap-by-lap transitions (t -> t+1) with the exact 23 columns expected by f1_env_fixed.py.
"""
import os
import pickletools
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
VICTOR_COLS_PKL = os.path.join(REPO, "RF+RL", "rf_feature_columns.pkl")

SPLIT_FILENAMES = {
    "train": "f1_race_states_combined_2021_2026_training.csv",
    "val": "f1_race_states_combined_2021_2026_validation.csv",
    "test": "f1_race_states_combined_2021_2026_test.csv",
}

FEATURE_COLS = [
    "LapNumber", "TyreLife", "AirTemp", "TrackTemp", "Rainfall", "GapToCarAhead", "GapToCarBehind",
    "Position", "PittedThisLap",
    "Compound_HARD", "Compound_INTERMEDIATE", "Compound_MEDIUM", "Compound_SOFT", "Compound_UNKNOWN",
    "Compound_WET",
    "IncidentStatus_Clear", "IncidentStatus_Green", "IncidentStatus_Red Flag",
    "IncidentStatus_Safety Car", "IncidentStatus_VSC", "IncidentStatus_VSC Ending",
    "IncidentStatus_Virtual Safety Car", "IncidentStatus_Yellow Flag",
]
TARGET_NAMES = ["pos", "ahead", "behind"]
TARGET_COLS = ["Next_Position", "Next_GapAhead", "Next_GapBehind"]


def _resolve_csv_path(filename: str) -> str:
    """Finds the CSV in the local folder, repo root, data/, or rl/data/."""
    candidates = [
        os.path.join(HERE, filename),
        os.path.join(REPO, filename),
        os.path.join(REPO, "data", filename),
        os.path.join(REPO, "rl", "data", filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"Could not find '{filename}' in: {candidates}")


def victor_columns_from_pickle(path=VICTOR_COLS_PKL):
    """Reads the list of column names from a .pkl WITHOUT unpickling it (pickletools)."""
    with open(path, "rb") as f:
        data = f.read()
    strings = [arg for op, arg, _ in pickletools.genops(data)
               if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8")]
    return strings


def check_columns():
    local_pkl = os.path.join(HERE, "rf_feature_columns.pkl")
    ref_path = local_pkl if os.path.exists(local_pkl) else VICTOR_COLS_PKL
    if os.path.exists(ref_path):
        victor = victor_columns_from_pickle(ref_path)
        assert victor == FEATURE_COLS, f"Column order differs:\n{victor}\n{FEATURE_COLS}"


def _clean_gap(val) -> float:
    if pd.isna(val):
        return 99.0
    val_str = str(val).strip().upper()
    if "LAP" in val_str:
        match = re.search(r"\d+", val_str)
        laps = int(match.group()) if match else 1
        return min(laps * 90.0, 99.0)
    try:
        return float(val_str)
    except ValueError:
        return 99.0


def _build_split_arrays(df: pd.DataFrame):
    df = df.copy()
    df["GapToCarAhead"] = df["GapToCarAhead"].apply(_clean_gap)
    df["GapToCarBehind"] = df["GapToCarBehind"].apply(_clean_gap)

    # Fill occasional missing TrackTemp within the same Grand Prix
    df["TrackTemp"] = pd.to_numeric(df["TrackTemp"], errors="coerce")
    df["AirTemp"] = pd.to_numeric(df["AirTemp"], errors="coerce")
    df["TrackTemp"] = df.groupby(["Year", "GrandPrix"])["TrackTemp"].transform(lambda s: s.ffill().bfill())
    df["TrackTemp"] = df["TrackTemp"].fillna(df["AirTemp"] + 10.0)

    num_cols = ["LapNumber", "TyreLife", "AirTemp", "TrackTemp", "Rainfall", "Position"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=num_cols + ["GapToCarAhead", "GapToCarBehind"]).copy()

    g = ["Year", "GrandPrix", "Driver"]
    df = df.sort_values(g + ["LapNumber"]).reset_index(drop=True)
    df["Next_Position"] = df.groupby(g)["Position"].shift(-1)
    df["Next_GapAhead"] = df.groupby(g)["GapToCarAhead"].shift(-1)
    df["Next_GapBehind"] = df.groupby(g)["GapToCarBehind"].shift(-1)
    df = df.dropna(subset=TARGET_COLS).reset_index(drop=True)

    X = pd.DataFrame(0.0, index=df.index, columns=FEATURE_COLS)
    for c in ["LapNumber", "TyreLife", "AirTemp", "TrackTemp", "Rainfall", "GapToCarAhead",
              "GapToCarBehind", "Position"]:
        X[c] = df[c].astype(float)

    pit_col = "PittedThisLap" if "PittedThisLap" in df.columns else "IsPitInLap"
    X["PittedThisLap"] = df[pit_col].astype(float)

    comp_series = df["Compound"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
    for comp in ["HARD", "INTERMEDIATE", "MEDIUM", "SOFT", "UNKNOWN", "WET"]:
        X[f"Compound_{comp}"] = (comp_series == comp).astype(float)

    for inc in ["Clear", "Green", "Red Flag", "Safety Car", "VSC", "VSC Ending",
                "Virtual Safety Car", "Yellow Flag"]:
        X[f"IncidentStatus_{inc}"] = (df["IncidentStatus"] == inc).astype(float)

    if X.isna().any().any():
        raise RuntimeError("NaN values found in processed inputs")

    return (
        X[FEATURE_COLS].to_numpy(dtype=np.float32),
        df[TARGET_COLS].to_numpy(dtype=np.float32),
        (X["PittedThisLap"].to_numpy() == 1.0),
        df[["Year", "GrandPrix", "Driver", "LapNumber"]].reset_index(drop=True),
    )


def load_transitions():
    """Returns dict split -> (X (n,23) float32, Y (n,3) float32, pit (n,) bool, meta DataFrame)."""
    check_columns()
    out = {}
    for split, fname in SPLIT_FILENAMES.items():
        csv_path = _resolve_csv_path(fname)
        df = pd.read_csv(csv_path, low_memory=False)
        out[split] = _build_split_arrays(df)
    return out


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, dtype=np.float64) - np.asarray(p, dtype=np.float64))))


def ensure_local_import():
    """The NN .pkl files reference sim_nn_lib: the phase_a folder must be in sys.path."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)