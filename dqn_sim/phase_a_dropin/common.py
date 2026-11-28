"""Donnees et utilitaires partages par les scripts de la phase A (simulateur NN vs RF).

Construit les transitions (ligne du tour t -> Position / GapToCarAhead / GapToCarBehind du tour t+1,
meme (Year, GrandPrix, Driver)) comme train_rf_sim_en.py de Victor, mais sur le CSV nettoye de Florian
et avec un split par COURSE (rl/data/race_splits.csv).
"""
import os
import pickletools
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
CSV = os.path.join(REPO, "rl", "data", "f1_race_states_rl_2021_2026.csv")
SPLITS = os.path.join(REPO, "rl", "data", "race_splits.csv")
VICTOR_COLS_PKL = os.path.join(REPO, "RF+RL", "rf_feature_columns.pkl")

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


def victor_columns_from_pickle(path=VICTOR_COLS_PKL):
    """Lit la liste de noms de colonnes du .pkl de Victor SANS le desserialiser (pickletools)."""
    with open(path, "rb") as f:
        data = f.read()
    strings = [arg for op, arg, _ in pickletools.genops(data)
               if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8")]
    return strings


def check_columns():
    victor = victor_columns_from_pickle()
    assert victor == FEATURE_COLS, f"Ordre de colonnes different de Victor:\n{victor}\n{FEATURE_COLS}"


def load_transitions():
    """Retourne dict split -> (X (n,23) float32, Y (n,3) float32, pit (n,) bool, meta DataFrame)."""
    check_columns()
    df = pd.read_csv(CSV, low_memory=False)
    spl = pd.read_csv(SPLITS)
    g = ["Year", "GrandPrix", "Driver"]
    df = df.sort_values(g + ["LapNumber"]).reset_index(drop=True)
    df["Next_Position"] = df.groupby(g)["Position"].shift(-1)
    df["Next_GapAhead"] = df.groupby(g)["GapToCarAhead"].shift(-1)
    df["Next_GapBehind"] = df.groupby(g)["GapToCarBehind"].shift(-1)
    df = df.dropna(subset=TARGET_COLS)
    df = df.merge(spl, on=["Year", "GrandPrix"], how="left", validate="m:1")
    if df["Split"].isna().any():
        raise RuntimeError("Courses sans split dans race_splits.csv")

    X = pd.DataFrame(0.0, index=df.index, columns=FEATURE_COLS)
    for c in ["LapNumber", "TyreLife", "AirTemp", "TrackTemp", "Rainfall", "GapToCarAhead",
              "GapToCarBehind", "Position"]:
        X[c] = df[c].astype(float)
    X["PittedThisLap"] = df["IsPitInLap"].astype(float)
    for comp in ["HARD", "INTERMEDIATE", "MEDIUM", "SOFT", "WET"]:
        X[f"Compound_{comp}"] = (df["Compound"] == comp).astype(float)
    for inc in ["Green", "Red Flag", "Safety Car", "VSC", "Yellow Flag"]:
        X[f"IncidentStatus_{inc}"] = (df["IncidentStatus"] == inc).astype(float)
    unknown = set(df["Compound"].unique()) - {"HARD", "INTERMEDIATE", "MEDIUM", "SOFT", "WET"}
    unknown_i = set(df["IncidentStatus"].unique()) - {"Green", "Red Flag", "Safety Car", "VSC", "Yellow Flag"}
    if unknown or unknown_i:
        raise RuntimeError(f"Valeurs inattendues: {unknown} {unknown_i}")
    if X.isna().any().any():
        raise RuntimeError("NaN dans les entrees")

    out = {}
    for s in ["train", "val", "test"]:
        m = (df["Split"] == s).to_numpy()
        out[s] = (
            X.loc[m, FEATURE_COLS].to_numpy(dtype=np.float32),
            df.loc[m, TARGET_COLS].to_numpy(dtype=np.float32),
            (df.loc[m, "IsPitInLap"].to_numpy() == 1),
            df.loc[m, ["Year", "GrandPrix", "Driver", "LapNumber"]].reset_index(drop=True),
        )
    return out


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, dtype=np.float64) - np.asarray(p, dtype=np.float64))))


def ensure_local_import():
    """Les .pkl du NN referencent sim_nn_lib : le dossier phase_a doit etre dans sys.path."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
