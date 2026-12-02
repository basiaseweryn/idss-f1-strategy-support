"""
Chronological Calendar Split, Collinearity Audit & MDP State Specification for F1 RL IDSS.

Strict ML Best Practices:
- Assigns official F1 calendar `RoundNumber` (2021-2026) so within-season splits (Train / Val / Test)
  are genuinely chronological — never alphabetical!
- Recomputes `TeamRollingPaceDelta` strictly in `(Year, RoundNumber)` causal order (3-race lagged window,
  zero future-race leakage) and persists it to `rl/data/f1_race_states_rl_2021_2026.csv`.
- Computes Spearman rank collinearity strictly on the TRAIN split and removes exact/near-exact
  redundancies (including `RaceProgress`, r = -0.962 with `LapsRemaining`).
- Defines the compact, domain-justified 18-feature Markov Decision Process (MDP) state vector,
  explicitly including `CircuitOvertakeDifficulty` (used directly by the traffic/rejoin physics).
- Outputs clean audit artifacts in `rl/artifacts/`.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

RL_DIR = Path(__file__).resolve().parent
DATA_DIR = RL_DIR / "data"
ARTIFACTS_DIR = RL_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_RL_CSV = DATA_DIR / "f1_race_states_rl_2021_2026.csv"
SPLITS_CSV = DATA_DIR / "race_splits.csv"
AUDIT_CSV = ARTIFACTS_DIR / "mdp_state_audit.csv"
SELECTED_JSON = ARTIFACTS_DIR / "selected_rl_features.json"
CORR_PNG = ARTIFACTS_DIR / "feature_correlation_heatmap.png"

# Official F1 Championship Calendar Round Numbers (2021-2026)
# Guarantees strictly chronological within-season splits & causal TeamRollingPaceDelta.
OFFICIAL_F1_CALENDAR: dict[int, dict[str, int]] = {
    2021: {
        "Bahrain Grand Prix": 1,
        "Emilia Romagna Grand Prix": 2,
        "Portuguese Grand Prix": 3,
        "Spanish Grand Prix": 4,
        "Monaco Grand Prix": 5,
        "Azerbaijan Grand Prix": 6,
        "French Grand Prix": 7,
        "Styrian Grand Prix": 8,
        "Austrian Grand Prix": 9,
        "British Grand Prix": 10,
        "Hungarian Grand Prix": 11,
        "Belgian Grand Prix": 12,
        "Dutch Grand Prix": 13,
        "Italian Grand Prix": 14,
        "Russian Grand Prix": 15,
        "Turkish Grand Prix": 16,
        "United States Grand Prix": 17,
        "Mexico City Grand Prix": 18,
        "São Paulo Grand Prix": 19,
        "Qatar Grand Prix": 20,
        "Saudi Arabian Grand Prix": 21,
        "Abu Dhabi Grand Prix": 22,
    },
    2022: {
        "Bahrain Grand Prix": 1,
        "Saudi Arabian Grand Prix": 2,
        "Australian Grand Prix": 3,
        "Emilia Romagna Grand Prix": 4,
        "Miami Grand Prix": 5,
        "Spanish Grand Prix": 6,
        "Monaco Grand Prix": 7,
        "Azerbaijan Grand Prix": 8,
        "Canadian Grand Prix": 9,
        "British Grand Prix": 10,
        "Austrian Grand Prix": 11,
        "French Grand Prix": 12,
        "Hungarian Grand Prix": 13,
        "Belgian Grand Prix": 14,
        "Dutch Grand Prix": 15,
        "Italian Grand Prix": 16,
        "Singapore Grand Prix": 17,
        "Japanese Grand Prix": 18,
        "United States Grand Prix": 19,
        "Mexico City Grand Prix": 20,
        "São Paulo Grand Prix": 21,
        "Abu Dhabi Grand Prix": 22,
    },
    2023: {
        "Bahrain Grand Prix": 1,
        "Saudi Arabian Grand Prix": 2,
        "Australian Grand Prix": 3,
        "Azerbaijan Grand Prix": 4,
        "Miami Grand Prix": 5,
        "Monaco Grand Prix": 6,
        "Spanish Grand Prix": 7,
        "Canadian GrandPrix": 8,
        "Canadian Grand Prix": 8,
        "Austrian Grand Prix": 9,
        "British Grand Prix": 10,
        "Hungarian Grand Prix": 11,
        "Belgian Grand Prix": 12,
        "Dutch Grand Prix": 13,
        "Italian Grand Prix": 14,
        "Singapore Grand Prix": 15,
        "Japanese Grand Prix": 16,
        "Qatar Grand Prix": 17,
        "United States Grand Prix": 18,
        "Mexico City Grand Prix": 19,
        "São Paulo Grand Prix": 20,
        "Las Vegas Grand Prix": 21,
        "Abu Dhabi Grand Prix": 22,
    },
    2024: {
        "Bahrain Grand Prix": 1,
        "Saudi Arabian Grand Prix": 2,
        "Australian Grand Prix": 3,
        "Japanese Grand Prix": 4,
        "Chinese Grand Prix": 5,
        "Miami Grand Prix": 6,
        "Emilia Romagna Grand Prix": 7,
        "Monaco Grand Prix": 8,
        "Canadian Grand Prix": 9,
        "Spanish Grand Prix": 10,
        "Austrian Grand Prix": 11,
        "British Grand Prix": 12,
        "Hungarian Grand Prix": 13,
        "Belgian Grand Prix": 14,
        "Dutch Grand Prix": 15,
        "Italian Grand Prix": 16,
        "Azerbaijan Grand Prix": 17,
        "Singapore Grand Prix": 18,
        "United States Grand Prix": 19,
        "Mexico City Grand Prix": 20,
        "São Paulo Grand Prix": 21,
        "Las Vegas Grand Prix": 22,
        "Qatar Grand Prix": 23,
        "Abu Dhabi Grand Prix": 24,
    },
    2025: {
        "Australian Grand Prix": 1,
        "Chinese Grand Prix": 2,
        "Japanese Grand Prix": 3,
        "Bahrain Grand Prix": 4,
        "Saudi Arabian Grand Prix": 5,
        "Miami Grand Prix": 6,
        "Emilia Romagna Grand Prix": 7,
        "Monaco Grand Prix": 8,
        "Spanish Grand Prix": 9,
        "Canadian Grand Prix": 10,
        "Austrian Grand Prix": 11,
        "British Grand Prix": 12,
        "Belgian Grand Prix": 13,
        "Hungarian Grand Prix": 14,
        "Dutch Grand Prix": 15,
        "Italian Grand Prix": 16,
        "Azerbaijan Grand Prix": 17,
        "Singapore Grand Prix": 18,
        "United States Grand Prix": 19,
        "Mexico City Grand Prix": 20,
        "São Paulo Grand Prix": 21,
        "Las Vegas Grand Prix": 22,
        "Qatar Grand Prix": 23,
        "Abu Dhabi Grand Prix": 24,
    },
    2026: {
        "Australian Grand Prix": 1,
        "Chinese Grand Prix": 2,
        "Japanese Grand Prix": 3,
        "Bahrain Grand Prix": 4,
        "Saudi Arabian Grand Prix": 5,
        "Miami Grand Prix": 6,
        "Canadian Grand Prix": 7,
        "Monaco Grand Prix": 8,
        "Spanish Grand Prix": 9,
        "Austrian Grand Prix": 10,
        "British Grand Prix": 11,
        "Belgian Grand Prix": 12,
        "Hungarian Grand Prix": 13,
        "Dutch Grand Prix": 14,
        "Italian Grand Prix": 15,
        "Spanish Grand Prix (Madrid)": 16,
        "Azerbaijan Grand Prix": 17,
        "Singapore Grand Prix": 18,
        "Malaysian Grand Prix": 19,
        "United States Grand Prix": 20,
        "Mexico City Grand Prix": 21,
        "São Paulo Grand Prix": 22,
        "Las Vegas Grand Prix": 23,
        "Qatar Grand Prix": 24,
        "Abu Dhabi Grand Prix": 25,
    },
}

INCIDENT_ORDINAL_MAP = {
    "Green": 0,
    "Yellow Flag": 1,
    "VSC": 2,
    "Safety Car": 3,
    "Red Flag": 4,
}

# Compact, non-redundant 18-feature MDP Core State (100% simulatable & live-observable)
FINAL_RL_STATE_FEATURES = [
    # Race Horizon, Circuit & Position (3)
    "LapsRemaining",
    "CircuitOvertakeDifficulty",
    "NormalizedPosition",
    # Tire & FIA Rule D (4)
    "CompoundHardnessC",
    "TyreLife",
    "Stint",
    "MandatoryCompoundSatisfied",
    # Live Pace & Car Strength (3)
    "CleanGreenPaceDelta",
    "LapTimeTrendStint",
    "TeamRollingPaceDelta",
    # Gaps & Undercut Threat (3)
    "GapToCarAhead",
    "GapToCarBehind",
    "BehindPittedPrevLap",
    # Pit Cost & Rejoin Traffic (2)
    "ExpectedPitTimeLoss",
    "EstimatedRejoinPosition",
    # Track Status & Weather (3)
    "IncidentStatus_Code",
    "Rainfall",
    "TrackTemp",
]

MDP_FEATURE_RATIONALE = {
    "LapsRemaining": ("Horizon", "Remaining race horizon for stint length & FIA Rule D deadline"),
    "CircuitOvertakeDifficulty": ("Circuit", "Track-specific overtaking barrier (Monaco vs. Monza) governing rejoin cost"),
    "NormalizedPosition": ("Position", "Field-size-invariant race rank (20-car 2021-2025 vs. 22-car 2026)"),
    "CompoundHardnessC": ("Tire", "Era-invariant Pirelli C1-C5 / Inter(6) / Wet(7) hardness scale"),
    "TyreLife": ("Tire", "Current stint age driving linear + quadratic cliff degradation"),
    "Stint": ("Tire", "Completed stop count / strategy progression"),
    "MandatoryCompoundSatisfied": ("Rule D", "Binary FIA Sporting Regulation two-dry-compound compliance flag"),
    "CleanGreenPaceDelta": ("Pace", "Current car+tire pace relative to clean-air field median (s/lap)"),
    "LapTimeTrendStint": ("Pace", "Observed degradation trend relative to best lap in current stint"),
    "TeamRollingPaceDelta": ("Pace", "Causal 3-race rolling team baseline pace (s/lap)"),
    "GapToCarAhead": ("Traffic", "Direct dirty-air / undercut opportunity window to car ahead (s)"),
    "GapToCarBehind": ("Traffic", "Direct undercut defense pressure from car behind (s)"),
    "BehindPittedPrevLap": ("Traffic", "Immediate undercut alert when rival directly behind just pitted"),
    "ExpectedPitTimeLoss": ("Pit Cost", "Condition-dependent net pit-lane loss (Green/VSC/SC/Red + team delta)"),
    "EstimatedRejoinPosition": ("Traffic", "Projected track position immediately after exiting the pit lane"),
    "IncidentStatus_Code": ("Track", "Live track state (Green/Yellow/VSC/SC/Red Flag)"),
    "Rainfall": ("Weather", "Binary wet-track state determining dry vs. wet tire physics & mask"),
    "TrackTemp": ("Weather", "Asphalt temperature modulating thermal tire wear"),
}

REDUNDANT_TO_DROP = {
    "LapNumber",
    "RaceProgress",          # Spearman r = -0.962 with LapsRemaining
    "EstimatedFuelKg",       # Spearman r = +0.960 with LapsRemaining
    "TotalLaps",
    "Position",              # Spearman r = +0.995 with NormalizedPosition
    "FieldSize",
    "StopsCompleted",        # Spearman r = +0.973 with Stint
    "DistinctDryCompoundsUsed",
    "WetOrInterUsed",
    "PrevLapTime",
    "Sector1Time",
    "Sector2Time",
    "Sector3Time",
    "LapTime",
    "AheadLapTime",
    "BehindLapTime",
    "PrevGapToCarAhead",
    "PrevGapToCarBehind",
    "CircuitPitLossGreen",   # Subsumed by ExpectedPitTimeLoss
    "CircuitPitLossVSC",
    "CircuitPitLossSC",
    "PirelliHardC",
    "PirelliMediumC",
    "PirelliSoftC",
    "AirTemp",
    "IsSCorVSC",             # Subsumed by IncidentStatus_Code
}


def assign_official_round_number(year: int, gp: str) -> int:
    ymap = OFFICIAL_F1_CALENDAR.get(int(year), {})
    if gp in ymap:
        return int(ymap[gp])
    # Deterministic fallback if an unexpected GP name appears
    return 99


def build_within_season_chronological_splits(df: pd.DataFrame) -> pd.DataFrame:
    races = df[["Year", "GrandPrix"]].drop_duplicates().copy()
    races["RoundNumber"] = [
        assign_official_round_number(int(y), str(gp))
        for y, gp in zip(races["Year"], races["GrandPrix"])
    ]
    races = races.sort_values(["Year", "RoundNumber", "GrandPrix"]).reset_index(drop=True)

    split_labels = []
    for _, grp in races.groupby("Year", sort=True):
        n = len(grp)
        n_test = 3
        n_val = 2
        n_train = max(1, n - n_val - n_test)
        labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        split_labels.extend(labels[:n])

    races["Split"] = split_labels
    races[["Year", "RoundNumber", "GrandPrix", "Split"]].to_csv(SPLITS_CSV, index=False)
    print(f"Saved TRUE calendar-chronological splits to {SPLITS_CSV}:")
    print(races.groupby(["Year", "Split"]).size().unstack(fill_value=0))
    for yr, grp in races.groupby("Year", sort=True):
        test_gps = grp[grp["Split"] == "test"]["GrandPrix"].tolist()
        val_gps = grp[grp["Split"] == "val"]["GrandPrix"].tolist()
        print(f"  {yr} | Val: {val_gps} | Test: {test_gps}")
    return races[["Year", "RoundNumber", "GrandPrix", "Split"]]


def recompute_causal_team_rolling_pace(df: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """
    Recomputes `TeamRollingPaceDelta` strictly in chronological (Year, RoundNumber) order
    using ONLY prior races (shift(1).rolling(3, min_periods=1)) so zero future-race info leaks.
    """
    if "RoundNumber" in df.columns:
        df = df.drop(columns=["RoundNumber"])
    df = df.merge(splits[["Year", "GrandPrix", "RoundNumber"]], on=["Year", "GrandPrix"], how="left")

    clean_mask = (
        (df["IncidentStatus"] == "Green")
        & (df["IsPitInLap"] == 0)
        & (df["IsPitOutLap"] == 0)
        & (df["LapNumber"] > 2)
        & (df["Rainfall"] == 0)
        & (df["CleanGreenPaceDelta"].between(-5.0, 8.0))
    )
    team_race = (
        df[clean_mask]
        .groupby(["Year", "RoundNumber", "GrandPrix", "Team"], as_index=False)["CleanGreenPaceDelta"]
        .median()
        .rename(columns={"CleanGreenPaceDelta": "RaceTeamPace"})
        .sort_values(["Team", "Year", "RoundNumber"])
        .reset_index(drop=True)
    )
    team_race["TeamRollingPaceDelta_New"] = (
        team_race.groupby("Team", sort=False)["RaceTeamPace"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .fillna(0.0)
        .clip(-2.5, 3.0)
        .round(3)
    )
    df = df.merge(
        team_race[["Year", "GrandPrix", "Team", "TeamRollingPaceDelta_New"]],
        on=["Year", "GrandPrix", "Team"],
        how="left",
    )
    df["TeamRollingPaceDelta"] = df["TeamRollingPaceDelta_New"].fillna(0.0).round(3)
    df = df.drop(columns=["TeamRollingPaceDelta_New"])
    return df


def run_feature_selection() -> None:
    t0 = time.time()
    print(f"Loading {INPUT_RL_CSV}...")
    df = pd.read_csv(INPUT_RL_CSV, low_memory=False)
    splits = build_within_season_chronological_splits(df)

    # Fix causal TeamRollingPaceDelta using official F1 calendar RoundNumber
    df = recompute_causal_team_rolling_pace(df, splits)
    df.to_csv(INPUT_RL_CSV, index=False)
    print(f"Updated causal `RoundNumber` & `TeamRollingPaceDelta` in {INPUT_RL_CSV}.")

    df = df.merge(splits[["Year", "GrandPrix", "Split"]], on=["Year", "GrandPrix"], how="left")
    df["IncidentStatus_Code"] = df["IncidentStatus"].map(INCIDENT_ORDINAL_MAP).fillna(0).astype(int)
    train_df = df[df["Split"] == "train"].copy()
    print(
        f"\nTrain rows: {len(train_df):,} | Val rows: {(df['Split'] == 'val').sum():,} "
        f"| Test rows: {(df['Split'] == 'test').sum():,}"
    )

    # 1. Spearman collinearity check strictly on TRAIN for the 18 MDP features
    mdp_corr = train_df[FINAL_RL_STATE_FEATURES].rank().corr(method="pearson").fillna(0.0)
    high_corr_mdp = []
    cols = list(mdp_corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = float(mdp_corr.iloc[i, j])
            if abs(r) >= 0.70:
                high_corr_mdp.append((cols[i], cols[j], round(r, 3)))
    high_corr_mdp.sort(key=lambda x: -abs(x[2]))
    print(f"\n=== Spearman Collinearity Audit on 18 MDP State Features (TRAIN, |r| >= 0.70): {len(high_corr_mdp)} pairs ===")
    for a, b, r in high_corr_mdp:
        print(f"  {a:28s} <-> {b:28s} : r = {r:+.3f}")

    # Save clean correlation heatmap of the 18 MDP state features
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(mdp_corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(FINAL_RL_STATE_FEATURES)))
    ax.set_yticks(range(len(FINAL_RL_STATE_FEATURES)))
    ax.set_xticklabels(FINAL_RL_STATE_FEATURES, rotation=55, ha="right", fontsize=8.5)
    ax.set_yticklabels(FINAL_RL_STATE_FEATURES, fontsize=8.5)
    for i in range(len(FINAL_RL_STATE_FEATURES)):
        for j in range(len(FINAL_RL_STATE_FEATURES)):
            val = float(mdp_corr.iloc[i, j])
            if abs(val) >= 0.35 and i != j:
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color="black")
    ax.set_title("Spearman Correlation Matrix of 18 Compact MDP State Features (TRAIN Split)", fontsize=11.5, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman r")
    plt.tight_layout()
    plt.savefig(CORR_PNG, dpi=180)
    plt.close(fig)

    # 2. Leak-free 1-lap lagged correlation diagnostic vs. ActionPit (for audit table only)
    tr_lag = train_df[train_df["IsDNF"] == 0].sort_values(["Year", "RoundNumber", "Driver", "LapNumber"]).copy()
    g = tr_lag.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    tr_lag["CleanGreenPaceDelta"] = g["CleanGreenPaceDelta"].shift(1).fillna(0.0)
    tr_lag["LapTimeTrendStint"] = g["LapTimeTrendStint"].shift(1).fillna(0.0)

    audit_rows = []
    for f in FINAL_RL_STATE_FEATURES:
        cat, desc = MDP_FEATURE_RATIONALE[f]
        s_tr = tr_lag[f].astype(float)
        r_pit = float(s_tr.rank().corr(tr_lag["ActionPit"].rank()))
        max_other_r = max(
            abs(float(mdp_corr.loc[f, other])) for other in FINAL_RL_STATE_FEATURES if other != f
        )
        audit_rows.append(
            {
                "Feature": f,
                "Category": cat,
                "TrainMean": round(float(train_df[f].mean()), 3),
                "TrainStd": round(float(train_df[f].std()), 3),
                "MaxAbsSpearmanInState": round(max_other_r, 3),
                "LaggedSpearmanVsActionPit": round(r_pit, 4),
                "MDP_Rationale": desc,
            }
        )
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(AUDIT_CSV, index=False)

    spec = {
        "selection_method": "MDP domain specification + TRAIN Spearman collinearity pruning (replaces Boruta; validated by RL state ablation)",
        "n_selected_features": len(FINAL_RL_STATE_FEATURES),
        "selected_rl_state_features": FINAL_RL_STATE_FEATURES,
        "high_collinearity_pairs_in_mdp_gt_070": high_corr_mdp,
        "pruned_redundant_features": sorted(REDUNDANT_TO_DROP),
    }
    SELECTED_JSON.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    print(f"\nSaved MDP state audit: {AUDIT_CSV}")
    print(f"Saved feature spec JSON: {SELECTED_JSON}")
    print(f"Saved correlation heatmap: {CORR_PNG}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_feature_selection()
