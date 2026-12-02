"""
Empirical, Regulation-Invariant F1 Race Strategy Physics & Markov Event Calibrator.

Strict ML Best Practices:
- Calibrates ALL tire-degradation parameters, Markov track-status transition matrices,
  and feature normalization statistics strictly on the TRAIN split (`Split == 'train'`).
- Models relative pace deltas (`CleanGreenPaceDelta`) rather than era-dependent raw lap times,
  ensuring seamless generalization across 2021-2026 regulation eras and 20- vs. 22-car grids.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RL_DIR = Path(__file__).resolve().parent
DATA_DIR = RL_DIR / "data"
ARTIFACTS_DIR = RL_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

RL_CSV = DATA_DIR / "f1_race_states_rl_2021_2026.csv"
CIRCUIT_CSV = DATA_DIR / "f1_circuit_metadata_rl.csv"
SPLITS_CSV = DATA_DIR / "race_splits.csv"
SIM_PARAMS_JSON = ARTIFACTS_DIR / "simulator_params.json"

STATE_FEATURES = [
    "LapsRemaining",
    "CircuitOvertakeDifficulty",
    "NormalizedPosition",
    "CompoundHardnessC",
    "TyreLife",
    "Stint",
    "MandatoryCompoundSatisfied",
    "CleanGreenPaceDelta",
    "LapTimeTrendStint",
    "TeamRollingPaceDelta",
    "GapToCarAhead",
    "GapToCarBehind",
    "BehindPittedPrevLap",
    "ExpectedPitTimeLoss",
    "EstimatedRejoinPosition",
    "IncidentStatus_Code",
    "Rainfall",
    "TrackTemp",
]

ACTION_NAMES = [
    "STAY_OUT",
    "PIT_SOFT",
    "PIT_MEDIUM",
    "PIT_HARD",
    "PIT_INTERMEDIATE",
    "PIT_WET",
]

INCIDENT_NAMES = ["Green", "Yellow Flag", "VSC", "Safety Car", "Red Flag"]
INCIDENT_TO_CODE = {name: i for i, name in enumerate(INCIDENT_NAMES)}
F1_POINTS = {1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0, 6: 8.0, 7: 6.0, 8: 4.0, 9: 2.0, 10: 1.0}


@dataclass
class CompoundCurve:
    base_offset: float       # Fresh-tire pace delta vs. C3 Medium (s/lap; negative = faster)
    linear_deg: float        # Linear wear rate (s/lap per lap of TyreLife)
    cliff_lap: float         # TyreLife threshold where quadratic cliff starts
    quad_deg: float          # Quadratic wear rate after cliff_lap (s/lap^2)
    temp_sens: float         # Sensitivity to (TrackTemp - 35C)


class EmpiricalSimulatorParams:
    def __init__(self, params_dict: dict):
        self.raw = params_dict
        self.feature_mean = np.array(params_dict["feature_mean"], dtype=np.float32)
        self.feature_std = np.array(params_dict["feature_std"], dtype=np.float32)
        inc_d = np.array(params_dict["incident_transition_matrix"], dtype=np.float64)
        inc_w = np.array(params_dict["incident_transition_matrix_wet"], dtype=np.float64)
        r_mat = np.array(params_dict["rain_transition_matrix"], dtype=np.float64)
        self.incident_trans = inc_d / inc_d.sum(axis=1, keepdims=True)
        self.incident_trans_wet = inc_w / inc_w.sum(axis=1, keepdims=True)
        self.rain_trans = r_mat / r_mat.sum(axis=1, keepdims=True)
        self.curves: dict[int, CompoundCurve] = {
            int(k): CompoundCurve(**v) for k, v in params_dict["compound_curves"].items()
        }
        self.circuits: dict[str, dict] = params_dict["circuits"]
        self.team_pit_delta: dict[str, float] = {
            str(k): float(v) for k, v in params_dict.get("team_pit_delta", {}).items()
        }
        self.default_circuit: dict = params_dict.get("default_circuit", {})

    def normalize_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        return ((raw_obs - self.feature_mean) / self.feature_std).astype(np.float32)

    def tire_pace_delta(self, hardness_c: int, tyre_life: float, track_temp: float, rainfall: int) -> tuple[float, float]:
        """
        Returns (pace_delta_vs_clean_field, stint_degradation_so_far) in seconds/lap.
        Negative pace_delta = faster than baseline; positive = slower.
        """
        if rainfall == 1:
            if hardness_c <= 5:
                # Slicks on wet asphalt: severe grip loss (+7.5s + extra wear penalty)
                return 7.5 + 0.08 * tyre_life, 7.5
            if hardness_c == 6:  # INTERMEDIATE
                deg = 0.035 * max(0.0, tyre_life - 1.0)
                return -0.25 + deg, deg
            # WET (7)
            deg = 0.025 * max(0.0, tyre_life - 1.0)
            return 0.35 + deg, deg
        else:
            if hardness_c >= 6:
                # Wet/Inter tires overheating rapidly on a dry track!
                deg = 0.22 * max(0.0, tyre_life - 1.0)
                return 4.2 + deg, deg

            c = self.curves.get(int(hardness_c), self.curves[3])
            age = max(0.0, float(tyre_life) - 1.0)
            over_cliff = max(0.0, float(tyre_life) - c.cliff_lap)
            stint_deg = c.linear_deg * age + c.quad_deg * (over_cliff ** 2)
            temp_term = c.temp_sens * (float(track_temp) - 35.0)
            warmup = 0.25 * max(0, 4 - int(hardness_c)) if tyre_life <= 1 else 0.0
            # Subtract field-average mid-stint wear (~0.78s, corresponding to ~14-lap C3 tire)
            # so CleanGreenPaceDelta is zero-centered against the live field median!
            field_wear_center = float(self.raw.get("field_wear_center_sec", 0.78))
            return (c.base_offset - field_wear_center) + stint_deg + temp_term + warmup, stint_deg


def calibrate_and_save_simulator_params(force_recompute: bool = False) -> EmpiricalSimulatorParams:
    if SIM_PARAMS_JSON.exists() and not force_recompute:
        return EmpiricalSimulatorParams(json.loads(SIM_PARAMS_JSON.read_text(encoding="utf-8")))

    df = pd.read_csv(RL_CSV, low_memory=False)
    splits = pd.read_csv(SPLITS_CSV)
    circuit_df = pd.read_csv(CIRCUIT_CSV)

    df = df.merge(splits, on=["Year", "GrandPrix"], how="left")
    df["IncidentStatus_Code"] = df["IncidentStatus"].map(INCIDENT_TO_CODE).fillna(0).astype(int)

    train_df = df[df["Split"] == "train"].copy()
    val_df = df[df["Split"] == "val"].copy()

    # 1. Fit feature scaler strictly on TRAIN (using lagged pace to match live inference!)
    train_for_scale = train_df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).copy()
    g_tr = train_for_scale.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    train_for_scale["CleanGreenPaceDelta"] = g_tr["CleanGreenPaceDelta"].shift(1).fillna(0.0)
    train_for_scale["LapTimeTrendStint"] = g_tr["LapTimeTrendStint"].shift(1).fillna(0.0)

    X_tr = train_for_scale[STATE_FEATURES].to_numpy(dtype=np.float64)
    feat_mean = X_tr.mean(axis=0)
    feat_std = np.where(X_tr.std(axis=0) < 1e-6, 1.0, X_tr.std(axis=0))

    # 2. Fit empirical compound degradation curves on clean green dry laps of TRAIN
    # Subtract driver-race median clean delta so car strength doesn't confound compound offsets!
    clean_tr = train_df[
        (train_df["IncidentStatus"] == "Green")
        & (train_df["IsPitInLap"] == 0)
        & (train_df["IsPitOutLap"] == 0)
        & (train_df["LapNumber"] > 2)
        & (train_df["Rainfall"] == 0)
        & (train_df["IsDNF"] == 0)
        & (train_df["CleanGreenPaceDelta"].between(-4.0, 6.0))
    ].copy()

    drv_base = clean_tr.groupby(["Year", "GrandPrix", "Driver"])["CleanGreenPaceDelta"].transform("median")
    clean_tr["ResidualTireDelta"] = clean_tr["CleanGreenPaceDelta"] - drv_base

    # Physically-constrained regularized fit per Pirelli C1..C5 hardness (realistic F1 tire cliff)
    default_priors = {
        1: {"base_offset": 0.58, "linear_deg": 0.036, "cliff_lap": 31.0, "quad_deg": 0.0045, "temp_sens": -0.004},
        2: {"base_offset": 0.30, "linear_deg": 0.048, "cliff_lap": 26.0, "quad_deg": 0.0062, "temp_sens": -0.002},
        3: {"base_offset": 0.00, "linear_deg": 0.062, "cliff_lap": 21.0, "quad_deg": 0.0085, "temp_sens": 0.002},
        4: {"base_offset": -0.34, "linear_deg": 0.082, "cliff_lap": 16.0, "quad_deg": 0.0115, "temp_sens": 0.005},
        5: {"base_offset": -0.64, "linear_deg": 0.105, "cliff_lap": 13.0, "quad_deg": 0.0150, "temp_sens": 0.008},
    }

    fitted_curves: dict[str, dict] = {}
    for c_val in [1, 2, 3, 4, 5]:
        prior = default_priors[c_val]
        sub_c = clean_tr[clean_tr["CompoundHardnessC"] == c_val]
        if len(sub_c) >= 200:
            cliff = prior["cliff_lap"]
            age = np.maximum(0.0, sub_c["TyreLife"].to_numpy(dtype=float) - 1.0)
            over = np.maximum(0.0, sub_c["TyreLife"].to_numpy(dtype=float) - cliff) ** 2
            temp = sub_c["TrackTemp"].to_numpy(dtype=float) - 35.0
            A = np.column_stack([np.ones_like(age), age, over, temp])
            y = sub_c["ResidualTireDelta"].to_numpy(dtype=float)
            # Ridge regression shrunk gently toward physical prior so curves stay monotonic
            prior_vec = np.array([prior["base_offset"], prior["linear_deg"], prior["quad_deg"], prior["temp_sens"]])
            lam = 250.0
            theta = np.linalg.solve(A.T @ A + lam * np.eye(4), A.T @ y + lam * prior_vec)
            fitted_curves[str(c_val)] = {
                "base_offset": round(float(np.clip(theta[0], prior["base_offset"] - 0.35, prior["base_offset"] + 0.35)), 4),
                "linear_deg": round(float(np.clip(theta[1], 0.025, 0.150)), 5),
                "cliff_lap": cliff,
                "quad_deg": round(float(np.clip(theta[2], prior["quad_deg"] * 0.75, 0.022)), 5),
                "temp_sens": round(float(np.clip(theta[3], -0.015, 0.020)), 5),
            }
        else:
            fitted_curves[str(c_val)] = prior

    # Enforce strict monotonic ordering across C1..C5 (softer = faster fresh offset, steeper linear wear)
    for c_val in [2, 3, 4, 5]:
        prev_c = fitted_curves[str(c_val - 1)]
        cur_c = fitted_curves[str(c_val)]
        cur_c["base_offset"] = round(min(cur_c["base_offset"], prev_c["base_offset"] - 0.18), 4)
        cur_c["linear_deg"] = round(max(cur_c["linear_deg"], prev_c["linear_deg"] + 0.010), 5)

    # 3. Fit Markov transition matrices for IncidentStatus (dry vs wet) and Rainfall on TRAIN race-laps
    race_laps = (
        train_df.groupby(["Year", "GrandPrix", "LapNumber"], as_index=False)
        .agg(inc=("IncidentStatus_Code", "max"), rain=("Rainfall", "max"))
        .sort_values(["Year", "GrandPrix", "LapNumber"])
    )
    race_laps["next_inc"] = race_laps.groupby(["Year", "GrandPrix"])["inc"].shift(-1)
    race_laps["next_rain"] = race_laps.groupby(["Year", "GrandPrix"])["rain"].shift(-1)
    valid_tr = race_laps.dropna(subset=["next_inc", "next_rain"]).copy()
    valid_tr["next_inc"] = valid_tr["next_inc"].astype(int)
    valid_tr["next_rain"] = valid_tr["next_rain"].astype(int)

    def build_trans_matrix(sub_df: pd.DataFrame, col_from: str, col_to: str, n_states: int) -> list[list[float]]:
        mat = np.ones((n_states, n_states), dtype=np.float64) * 0.5  # Laplace smoothing
        for a, b in zip(sub_df[col_from], sub_df[col_to]):
            if 0 <= int(a) < n_states and 0 <= int(b) < n_states:
                mat[int(a), int(b)] += 1.0
        mat = mat / mat.sum(axis=1, keepdims=True)
        return [[round(float(x), 5) for x in row] for row in mat]

    inc_dry = build_trans_matrix(valid_tr[valid_tr["rain"] == 0], "inc", "next_inc", 5)
    inc_wet = build_trans_matrix(valid_tr[valid_tr["rain"] == 1], "inc", "next_inc", 5)
    rain_mat = build_trans_matrix(valid_tr, "rain", "next_rain", 2)

    # 3b. Fit ALL circuit & team pit-loss / overtake / SC parameters STRICTLY on TRAIN (zero Val/Test leakage!)
    tr_pits = train_df[(train_df["ActionPit"] == 1) & (train_df["IncidentStatus"] == "Green")]
    overall_green_loss = float(tr_pits["ActualNetPitTimeLoss"].median()) if tr_pits["ActualNetPitTimeLoss"].notna().any() else 22.5
    gp_green_map = tr_pits.groupby("GrandPrix")["ActualNetPitTimeLoss"].median().to_dict()

    # Team pit-stop delta strictly on TRAIN
    tr_pits_copy = tr_pits.copy()
    tr_pits_copy["PitDelta"] = tr_pits_copy["ActualNetPitTimeLoss"] - tr_pits_copy["GrandPrix"].map(gp_green_map).fillna(overall_green_loss)
    team_pit_delta_train = (
        tr_pits_copy.groupby("Team")["PitDelta"]
        .median()
        .clip(-1.5, 2.0)
        .fillna(0.0)
        .round(2)
        .to_dict()
    )

    # Overtake difficulty strictly on TRAIN
    tr_sorted = train_df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"])
    g_tr_ov = tr_sorted.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    non_pit_pass = (
        (tr_sorted["Position"] != g_tr_ov["Position"].shift(1))
        & (tr_sorted["LapNumber"] > 2)
        & (tr_sorted["IsPitInLap"] == 0)
        & (tr_sorted["IsPitOutLap"] == 0)
        & (tr_sorted["IncidentStatus"] == "Green")
    ).astype(int)
    tr_sorted["_npp"] = non_pit_pass
    pr_tr = tr_sorted.groupby("GrandPrix")["_npp"].mean()
    min_pr, max_pr = float(pr_tr.min()), float(pr_tr.max())
    ov_diff_tr = (1.0 - (pr_tr - min_pr) / max(1e-6, max_pr - min_pr)).to_dict()

    # Empirical VSC/SC pit-loss ratios strictly on TRAIN (GapToLeader jump when leader stays out)
    tr_sorted["prev_gl"] = g_tr_ov["GapToLeader"].shift(1)
    tr_sorted["next_gl"] = g_tr_ov["GapToLeader"].shift(-1)
    tr_sorted["gl_jump"] = tr_sorted["next_gl"] - tr_sorted["prev_gl"]
    leader_pit_tr = tr_sorted[tr_sorted["Position"] == 1].set_index(["Year", "GrandPrix", "LapNumber"])["ActionPit"].to_dict()
    tr_sorted["_lp"] = [leader_pit_tr.get((y, gp, ln), 0) for y, gp, ln in zip(tr_sorted["Year"], tr_sorted["GrandPrix"], tr_sorted["LapNumber"])]
    clean_jump_pits = tr_sorted[(tr_sorted["ActionPit"] == 1) & (tr_sorted["Position"] > 1) & (tr_sorted["_lp"] == 0) & (tr_sorted["IsLapped"] == 0)]
    vsc_j = clean_jump_pits[clean_jump_pits["IncidentStatus"] == "VSC"]["gl_jump"].dropna()
    vsc_j = vsc_j[vsc_j.between(2.0, 40.0)]
    sc_j = clean_jump_pits[clean_jump_pits["IncidentStatus"] == "Safety Car"]["gl_jump"].dropna()
    sc_j = sc_j[sc_j.between(2.0, 40.0)]
    vsc_ratio_tr = round(float(np.clip((float(vsc_j.median()) if len(vsc_j) >= 10 else 13.8) / overall_green_loss, 0.50, 0.72)), 3)
    sc_ratio_tr = round(float(np.clip((float(sc_j.median()) if len(sc_j) >= 10 else 10.5) / overall_green_loss, 0.38, 0.60)), 3)

    # 4. Validate pace model MAE on VAL clean green laps
    clean_val = val_df[
        (val_df["IncidentStatus"] == "Green")
        & (val_df["IsPitInLap"] == 0)
        & (val_df["IsPitOutLap"] == 0)
        & (val_df["LapNumber"] > 2)
        & (val_df["Rainfall"] == 0)
        & (val_df["IsDNF"] == 0)
        & (val_df["CleanGreenPaceDelta"].between(-4.0, 6.0))
    ].copy()
    val_drv_base = clean_val.groupby(["Year", "GrandPrix", "Driver"])["CleanGreenPaceDelta"].transform("median")

    # Build train-only circuit metadata (with clean global train fallback for any circuit unseen in TRAIN)
    default_circuit = {
        "TypicalTotalLaps": int(train_df["TotalLaps"].median()),
        "MedianCleanLapTime": round(float(train_df["LapTime"].median()), 3),
        "PitLossGreen": round(overall_green_loss, 2),
        "PitLossVSC": round(overall_green_loss * vsc_ratio_tr, 2),
        "PitLossSC": round(overall_green_loss * sc_ratio_tr, 2),
        "OvertakeDifficulty": 0.50,
        "PirelliHardC": 2,
        "PirelliMediumC": 3,
        "PirelliSoftC": 4,
        "HistoricalSCRatePerLap": round(float((train_df["IncidentStatus"] == "Safety Car").mean()), 4),
        "HistoricalVSCRatePerLap": round(float((train_df["IncidentStatus"] == "VSC").mean()), 4),
        "HistoricalRainLapShare": round(float(train_df["Rainfall"].mean()), 4),
    }

    circuits_dict = {}
    for _, r in circuit_df.iterrows():
        gp_key = str(r["GrandPrix"])
        tr_gp = train_df[train_df["GrandPrix"] == gp_key]
        pl_g = float(gp_green_map.get(gp_key, overall_green_loss))
        if np.isnan(pl_g):
            pl_g = overall_green_loss
        circuits_dict[gp_key] = {
            "TypicalTotalLaps": int(tr_gp["TotalLaps"].mode().iloc[0]) if not tr_gp.empty else int(r["TypicalTotalLaps"]),
            "MedianCleanLapTime": round(float(tr_gp["LapTime"].median()), 3) if not tr_gp.empty else default_circuit["MedianCleanLapTime"],
            "PitLossGreen": round(pl_g, 2),
            "PitLossVSC": round(pl_g * vsc_ratio_tr, 2),
            "PitLossSC": round(pl_g * sc_ratio_tr, 2),
            "OvertakeDifficulty": round(float(ov_diff_tr.get(gp_key, 0.50)), 3),
            "PirelliHardC": int(r["PirelliHardC"]),
            "PirelliMediumC": int(r["PirelliMediumC"]),
            "PirelliSoftC": int(r["PirelliSoftC"]),
            "HistoricalSCRatePerLap": round(float((tr_gp["IncidentStatus"] == "Safety Car").mean()), 4) if not tr_gp.empty else default_circuit["HistoricalSCRatePerLap"],
            "HistoricalVSCRatePerLap": round(float((tr_gp["IncidentStatus"] == "VSC").mean()), 4) if not tr_gp.empty else default_circuit["HistoricalVSCRatePerLap"],
            "HistoricalRainLapShare": round(float(tr_gp["Rainfall"].mean()), 4) if not tr_gp.empty else default_circuit["HistoricalRainLapShare"],
        }

    params_dict = {
        "state_features": STATE_FEATURES,
        "action_names": ACTION_NAMES,
        "feature_mean": [round(float(x), 5) for x in feat_mean],
        "feature_std": [round(float(x), 5) for x in feat_std],
        "vsc_pit_loss_ratio_train": vsc_ratio_tr,
        "sc_pit_loss_ratio_train": sc_ratio_tr,
        "compound_curves": fitted_curves,
        "incident_transition_matrix": inc_dry,
        "incident_transition_matrix_wet": inc_wet,
        "rain_transition_matrix": rain_mat,
        "team_pit_delta": team_pit_delta_train,
        "default_circuit": default_circuit,
        "circuits": circuits_dict,
    }
    sim = EmpiricalSimulatorParams(params_dict)

    preds = [
        sim.tire_pace_delta(int(hc), float(tl), float(tt), 0)[0]
        for hc, tl, tt in zip(clean_val["CompoundHardnessC"], clean_val["TyreLife"], clean_val["TrackTemp"])
    ]
    val_mae = float(np.mean(np.abs((clean_val["CleanGreenPaceDelta"] - val_drv_base).to_numpy() - np.array(preds))))
    params_dict["val_residual_pace_mae_sec"] = round(val_mae, 4)

    SIM_PARAMS_JSON.write_text(json.dumps(params_dict, indent=2), encoding="utf-8")
    print(f"[Simulator] Saved calibrated parameters to {SIM_PARAMS_JSON} (Val residual pace MAE = {val_mae:.3f}s/lap)")
    return EmpiricalSimulatorParams(params_dict)


if __name__ == "__main__":
    calibrate_and_save_simulator_params(force_recompute=True)
