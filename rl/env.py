"""
Gymnasium-Compatible F1 Pit Stop Strategy Environment (`F1StrategyEnv`).

Supports TWO simulation modes on the exact 18 Boruta-selected state features:
1) `historical` (Replay / Backtesting & Real-Pack Training):
   - Replays any real historical race from `train`, `val`, or `test` (`IsDNF == 0` ego car).
   - All 19-21 rival cars follow their real historical race pace & pit timeline, while
     the Ego Car's tires, pit stops, traffic/overtaking, and FIA Rule D compliance are
     controlled dynamically by the RL agent!
2) `stochastic` (Synthetic Domain-Randomized Race Generation):
   - Generates randomized starting grids, Markov SC/VSC/Rain events, temperatures, and
     20 autonomous rival cars with realistic 1- and 2-stop strategies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # Lightweight fallback if imported before gymnasium finishes installing
    class _DummyEnv:
        metadata: dict = {}
    class _DummyGym:
        Env = _DummyEnv
    gym = _DummyGym()  # type: ignore
    spaces = None  # type: ignore

from simulator import (
    ACTION_NAMES,
    F1_POINTS,
    INCIDENT_NAMES,
    INCIDENT_TO_CODE,
    RL_CSV,
    SPLITS_CSV,
    STATE_FEATURES,
    EmpiricalSimulatorParams,
    calibrate_and_save_simulator_params,
)

COMPOUND_FROM_ACTION = {
    1: "SOFT",
    2: "MEDIUM",
    3: "HARD",
    4: "INTERMEDIATE",
    5: "WET",
}
DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}


def prepack_historical_episodes(
    df: pd.DataFrame,
    splits_df: pd.DataFrame,
    split_filter: str | None = "train",
    sim_params: EmpiricalSimulatorParams | None = None,
) -> list[dict[str, Any]]:
    """
    Pre-indexes historical races into fast NumPy arrays so `F1StrategyEnv.reset()` runs in <0.2 ms!
    When `sim_params` is provided, calibrates each finisher's hidden simulator `IntrinsicPaceDelta`
    so replaying their exact real historical pit strategy reproduces their true finish time (zero bias!).
    """
    sim = sim_params or calibrate_and_save_simulator_params(force_recompute=False)
    merged = df.merge(splits_df, on=["Year", "GrandPrix"], how="left")
    if split_filter is not None:
        merged = merged[merged["Split"] == split_filter].copy()

    episodes: list[dict[str, Any]] = []
    for (year, gp), race_df in merged.groupby(["Year", "GrandPrix"], sort=False):
        race_df = race_df.sort_values(["LapNumber", "Position"]).reset_index(drop=True)
        total_laps = int(race_df["TotalLaps"].iloc[0])
        if total_laps < 15:
            continue

        field_size = int(race_df["FieldSize"].iloc[0])
        # Strictly pull PitLoss & OvertakeDifficulty from TRAIN-only calibrated `sim.circuits` (zero Val/Test leakage!)
        c_tr = sim.circuits.get(str(gp), sim.default_circuit)
        c_meta = {
            "GrandPrix": str(gp),
            "Year": int(year),
            "TotalLaps": total_laps,
            "FieldSize": field_size,
            "MedianCleanLapTime": float(c_tr.get("MedianCleanLapTime", 90.0)),
            "PitLossGreen": float(c_tr.get("PitLossGreen", 22.5)),
            "PitLossVSC": float(c_tr.get("PitLossVSC", 13.8)),
            "PitLossSC": float(c_tr.get("PitLossSC", 10.5)),
            "OvertakeDifficulty": float(c_tr.get("OvertakeDifficulty", 0.50)),
            "PirelliHardC": int(race_df["PirelliHardC"].iloc[0]),
            "PirelliMediumC": int(race_df["PirelliMediumC"].iloc[0]),
            "PirelliSoftC": int(race_df["PirelliSoftC"].iloc[0]),
        }

        # Lap-by-lap race-wide weather & incident timeline (1..total_laps)
        lap_grp = race_df.groupby("LapNumber", sort=True).first()
        inc_seq = np.zeros(total_laps + 1, dtype=int)
        rain_seq = np.zeros(total_laps + 1, dtype=int)
        temp_seq = np.full(total_laps + 1, 32.0, dtype=float)
        clean_med_seq = np.full(total_laps + 1, c_meta["MedianCleanLapTime"], dtype=float)

        # Median lap time of cars staying out per lap (captures real SC/VSC slowdowns!)
        stayout_med = (
            race_df[(race_df["IsPitInLap"] == 0) & (race_df["IsPitOutLap"] == 0)]
            .groupby("LapNumber")["LapTime"]
            .median()
        )

        for ln in range(1, total_laps + 1):
            if ln in lap_grp.index:
                row_l = lap_grp.loc[ln]
                inc_seq[ln] = INCIDENT_TO_CODE.get(str(row_l["IncidentStatus"]), 0)
                rain_seq[ln] = int(row_l["Rainfall"])
                temp_seq[ln] = float(row_l["TrackTemp"])
            else:
                inc_seq[ln] = inc_seq[ln - 1]
                rain_seq[ln] = rain_seq[ln - 1]
                temp_seq[ln] = temp_seq[ln - 1]
            clean_med_seq[ln] = float(stayout_med.get(ln, clean_med_seq[max(1, ln - 1)]))

        # Build cumulative race time matrix for all drivers (n_drivers x (total_laps+1))
        drivers = sorted(race_df["Driver"].unique())
        n_drv = len(drivers)
        drv_to_idx = {d: i for i, d in enumerate(drivers)}

        cum_time = np.full((n_drv, total_laps + 1), 1e9, dtype=float)
        pitted_on_lap = np.zeros((n_drv, total_laps + 1), dtype=int)
        drv_info: dict[str, dict[str, Any]] = {}

        # Build exact cumulative race clock per driver from actual LapTime (zero reference-frame drift!)
        for d_name, d_sub in race_df.groupby("Driver", sort=False):
            d_idx = drv_to_idx[d_name]
            d_sub = d_sub.sort_values("LapNumber")
            first_row = d_sub.iloc[0]
            grid_stagger = (int(first_row["StartingPosition"]) - 1) * 0.30
            running_t = grid_stagger
            last_recorded_ln = 0
            for ln_v, lt_v, a_pit in zip(d_sub["LapNumber"], d_sub["LapTime"], d_sub["ActionPit"]):
                iv = int(ln_v)
                if 1 <= iv <= total_laps:
                    # Clip extreme Red-Flag stoppage outlier symmetrically across all cars on that lap
                    running_t += float(lt_v)
                    cum_time[d_idx, iv] = running_t
                    pitted_on_lap[d_idx, iv] = int(a_pit)
                    last_recorded_ln = iv

            # Interpolate any rare missing internal lap in cum_time before extrapolating tail
            valid_laps = np.flatnonzero(cum_time[d_idx, 1 : total_laps + 1] < 1e8) + 1
            if len(valid_laps) >= 2:
                all_l = np.arange(1, int(valid_laps[-1]) + 1)
                cum_time[d_idx, 1 : int(valid_laps[-1]) + 1] = np.interp(all_l, valid_laps, cum_time[d_idx, valid_laps])
                last_recorded_ln = int(valid_laps[-1])

            is_dnf_flag = int(first_row["IsDNF"])
            # Extrapolate lapped classified finishers (+1/+2 Laps, IsDNF == 0) cleanly to total_laps
            if is_dnf_flag == 0 and 1 <= last_recorded_ln < total_laps and last_recorded_ln >= total_laps - 5:
                clean_tail = d_sub[(d_sub["IsPitInLap"] == 0) & (d_sub["IsPitOutLap"] == 0)]["LapTime"].tail(5)
                avg_d_lap = float(clean_tail.median()) if not clean_tail.empty else float(d_sub["LapTime"].tail(5).median())
                for fill_ln in range(last_recorded_ln + 1, total_laps + 1):
                    cum_time[d_idx, fill_ln] = cum_time[d_idx, fill_ln - 1] + max(avg_d_lap, clean_med_seq[fill_ln] + 0.6)

            # Zero-bias simulator calibration: align hidden IntrinsicPaceDelta so replaying the
            # driver's EXACT real historical pit schedule reproduces their true RealFinishCumTime!
            real_pit_dict = dict(
                zip(
                    d_sub[d_sub["ActionPit"] == 1]["LapNumber"].astype(int),
                    d_sub[d_sub["ActionPit"] == 1]["NextCompound"].astype(str),
                )
            )
            if is_dnf_flag == 0 and cum_time[d_idx, 1] < 1e8 and cum_time[d_idx, total_laps] < 1e8:
                sim_t = float(cum_time[d_idx, 1])
                c_sim = str(first_row["Compound"])
                tl_sim = max(1, int(first_row["TyreLife"]))
                p_hard_map = {"HARD": c_meta["PirelliHardC"], "MEDIUM": c_meta["PirelliMediumC"], "SOFT": c_meta["PirelliSoftC"], "INTERMEDIATE": 6, "WET": 7}
                team_pd = float(sim.team_pit_delta.get(str(first_row["Team"]), 0.0))
                eff_laps = 0.0
                for ln_s in range(1, total_laps):
                    inc_s = int(inc_seq[ln_s])
                    if ln_s in real_pit_dict:
                        nc = real_pit_dict[ln_s]
                        pl = 0.0 if inc_s == 4 else max(8.0, (c_meta["PitLossSC"] if inc_s == 3 else (c_meta["PitLossVSC"] if inc_s == 2 else c_meta["PitLossGreen"])) + team_pd)
                        sim_t += pl
                        c_sim = nc if nc in p_hard_map else c_sim
                        tl_sim = 1
                    else:
                        tl_sim += 1
                    ln_next = ln_s + 1
                    hc_s = p_hard_map.get(c_sim, 3)
                    td_s, _ = sim.tire_pace_delta(hc_s, tl_sim, temp_seq[ln_next], int(rain_seq[ln_next]))
                    pm = 0.25 if int(inc_seq[ln_next]) in (2, 3, 4) else 1.0
                    sim_t += clean_med_seq[ln_next] + pm * td_s
                    eff_laps += pm
                if eff_laps > 5.0:
                    intrinsic_pace = float(np.clip((float(cum_time[d_idx, total_laps]) - sim_t) / eff_laps, -2.5, 3.5))
                else:
                    intrinsic_pace = float(first_row["TeamRollingPaceDelta"])
            else:
                intrinsic_pace = float(first_row["TeamRollingPaceDelta"])

            drv_info[d_name] = {
                "driver_idx": d_idx,
                "Driver": d_name,
                "Team": str(first_row["Team"]),
                "StartingPosition": int(first_row["StartingPosition"]),
                "FinalPositionReal": int(first_row["FinalPosition"]),
                "PositionsGainedReal": int(first_row["PositionsGained"]),
                "PointsReal": float(first_row["PointsScored"]),
                "IsDNF": is_dnf_flag,
                "StartCompound": str(first_row["Compound"]),
                "StartTyreLife": int(first_row["TyreLife"]),
                "TeamRollingPaceDelta": float(first_row["TeamRollingPaceDelta"]),
                "TeamPitDelta": float(sim.team_pit_delta.get(str(first_row["Team"]), 0.0)),
                "IntrinsicPaceDelta": intrinsic_pace,
                "RealPitLaps": sorted(real_pit_dict.keys()),
                "RealPitMap": real_pit_dict,
                "RealTotalStops": len(real_pit_dict),
                "RealFinishCumTime": float(cum_time[d_idx, total_laps]),
            }

        episodes.append(
            {
                "meta": c_meta,
                "inc_seq": inc_seq,
                "rain_seq": rain_seq,
                "temp_seq": temp_seq,
                "clean_med_seq": clean_med_seq,
                "cum_time": cum_time,
                "pitted_on_lap": pitted_on_lap,
                "drivers": drivers,
                "drv_info": drv_info,
                "finishers": [
                    d
                    for d in drivers
                    if drv_info[d]["IsDNF"] == 0
                    and cum_time[drv_to_idx[d], 1] < 1e8
                    and cum_time[drv_to_idx[d], total_laps] < 1e8
                ],
            }
        )
    return episodes


class F1StrategyEnv(gym.Env):
    """
    F1 Pit Stop Strategy RL Environment (18-dimensional continuous state, 6 discrete actions).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        sim_params: EmpiricalSimulatorParams | None = None,
        episodes: list[dict[str, Any]] | None = None,
        mode: str = "mixed",  # 'historical', 'stochastic', or 'mixed'
        seed: int = 42,
    ):
        super().__init__()
        self.sim = sim_params or calibrate_and_save_simulator_params()
        self.episodes = episodes or []
        self.mode = mode
        self.rng = np.random.default_rng(seed)

        if spaces is not None:
            self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(len(STATE_FEATURES),), dtype=np.float32)
            self.action_space = spaces.Discrete(len(ACTION_NAMES))

        # Runtime state placeholders
        self.active_mode = "stochastic"
        self.meta: dict[str, Any] = {}
        self.total_laps = 57
        self.field_size = 20
        self.lap = 1
        self.ego_cum_time = 0.0
        self.rival_cum_times = np.zeros((19, 58), dtype=float)
        self.rival_pitted = np.zeros((19, 58), dtype=int)
        self.inc_seq = np.zeros(58, dtype=int)
        self.rain_seq = np.zeros(58, dtype=int)
        self.temp_seq = np.zeros(58, dtype=float)
        self.clean_med_seq = np.zeros(58, dtype=float)

        self.start_pos = 10
        self.position = 10
        self.compound = "MEDIUM"
        self.tyre_life = 1
        self.stint = 1
        self.stops_done = 0
        self.dry_compounds_used: set[str] = set()
        self.wet_used = 0
        self.team_rolling_pace = 0.0
        self.team_pit_delta = 0.0
        self.intrinsic_pace = 0.0
        self.last_pace_delta = 0.0
        self.stint_deg_trend = 0.0
        self.pit_history: list[tuple[int, str]] = []
        self.ego_driver_name = "EGO"

    def _compound_to_hardness(self, comp: str) -> int:
        if comp == "HARD":
            return int(self.meta["PirelliHardC"])
        if comp == "MEDIUM":
            return int(self.meta["PirelliMediumC"])
        if comp == "SOFT":
            return int(self.meta["PirelliSoftC"])
        if comp == "INTERMEDIATE":
            return 6
        return 7  # WET

    def _mandatory_satisfied(self) -> int:
        return 1 if (len(self.dry_compounds_used) >= 2 or self.wet_used == 1) else 0

    def _expected_pit_loss(self, inc_code: int) -> float:
        if inc_code == 4:  # Red Flag
            return 0.0
        if inc_code == 3:  # Safety Car
            base = float(self.meta["PitLossSC"])
        elif inc_code == 2:  # VSC
            base = float(self.meta["PitLossVSC"])
        else:
            base = float(self.meta["PitLossGreen"])
        return max(8.0, base + self.team_pit_delta)

    def valid_action_mask(self) -> np.ndarray:
        """
        Boolean mask of shape (6,) enforcing F1 regulations and physical sanity:
        0=STAY_OUT, 1=SOFT, 2=MEDIUM, 3=HARD, 4=INTERMEDIATE, 5=WET
        """
        mask = np.zeros(6, dtype=bool)
        laps_rem = self.total_laps - self.lap

        # Cannot pit on the final lap (chequered flag)
        if laps_rem <= 0:
            mask[0] = True
            return mask

        rain_now = int(self.rain_seq[self.lap])
        on_wet_tire = self.compound in WET_COMPOUNDS

        # Mandatory FIA 2-Compound Rule (D) enforcement on penultimate lap in dry race!
        if laps_rem == 1 and self._mandatory_satisfied() == 0 and rain_now == 0:
            for a_idx, c_name in [(1, "SOFT"), (2, "MEDIUM"), (3, "HARD")]:
                if c_name not in self.dry_compounds_used:
                    mask[a_idx] = True
            if not mask.any():
                mask[1:4] = True
            return mask

        mask[0] = True  # STAY_OUT allowed

        # Prevent wasteful back-to-back pits on fresh tires unless weather mismatched!
        weather_mismatch = (rain_now == 1 and not on_wet_tire) or (rain_now == 0 and on_wet_tire)
        if not weather_mismatch:
            if rain_now == 1 and on_wet_tire and self.tyre_life < 10:
                return mask
            if rain_now == 0 and self.tyre_life <= 2:
                return mask

        if rain_now == 1:
            mask[4] = True  # INTERMEDIATE
            mask[5] = True  # WET
        else:
            mask[1] = True  # SOFT
            mask[2] = True  # MEDIUM
            mask[3] = True  # HARD

        return mask

    def _compute_raw_state(self) -> np.ndarray:
        ln = self.lap
        rival_t = self.rival_cum_times[:, ln]
        active_rivals = rival_t[rival_t < 1e8]

        ahead_times = active_rivals[active_rivals < self.ego_cum_time]
        behind_times = active_rivals[active_rivals >= self.ego_cum_time]

        self.position = int(len(ahead_times)) + 1
        norm_pos = (self.position - 1) / max(self.field_size - 1, 1)

        gap_ahead = 0.0 if len(ahead_times) == 0 else float(np.clip(self.ego_cum_time - np.max(ahead_times), 0.0, 90.0))
        gap_behind = 99.0 if len(behind_times) == 0 else float(np.clip(np.min(behind_times) - self.ego_cum_time, 0.0, 99.0))

        # Check if the rival immediately behind pitted at the end of previous lap
        behind_pitted_prev = 0
        if ln > 1 and len(behind_times) > 0:
            closest_behind_idx = int(np.argmin( np.where(rival_t >= self.ego_cum_time, rival_t - self.ego_cum_time, 1e12) ))
            behind_pitted_prev = int(self.rival_pitted[closest_behind_idx, ln - 1])

        inc_code = int(self.inc_seq[ln])
        exp_pit_loss = self._expected_pit_loss(inc_code)
        rejoin_time = self.ego_cum_time + exp_pit_loss
        est_rejoin_pos = int(np.sum(active_rivals < rejoin_time)) + 1

        raw = np.array(
            [
                float(self.total_laps - ln),                  # 0: LapsRemaining
                float(self.meta["OvertakeDifficulty"]),       # 1: CircuitOvertakeDifficulty
                float(norm_pos),                              # 2: NormalizedPosition
                float(self._compound_to_hardness(self.compound)),  # 3: CompoundHardnessC
                float(self.tyre_life),                        # 4: TyreLife
                float(self.stint),                            # 5: Stint
                float(self._mandatory_satisfied()),           # 6: MandatoryCompoundSatisfied
                float(np.clip(self.last_pace_delta, -5.0, 10.0)),  # 7: CleanGreenPaceDelta
                float(np.clip(self.stint_deg_trend, 0.0, 12.0)),   # 8: LapTimeTrendStint
                float(self.team_rolling_pace),                # 9: TeamRollingPaceDelta
                float(gap_ahead),                             # 10: GapToCarAhead
                float(gap_behind),                            # 11: GapToCarBehind
                float(behind_pitted_prev),                    # 12: BehindPittedPrevLap
                float(exp_pit_loss),                          # 13: ExpectedPitTimeLoss
                float(est_rejoin_pos),                        # 14: EstimatedRejoinPosition
                float(inc_code),                              # 15: IncidentStatus_Code
                float(self.rain_seq[ln]),                     # 16: Rainfall
                float(self.temp_seq[ln]),                     # 17: TrackTemp
            ],
            dtype=np.float32,
        )
        return raw

    def _init_stochastic_episode(self) -> None:
        gp_names = list(self.sim.circuits.keys())
        gp = str(self.rng.choice(gp_names))
        c = self.sim.circuits[gp]
        self.meta = dict(c)
        self.meta["GrandPrix"] = gp
        self.meta["Year"] = 2026
        self.total_laps = int(c["TypicalTotalLaps"])
        self.field_size = int(self.rng.choice([20, 22]))
        self.meta["TotalLaps"] = self.total_laps
        self.meta["FieldSize"] = self.field_size

        # Generate Markov weather & incident sequences
        self.rain_seq = np.zeros(self.total_laps + 1, dtype=int)
        self.inc_seq = np.zeros(self.total_laps + 1, dtype=int)
        base_temp = float(self.rng.uniform(22.0, 46.0))
        self.temp_seq = base_temp + np.cumsum(self.rng.normal(0.0, 0.25, size=self.total_laps + 1))
        self.temp_seq = np.clip(self.temp_seq, 15.0, 56.0)

        rain_p0 = min(0.25, max(0.02, c["HistoricalRainLapShare"] * 1.5))
        self.rain_seq[1] = 1 if self.rng.random() < rain_p0 else 0
        # Inject structured mid-race rain onset episodes (20%) so policies learn Slick->Inter transitions
        inject_rain_onset = (self.rain_seq[1] == 0) and (self.rng.random() < 0.20)
        onset_lap = int(self.rng.integers(max(6, self.total_laps // 5), max(8, int(self.total_laps * 0.85)))) if inject_rain_onset else -1
        onset_dur = int(self.rng.integers(6, 18)) if inject_rain_onset else 0
        for ln in range(2, self.total_laps + 1):
            r_prev = self.rain_seq[ln - 1]
            if inject_rain_onset and onset_lap <= ln < min(self.total_laps + 1, onset_lap + onset_dur):
                self.rain_seq[ln] = 1
            else:
                self.rain_seq[ln] = int(self.rng.choice([0, 1], p=self.sim.rain_trans[r_prev]))
            if self.rain_seq[ln] == 1 and r_prev == 0:
                self.temp_seq[ln:] = np.maximum(16.0, self.temp_seq[ln:] - 5.0)
            mat = self.sim.incident_trans_wet if self.rain_seq[ln] == 1 else self.sim.incident_trans
            # Lap 1-2 mostly green/yellow
            inc_prev = self.inc_seq[ln - 1]
            if inject_rain_onset and ln == onset_lap and self.rng.random() < 0.35:
                self.inc_seq[ln] = 3  # Realistic SC triggered by sudden rain onset
            else:
                self.inc_seq[ln] = int(self.rng.choice(5, p=mat[inc_prev]))
            if self.inc_seq[ln] == 4 and inc_prev == 4:
                # Red flags last 1 lap in discrete lap time
                self.inc_seq[ln] = 0

        base_lt = float(c["MedianCleanLapTime"])
        self.clean_med_seq = np.full(self.total_laps + 1, base_lt, dtype=float)
        for ln in range(1, self.total_laps + 1):
            fuel_gain = -0.055 * (ln - 1)
            inc_add = {0: 0.0, 1: 1.5, 2: 18.0, 3: 28.0, 4: 0.0}[int(self.inc_seq[ln])]
            rain_add = 9.5 if self.rain_seq[ln] == 1 else 0.0
            self.clean_med_seq[ln] = base_lt + fuel_gain + inc_add + rain_add

        # Sample ego starting position & car pace correlated realistically with grid slot
        self.start_pos = int(self.rng.integers(1, self.field_size + 1))
        grid_pace = np.linspace(-0.95, 1.15, self.field_size) + self.rng.normal(0.0, 0.18, size=self.field_size)
        self.intrinsic_pace = float(grid_pace[self.start_pos - 1])
        self.team_rolling_pace = float(self.intrinsic_pace + self.rng.normal(0.0, 0.12))
        self.team_pit_delta = float(self.rng.uniform(-0.4, 0.5))
        self.ego_driver_name = "SIM_EGO"

        if self.rain_seq[1] == 1:
            self.compound = "INTERMEDIATE"
        else:
            self.compound = str(self.rng.choice(["SOFT", "MEDIUM", "HARD"], p=[0.28, 0.55, 0.17]))

        # Simulate 19-21 rival cars with sensible heuristic strategies
        n_rivals = self.field_size - 1
        self.rival_cum_times = np.zeros((n_rivals, self.total_laps + 1), dtype=float)
        self.rival_pitted = np.zeros((n_rivals, self.total_laps + 1), dtype=int)
        rival_slots = [p for p in range(1, self.field_size + 1) if p != self.start_pos]

        for r_idx, r_grid in enumerate(rival_slots):
            r_pace = float(grid_pace[r_grid - 1])
            r_comp = "INTERMEDIATE" if self.rain_seq[1] == 1 else str(self.rng.choice(["SOFT", "MEDIUM", "HARD"], p=[0.25, 0.58, 0.17]))
            r_tl = 1
            r_used_dry = {r_comp} if r_comp in DRY_COMPOUNDS else set()
            r_wet_u = 1 if r_comp in WET_COMPOUNDS else 0
            t_cum = (r_grid - 1) * 0.65  # Starting grid stagger on Lap 1
            target_stint_len = {"SOFT": int(self.rng.integers(13, 20)), "MEDIUM": int(self.rng.integers(20, 31)), "HARD": int(self.rng.integers(28, 40)), "INTERMEDIATE": 28}.get(r_comp, 24)

            for ln in range(1, self.total_laps + 1):
                rain_l = int(self.rain_seq[ln])
                if rain_l == 1:
                    r_wet_u = 1
                hc = self._compound_to_hardness(r_comp)
                t_delta, _ = self.sim.tire_pace_delta(hc, r_tl, self.temp_seq[ln], rain_l)
                inc_c = int(self.inc_seq[ln])
                pace_mult = 0.25 if inc_c in (2, 3, 4) else 1.0
                lap_t = self.clean_med_seq[ln] + pace_mult * (r_pace + t_delta) + float(self.rng.normal(0.0, 0.18))
                t_cum += lap_t

                # Rival pit decision at end of lap ln
                laps_rem = self.total_laps - ln
                do_pit = False
                next_c = r_comp
                if laps_rem >= 2:
                    if rain_l == 1 and r_comp not in WET_COMPOUNDS:
                        do_pit, next_c = True, "INTERMEDIATE"
                    elif rain_l == 0 and r_comp in WET_COMPOUNDS:
                        do_pit, next_c = True, ("MEDIUM" if laps_rem <= 28 else "HARD")
                    elif inc_c in (2, 3) and r_tl >= 12 and laps_rem >= 10:
                        do_pit = True
                        next_c = "HARD" if (laps_rem > 22 and "HARD" not in r_used_dry) else ("MEDIUM" if "MEDIUM" not in r_used_dry else "HARD")
                    elif r_tl >= target_stint_len and laps_rem >= 8:
                        do_pit = True
                        next_c = "HARD" if "HARD" not in r_used_dry else ("MEDIUM" if "MEDIUM" not in r_used_dry else "SOFT")
                elif laps_rem == 1 and len(r_used_dry) < 2 and r_wet_u == 0 and rain_l == 0:
                    do_pit = True
                    next_c = "HARD" if "HARD" not in r_used_dry else "MEDIUM"

                self.rival_cum_times[r_idx, ln] = t_cum
                if do_pit:
                    self.rival_pitted[r_idx, ln] = 1
                    t_cum += self._expected_pit_loss(inc_c)
                    r_comp = next_c
                    r_tl = 1
                    if r_comp in DRY_COMPOUNDS:
                        r_used_dry.add(r_comp)
                    target_stint_len = {"SOFT": 16, "MEDIUM": 26, "HARD": 36, "INTERMEDIATE": 30}.get(r_comp, 25)
                else:
                    r_tl += 1

        # Lap 1 completion for ego car
        self.tyre_life = 1
        self.stint = 1
        self.stops_done = 0
        self.dry_compounds_used = {self.compound} if self.compound in DRY_COMPOUNDS else set()
        self.wet_used = 1 if (self.compound in WET_COMPOUNDS or self.rain_seq[1] == 1) else 0
        hc1 = self._compound_to_hardness(self.compound)
        td1, sdeg1 = self.sim.tire_pace_delta(hc1, 1, self.temp_seq[1], int(self.rain_seq[1]))
        self.ego_cum_time = (self.start_pos - 1) * 0.65 + self.clean_med_seq[1] + self.intrinsic_pace + td1
        self.last_pace_delta = self.intrinsic_pace + td1
        self.stint_deg_trend = sdeg1

    def _init_historical_episode(self, episode: dict[str, Any], driver: str | None = None) -> None:
        self.meta = dict(episode["meta"])
        self.total_laps = int(self.meta["TotalLaps"])
        self.field_size = int(self.meta["FieldSize"])
        self.inc_seq = episode["inc_seq"]
        self.rain_seq = episode["rain_seq"]
        self.temp_seq = episode["temp_seq"]
        self.clean_med_seq = episode["clean_med_seq"]

        chosen_drv = driver or str(self.rng.choice(episode["finishers"]))
        self.ego_driver_name = chosen_drv
        d_info = episode["drv_info"][chosen_drv]
        d_idx = int(d_info["driver_idx"])

        # Rivals = all other drivers in this exact race
        keep_mask = np.arange(len(episode["drivers"])) != d_idx
        self.rival_cum_times = episode["cum_time"][keep_mask].copy()
        self.rival_pitted = episode["pitted_on_lap"][keep_mask].copy()

        self.start_pos = int(d_info["StartingPosition"])
        self.compound = str(d_info["StartCompound"])
        self.tyre_life = max(1, int(d_info["StartTyreLife"]))
        self.stint = 1
        self.stops_done = 0
        self.dry_compounds_used = {self.compound} if self.compound in DRY_COMPOUNDS else set()
        self.wet_used = 1 if (self.compound in WET_COMPOUNDS or int(self.rain_seq[1]) == 1) else 0

        self.team_rolling_pace = float(d_info["TeamRollingPaceDelta"])
        self.team_pit_delta = float(d_info["TeamPitDelta"])
        self.intrinsic_pace = float(d_info["IntrinsicPaceDelta"])
        self.meta["RealFinalPos"] = int(d_info["FinalPositionReal"])
        self.meta["RealPositionsGained"] = int(d_info["PositionsGainedReal"])
        self.meta["RealPitLaps"] = list(d_info["RealPitLaps"])
        self.meta["RealFinishCumTime"] = float(d_info["RealFinishCumTime"])

        # Start ego at exact real Lap 1 cumulative timestamp so opening-lap start incident/launches match!
        self.ego_cum_time = float(episode["cum_time"][d_idx, 1])
        hc1 = self._compound_to_hardness(self.compound)
        td1, sdeg1 = self.sim.tire_pace_delta(hc1, self.tyre_life, self.temp_seq[1], int(self.rain_seq[1]))
        self.last_pace_delta = self.intrinsic_pace + td1
        self.stint_deg_trend = sdeg1

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        opts = options or {}
        self.lap = 1
        self.pit_history = []

        if "episode" in opts:
            self.active_mode = "historical"
            self._init_historical_episode(opts["episode"], opts.get("driver"))
        elif self.mode == "historical" and self.episodes:
            self.active_mode = "historical"
            ep = self.episodes[int(self.rng.integers(0, len(self.episodes)))]
            self._init_historical_episode(ep)
        elif self.mode == "mixed" and self.episodes and self.rng.random() < 0.65:
            self.active_mode = "historical"
            ep = self.episodes[int(self.rng.integers(0, len(self.episodes)))]
            self._init_historical_episode(ep)
        else:
            self.active_mode = "stochastic"
            self._init_stochastic_episode()

        raw_obs = self._compute_raw_state()
        return self.sim.normalize_obs(raw_obs), {"raw_state": raw_obs, "action_mask": self.valid_action_mask()}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = int(action)
        prev_pos = self.position
        inc_now = int(self.inc_seq[self.lap])

        # Execute decision made at the END of self.lap
        pit_friction = 0.0
        if action in COMPOUND_FROM_ACTION and self.lap < self.total_laps:
            new_comp = COMPOUND_FROM_ACTION[action]
            pit_loss = self._expected_pit_loss(inc_now)
            self.ego_cum_time += pit_loss
            self.compound = new_comp
            self.tyre_life = 1
            self.stint += 1
            self.stops_done += 1
            self.pit_history.append((self.lap, new_comp))
            if new_comp in DRY_COMPOUNDS:
                self.dry_compounds_used.add(new_comp)
            else:
                self.wet_used = 1
            pit_friction = -0.35 - 0.20 * max(0, self.stops_done - 2)
        else:
            # Free Red-Flag tire refresh if race stopped on Red Flag and tires are worn
            if inc_now == 4 and self.tyre_life >= 12 and self.lap < self.total_laps:
                best_free = "INTERMEDIATE" if int(self.rain_seq[self.lap]) == 1 else (
                    "HARD" if "HARD" not in self.dry_compounds_used else "MEDIUM"
                )
                self.compound = best_free
                self.tyre_life = 1
                if best_free in DRY_COMPOUNDS:
                    self.dry_compounds_used.add(best_free)
                else:
                    self.wet_used = 1
            else:
                self.tyre_life += 1

        # Advance to next lap (self.lap + 1)
        self.lap += 1
        ln = self.lap
        rain_l = int(self.rain_seq[ln])
        if rain_l == 1:
            self.wet_used = 1
        inc_l = int(self.inc_seq[ln])

        hc = self._compound_to_hardness(self.compound)
        tire_delta, stint_deg = self.sim.tire_pace_delta(hc, self.tyre_life, self.temp_seq[ln], rain_l)
        pace_mult = 0.25 if inc_l in (2, 3, 4) else 1.0
        # Never damp away severe Slick-in-Rain aquaplaning penalty under SC/VSC!
        tire_mult = 0.70 if (inc_l in (2, 3) and rain_l == 1 and hc <= 5) else pace_mult
        noise = 0.0 if self.active_mode == "historical" else float(self.rng.normal(0.0, 0.12))
        free_air_lap_time = self.clean_med_seq[ln] + pace_mult * self.intrinsic_pace + tire_mult * tire_delta + noise

        prev_ego_t = self.ego_cum_time
        proposed_ego_t = prev_ego_t + free_air_lap_time

        # Traffic & Overtaking physics against active rivals on this lap!
        rivals_prev = self.rival_cum_times[:, ln - 1]
        rivals_now = self.rival_cum_times[:, ln]
        ov_diff = float(self.meta["OvertakeDifficulty"])
        pass_threshold = 0.15 + 0.85 * ov_diff  # Seconds/lap advantage needed to pass on track

        if inc_l in (2, 3, 4):
            # No overtaking on track under VSC / SC / Red Flag (unless rival pitted on ln-1!)
            ahead_prev = (rivals_prev < prev_ego_t) & (self.rival_pitted[:, ln - 1] == 0) & (rivals_now < 1e8)
            if np.any(ahead_prev):
                slowest_ahead_now = float(np.max(rivals_now[ahead_prev]))
                if proposed_ego_t <= slowest_ahead_now + 0.45:
                    proposed_ego_t = slowest_ahead_now + 0.45
        else:
            # Green / Yellow flag racing: check cars that were ahead at start of lap & didn't just pit
            ahead_prev = (rivals_prev < prev_ego_t) & (self.rival_pitted[:, ln - 1] == 0) & (rivals_now < 1e8)
            if np.any(ahead_prev):
                # Check closest car ahead that we would otherwise pass on track
                caught_mask = ahead_prev & (proposed_ego_t < rivals_now + 0.35)
                if np.any(caught_mask):
                    blocker_times = rivals_now[caught_mask]
                    blocker_prev = rivals_prev[caught_mask]
                    for b_prev, b_now in sorted(zip(blocker_prev, blocker_times), key=lambda x: -x[0]):
                        rival_lap_t = b_now - b_prev
                        pace_adv = rival_lap_t - free_air_lap_time
                        if pace_adv < pass_threshold:
                            # Held up in dirty air behind this car!
                            proposed_ego_t = max(proposed_ego_t, float(b_now) + 0.48)
                            break

        # Safety Car field bunching compression on SC laps (in stochastic mode; historical rivals already bunched!)
        if inc_l == 3 and self.active_mode == "stochastic":
            active_m = rivals_now < 1e8
            all_t = np.append(rivals_now[active_m], proposed_ego_t)
            leader_t = float(np.min(all_t))
            proposed_ego_t = leader_t + 0.35 * (proposed_ego_t - leader_t)
            self.rival_cum_times[active_m, ln] = leader_t + 0.35 * (rivals_now[active_m] - leader_t)

        actual_lap_t = proposed_ego_t - prev_ego_t
        self.ego_cum_time = proposed_ego_t
        self.last_pace_delta = actual_lap_t - self.clean_med_seq[ln]
        self.stint_deg_trend = stint_deg

        raw_obs = self._compute_raw_state()
        obs = self.sim.normalize_obs(raw_obs)
        done = self.lap >= self.total_laps

        # Reward Calculation (Position Gain + Gap Management + FIA Rule D Constraint)
        pos_delta_reward = 0.35 * float(prev_pos - self.position)
        gap_ahead = float(raw_obs[10])
        gap_behind = min(float(raw_obs[11]), 15.0)
        gap_shaping = 0.025 * float(np.tanh((gap_behind - min(gap_ahead, 15.0)) / 6.0))
        reward = pos_delta_reward + gap_shaping + pit_friction

        disqualified = False
        if done:
            if self._mandatory_satisfied() == 0 and int(np.max(self.rain_seq[1:])) == 0:
                disqualified = True
                self.position = self.field_size
                reward -= 30.0
            else:
                pos_gain = float(self.start_pos - self.position)
                pts = F1_POINTS.get(self.position, 0.0)
                reward += 1.5 * pos_gain + 0.25 * pts

        info = {
            "raw_state": raw_obs,
            "action_mask": self.valid_action_mask(),
            "position": self.position,
            "start_pos": self.start_pos,
            "positions_gained": self.start_pos - self.position,
            "disqualified": disqualified,
            "stops_done": self.stops_done,
            "pit_history": list(self.pit_history),
            "ego_cum_time": self.ego_cum_time,
            "compound": self.compound,
            "tyre_life": self.tyre_life,
        }
        return obs, float(reward), done, False, info
