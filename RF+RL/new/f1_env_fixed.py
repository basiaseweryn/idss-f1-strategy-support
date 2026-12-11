import warnings
import numpy as np
import joblib
import gymnasium as gym
from gymnasium import spaces

# Suppress sklearn warnings when predicting with NumPy arrays (faster for RL)
warnings.filterwarnings("ignore", category=UserWarning)

# Mapping between the internal environment state and the exact columns in rf_feature_columns.pkl
INCIDENT_COL = {
    "NONE": "IncidentStatus_Green",
    "SC": "IncidentStatus_Safety Car",
    "VSC": "IncidentStatus_VSC",
    "YELLOW": "IncidentStatus_Yellow Flag",
    "RED": "IncidentStatus_Red Flag",
}


class F1PitStopEnv(gym.Env):
    """
    Gymnasium environment for optimizing F1 pit stop strategies (dry and wet conditions).
    Uses the Random Forest simulator (sim_rf_local.pkl) to predict state transitions
    from lap t to lap t+1.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, sim_path="sim_rf_local.pkl", cols_path="rf_feature_columns.pkl", total_laps=55):
        super().__init__()

        # 1. Load the simulator and force n_jobs=1 for fast step-by-step inference
        self.sim_models = joblib.load(sim_path)
        for m in self.sim_models.values():
            m.n_jobs = 1

        self.feature_cols = joblib.load(cols_path)
        self.col_to_idx = {col: idx for idx, col in enumerate(self.feature_cols)}
        self.total_laps = total_laps

        # 5 tyre compounds and 5 track states (indices 0, 1, 2 preserve compatibility with NONE, SC, VSC)
        self.compounds = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
        self.incidents = ["NONE", "SC", "VSC", "YELLOW", "RED"]

        # 2. Action Space (Discrete for DQN)
        # 0: Stay on track (No pit stop)
        # 1: Pit -> SOFT
        # 2: Pit -> MEDIUM
        # 3: Pit -> HARD
        # 4: Pit -> INTERMEDIATE
        # 5: Pit -> WET
        self.action_space = spaces.Discrete(6)

        # 3. Observation Space (11 features)
        # [LapNumber, TyreLife, AirTemp, TrackTemp, Rainfall,
        #  GapToCarAhead, GapToCarBehind, Position, Compound_idx, Incident_idx, RuleSatisfied]
        low = np.array([1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
        high = np.array([total_laps + 1, total_laps + 1, 50, 70, 1, 99, 99, 20, 4, 4, 1], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.reset()

    def _is_rule_satisfied(self) -> bool:
        """FIA rule: use >= 2 distinct compounds in dry races; exempt if raining or INTER/WET fitted."""
        wet_tyre_used = any(c in (3, 4) for c in self.used_compounds)
        return (len(self.used_compounds) >= 2) or wet_tyre_used or (self.rainfall > 0.5)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}

        self.lap = 1
        self.tyre_life = 1

        # Weather: unless specified in options, 80% dry races and 20% wet races
        if "rainfall" in options:
            self.rainfall = float(options["rainfall"])
        else:
            self.rainfall = 1.0 if self.np_random.random() < 0.20 else 0.0

        if self.rainfall > 0.5:
            self.air_temp = float(options.get("air_temp", self.np_random.uniform(14, 23)))
            self.track_temp = float(options.get("track_temp", self.np_random.uniform(16, 28)))
            default_comp = int(self.np_random.choice([3, 4]))  # INTERMEDIATE or WET
        else:
            self.air_temp = float(options.get("air_temp", self.np_random.uniform(18, 32)))
            self.track_temp = float(options.get("track_temp", self.np_random.uniform(25, 50)))
            default_comp = int(self.np_random.integers(0, 3))  # SOFT, MEDIUM, or HARD

        self.position = float(options.get("start_position", self.np_random.integers(1, 21)))
        self.gap_ahead = 99.0 if self.position == 1 else float(self.np_random.uniform(0.5, 3.0))
        self.gap_behind = 99.0 if self.position == 20 else float(self.np_random.uniform(0.5, 3.0))
        self.compound_idx = int(options.get("start_compound_idx", default_comp))
        self.incident_idx = int(options.get("incident_idx", 0))

        self.used_compounds = {self.compound_idx}
        self.pit_stops_count = 0
        self.start_position = self.position

        return self._get_obs(), {}

    def _get_obs(self):
        return np.array([
            self.lap,
            self.tyre_life,
            self.air_temp,
            self.track_temp,
            self.rainfall,
            self.gap_ahead,
            self.gap_behind,
            self.position,
            self.compound_idx,
            self.incident_idx,
            1.0 if self._is_rule_satisfied() else 0.0,
        ], dtype=np.float32)

    def _build_rf_input(self, pitted_this_lap: bool):
        """Build the exact 23-column feature vector expected by sim_rf_local.pkl."""
        x = np.zeros((1, len(self.feature_cols)), dtype=np.float32)

        num_values = {
            "LapNumber": self.lap,
            "TyreLife": self.tyre_life,
            "AirTemp": self.air_temp,
            "TrackTemp": self.track_temp,
            "Rainfall": self.rainfall,
            "GapToCarAhead": self.gap_ahead,
            "GapToCarBehind": self.gap_behind,
            "Position": self.position,
            "PittedThisLap": int(pitted_this_lap),
        }
        for col, val in num_values.items():
            if col in self.col_to_idx:
                x[0, self.col_to_idx[col]] = val

        comp_col = f"Compound_{self.compounds[self.compound_idx]}"
        if comp_col in self.col_to_idx:
            x[0, self.col_to_idx[comp_col]] = 1.0

        inc_col = INCIDENT_COL[self.incidents[self.incident_idx]]
        if inc_col in self.col_to_idx:
            x[0, self.col_to_idx[inc_col]] = 1.0

        return x

    def step(self, action):
        prev_position = self.position
        was_rule_satisfied = self._is_rule_satisfied()
        pitted = action > 0

        # 1. Query the simulator for the t -> t+1 state transition
        rf_input = self._build_rf_input(pitted_this_lap=pitted)
        next_pos = float(self.sim_models["pos"].predict(rf_input)[0])
        next_ahead = float(self.sim_models["ahead"].predict(rf_input)[0])
        next_behind = float(self.sim_models["behind"].predict(rf_input)[0])

        self.position = float(np.clip(round(next_pos), 1, 20))
        self.gap_ahead = float(np.clip(next_ahead, 0.0, 99.0))
        self.gap_behind = float(np.clip(next_behind, 0.0, 99.0))

        # 2. Update deterministic lap and tyre state
        lap_of_action = self.lap
        self.lap += 1
        if pitted:
            self.compound_idx = int(action) - 1  # 1->SOFT, 2->MEDIUM, 3->HARD, 4->INTER, 5->WET
            self.tyre_life = 1
            self.pit_stops_count += 1
            self.used_compounds.add(self.compound_idx)
        else:
            self.tyre_life += 1

        # 3. Stochastic track incident and weather transitions
        rand_inc = self.np_random.random()
        if rand_inc < 0.020:
            self.incident_idx = 1  # SC
        elif rand_inc < 0.030:
            self.incident_idx = 2  # VSC
        elif rand_inc < 0.045:
            self.incident_idx = 3  # Yellow Flag
        elif rand_inc < 0.048:
            self.incident_idx = 4  # Red Flag
        else:
            self.incident_idx = 0  # Green

        # Small probability of dry <-> wet weather transition during the race (~0.8% per lap)
        if self.np_random.random() < 0.008:
            self.rainfall = 0.0 if self.rainfall > 0.5 else 1.0

        # 4. Reward Function
        reward = 0.0
        reward += (prev_position - self.position) * 1.5

        if pitted:
            # One-time bonus when satisfying the two-compound rule in dry conditions (from lap 6 onward)
            if not was_rule_satisfied and self._is_rule_satisfied() and lap_of_action >= 6:
                reward += 20.0
            elif self.incident_idx in (1, 2, 4):
                reward -= 0.5   # Pitting under SC, VSC, or Red Flag loses significantly less time
            else:
                reward -= 3.0   # Penalize unnecessary or overly early extra pit stops

        # Penalty for using tyres mismatched with current track weather (dry vs wet)
        is_wet_tyre = self.compound_idx in (3, 4)
        if self.rainfall > 0.5 and not is_wet_tyre:
            reward -= 4.0  # Slick tyres on a wet track: severe grip loss
        elif self.rainfall <= 0.5 and is_wet_tyre:
            reward -= 3.5  # Wet tyres on a dry track: overheating and extreme degradation

        # Progressive penalty for exceeding compound useful tyre life
        max_life = [22, 32, 42, 30, 25][self.compound_idx]  # SOFT, MEDIUM, HARD, INTER, WET
        if self.tyre_life > max_life:
            reward -= 1.5

        terminated = self.lap > self.total_laps
        truncated = False

        if terminated:
            # Final reward based on finishing position
            reward += (21.0 - self.position) * 5.0

            # FIA disqualification penalty if dry race ended without using at least 2 distinct compounds
            if not self._is_rule_satisfied():
                reward -= 80.0

        info = {
            "position": self.position,
            "pit_stops": self.pit_stops_count,
            "compounds_used": len(self.used_compounds),
            "rainfall": self.rainfall,
            "compound": self.compounds[self.compound_idx],
            "incident": self.incidents[self.incident_idx],
        }

        return self._get_obs(), float(reward), terminated, truncated, info