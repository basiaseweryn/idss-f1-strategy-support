import warnings
import numpy as np
import joblib
import gymnasium as gym
from gymnasium import spaces

# COPIE CORRIGEE de RF+RL/f1_env_en.py (phase A, test "drop-in" du simulateur NN).
# Seul changement de logique : le mapping des colonnes d'incident (INCIDENT_COL ci-dessous).
# L'original construisait IncidentStatus_NONE / _SC, absentes de rf_feature_columns.pkl, donc le
# statut de piste n'atteignait jamais le modele (seul _VSC existait).

# Suppress the sklearn warning when predicting with NumPy arrays (much faster for RL)
warnings.filterwarnings("ignore", category=UserWarning)


# index d'incident de l'env -> colonne reelle du vecteur d'entree du simulateur
INCIDENT_COL = {
    "NONE": "IncidentStatus_Green",
    "SC": "IncidentStatus_Safety Car",
    "VSC": "IncidentStatus_VSC",
}


class F1PitStopEnv(gym.Env):
    """
    Gymnasium environment for optimizing F1 pit stop strategies.
    Uses the Random Forest simulator (sim_rf.pkl) to predict the transition
    from lap t to lap t+1.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, sim_path="sim_rf.pkl", cols_path="rf_feature_columns.pkl", total_laps=55):
        super().__init__()

        # 1. Load the RF simulator and set n_jobs=1 for faster predictions in RL
        self.sim_models = joblib.load(sim_path)
        for m in self.sim_models.values():
            m.n_jobs = 1  # Greatly speeds up prediction for one row per lap

        self.feature_cols = joblib.load(cols_path)
        self.col_to_idx = {col: idx for idx, col in enumerate(self.feature_cols)}

        self.total_laps = total_laps

        # Compound and incident mapping
        self.compounds = ["SOFT", "MEDIUM", "HARD"]
        self.incidents = ["NONE", "SC", "VSC"]

        # 2. Action Space (Discrete for DQN)
        # 0: Stay on track (No pit stop)
        # 1: Pit and fit SOFT tyres
        # 2: Pit and fit MEDIUM tyres
        # 3: Pit and fit HARD tyres
        self.action_space = spaces.Discrete(4)

        # 3. Observation Space
        # [LapNumber, TyreLife, AirTemp, TrackTemp, Rainfall,
        #  GapToCarAhead, GapToCarBehind, Position, Compound_idx, Incident_idx, RuleSatisfied]
        low = np.array([1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
        high = np.array([total_laps + 1, total_laps + 1, 50, 70, 1, 99, 99, 20, 2, 2, 1], dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        options = options or {}

        self.lap = 1
        self.tyre_life = 1
        self.air_temp = options.get("air_temp", float(self.np_random.uniform(18, 32)))
        self.track_temp = options.get("track_temp", float(self.np_random.uniform(25, 50)))
        self.rainfall = options.get("rainfall", 0.0)
        self.position = float(options.get("start_position", self.np_random.integers(1, 21)))
        self.gap_ahead = 99.0 if self.position == 1 else float(self.np_random.uniform(0.5, 3.0))
        self.gap_behind = 99.0 if self.position == 20 else float(self.np_random.uniform(0.5, 3.0))
        self.compound_idx = options.get("start_compound_idx", int(self.np_random.integers(0, 3)))
        self.incident_idx = 0  # 0 = No incident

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
            1.0 if len(self.used_compounds) >= 2 else 0.0  # Indicates whether the two-compound rule has been satisfied
        ], dtype=np.float32)

    def _build_rf_input(self, pitted_this_lap):
        """Build the exact input vector expected by sim_rf.pkl, following rf_feature_columns.pkl."""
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
            "PittedThisLap": int(pitted_this_lap)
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
        prev_compounds_count = len(self.used_compounds)
        pitted = action > 0

        # 1. Query the Random Forest simulator to predict what happens on the next lap
        rf_input = self._build_rf_input(pitted_this_lap=pitted)
        next_pos = float(self.sim_models["pos"].predict(rf_input)[0])
        next_ahead = float(self.sim_models["ahead"].predict(rf_input)[0])
        next_behind = float(self.sim_models["behind"].predict(rf_input)[0])

        self.position = float(np.clip(round(next_pos), 1, 20))
        self.gap_ahead = float(np.clip(next_ahead, 0.0, 99.0))
        self.gap_behind = float(np.clip(next_behind, 0.0, 99.0))

        # 2. Update deterministic rules
        self.lap += 1
        if pitted:
            self.compound_idx = action - 1  # 1->SOFT, 2->MEDIUM, 3->HARD
            self.tyre_life = 1
            self.pit_stops_count += 1
            self.used_compounds.add(self.compound_idx)
        else:
            self.tyre_life += 1

        # Stochastic simulation of SC/VSC occurrence (3% per lap)
        rand_inc = self.np_random.random()
        if rand_inc < 0.02:
            self.incident_idx = 1  # SC
        elif rand_inc < 0.03:
            self.incident_idx = 2  # VSC
        else:
            self.incident_idx = 0  # Normal

        # 3. Reward Function
        reward = 0.0

        # Reward for gaining or losing positions
        reward += (prev_position - self.position) * 1.5

        if pitted:
            # Immediate incentive the first time the two-compound rule is satisfied (after lap 5)
            if prev_compounds_count < 2 and len(self.used_compounds) >= 2 and self.lap > 5:
                reward += 20.0
            elif self.incident_idx in (1, 2):
                reward -= 0.5   # Pitting under SC/VSC is much cheaper
            else:
                reward -= 3.0   # Penalizes unnecessary or excessively early additional pit stops

        # Progressive penalty for trying to run on severely worn tyres
        max_life = [22, 32, 42][self.compound_idx]  # SOFT=22, MEDIUM=32, HARD=42 laps
        if self.tyre_life > max_life:
            reward -= 1.5

        terminated = self.lap > self.total_laps
        truncated = False

        if terminated:
            # Strong final reward based on the position at the finish line
            reward += (21.0 - self.position) * 5.0

            # Strong disqualification penalty if at least two different compounds were not used
            if len(self.used_compounds) < 2:
                reward -= 80.0

        info = {
            "position": self.position,
            "pit_stops": self.pit_stops_count,
            "compounds_used": len(self.used_compounds)
        }

        return self._get_obs(), float(reward), terminated, truncated, info