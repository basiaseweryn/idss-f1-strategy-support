"""
Shared RL IDSS inference, roadmap rollout, historical replay, and SHAP helpers for Streamlit.

Keeps business logic cleanly separated from the Streamlit UI script (`app/pages/reinforcement_learning_approach.py`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

RL_DIR = Path(__file__).resolve().parent
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from env import COMPOUND_FROM_ACTION, DRY_COMPOUNDS, WET_COMPOUNDS, F1StrategyEnv, prepack_historical_episodes
from models import (
    BatchedShapleyExplainer,
    BehavioralCloningNet,
    DuelingDQNNet,
    MaskableActorCriticNet,
    StrategyPolicySuite,
    make_fixed_heuristic_policy,
)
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

MODELS_DIR = RL_DIR / "models"
ARTIFACTS_DIR = RL_DIR / "artifacts"
CIRCUIT_VECTORS_JSON = RL_DIR / "data" / "circuit_vectors.json"

ACTION_LABELS = {
    0: "Stay out",
    1: "Box now → Soft",
    2: "Box now → Medium",
    3: "Box now → Hard",
    4: "Box now → Intermediate",
    5: "Box now → Wet",
}
ACTION_LABELS_DE = ACTION_LABELS  # Backward-compatible alias

ACTION_SHORT = {
    0: "Stay out",
    1: "Pit Soft",
    2: "Pit Medium",
    3: "Pit Hard",
    4: "Pit Inter",
    5: "Pit Wet",
}

FEATURE_LABELS = {
    "LapsRemaining": "Laps remaining",
    "CircuitOvertakeDifficulty": "Overtaking difficulty",
    "NormalizedPosition": "Current position",
    "CompoundHardnessC": "Tire compound (C1–C5)",
    "TyreLife": "Tire age (laps)",
    "Stint": "Current stint",
    "MandatoryCompoundSatisfied": "FIA Rule D satisfied",
    "CleanGreenPaceDelta": "Lap pace vs. field",
    "LapTimeTrendStint": "Stint degradation (s/lap)",
    "TeamRollingPaceDelta": "Team base pace",
    "GapToCarAhead": "Gap to car ahead",
    "GapToCarBehind": "Gap to car behind",
    "BehindPittedPrevLap": "Car behind pitted (undercut)",
    "ExpectedPitTimeLoss": "Expected pit loss (s)",
    "EstimatedRejoinPosition": "Projected rejoin position",
    "IncidentStatus_Code": "Track status (SC/VSC)",
    "Rainfall": "Rainfall",
    "TrackTemp": "Track temperature",
}
FEATURE_LABELS_DE = FEATURE_LABELS  # Backward-compatible alias

# One-click demo presets (concise labels so all 5 fit cleanly in one horizontal row!)
DEMO_PRESETS: dict[str, dict[str, Any]] = {
    "SC · Worn Tires": {
        "gp": "Australian Grand Prix",
        "team": "McLaren",
        "lap": 25,
        "compound": "SOFT",
        "tyre_life": 21,
        "stint": 1,
        "mandatory_done": False,
        "position": 4,
        "field_size": 20,
        "gap_ahead": 1.4,
        "gap_behind": 2.2,
        "behind_pitted": False,
        "incident": "Safety Car",
        "rainfall": 0,
        "track_temp": 34.0,
        "stint_deg": 2.15,
        "clean_pace": 1.65,
    },
    "Undercut Threat": {
        "gp": "Spanish Grand Prix",
        "team": "Ferrari",
        "lap": 22,
        "compound": "SOFT",
        "tyre_life": 22,
        "stint": 1,
        "mandatory_done": False,
        "position": 5,
        "field_size": 20,
        "gap_ahead": 2.1,
        "gap_behind": 1.1,
        "behind_pitted": True,
        "incident": "Green",
        "rainfall": 0,
        "track_temp": 42.0,
        "stint_deg": 1.95,
        "clean_pace": 1.25,
    },
    "Rain on Slicks": {
        "gp": "British Grand Prix",
        "team": "Mercedes",
        "lap": 28,
        "compound": "MEDIUM",
        "tyre_life": 15,
        "stint": 2,
        "mandatory_done": True,
        "position": 3,
        "field_size": 20,
        "gap_ahead": 1.9,
        "gap_behind": 3.4,
        "behind_pitted": False,
        "incident": "Yellow Flag",
        "rainfall": 1,
        "track_temp": 21.0,
        "stint_deg": 7.50,
        "clean_pace": 6.80,
    },
    "Madrid 2026 (22 Cars)": {
        "gp": "Spanish Grand Prix (Madrid)",
        "team": "Red Bull Racing",
        "lap": 18,
        "compound": "HARD",
        "tyre_life": 6,
        "stint": 2,
        "mandatory_done": True,
        "position": 6,
        "field_size": 22,
        "gap_ahead": 1.1,
        "gap_behind": 4.8,
        "behind_pitted": False,
        "incident": "Green",
        "rainfall": 0,
        "track_temp": 38.0,
        "stint_deg": 0.15,
        "clean_pace": -0.35,
    },
    "Rule D Mandatory": {
        "gp": "Monaco Grand Prix",
        "team": "Aston Martin",
        "lap": 77,
        "compound": "HARD",
        "tyre_life": 45,
        "stint": 1,
        "mandatory_done": False,
        "position": 7,
        "field_size": 20,
        "gap_ahead": 0.9,
        "gap_behind": 1.5,
        "behind_pitted": False,
        "incident": "Green",
        "rainfall": 0,
        "track_temp": 36.0,
        "stint_deg": 2.40,
        "clean_pace": 1.50,
    },
}


def load_rl_bundle() -> dict[str, Any]:
    """Loads simulator params, all three trained PyTorch models, SHAP explainers, and circuit vectors."""
    sim = calibrate_and_save_simulator_params(force_recompute=False)
    n_feat = len(STATE_FEATURES)

    bc_net = BehavioralCloningNet(state_dim=n_feat, n_actions=6, hidden_dim=128)
    bc_net.load_state_dict(torch.load(MODELS_DIR / "bc_policy.pt", map_location="cpu", weights_only=True))
    bc_net.eval()

    dqn_net = DuelingDQNNet(state_dim=n_feat, n_actions=6, hidden_dim=128)
    dqn_net.load_state_dict(torch.load(MODELS_DIR / "dueling_dqn.pt", map_location="cpu", weights_only=True))
    dqn_net.eval()

    ppo_net = MaskableActorCriticNet(state_dim=n_feat, n_actions=6, hidden_dim=128)
    ppo_net.load_state_dict(torch.load(MODELS_DIR / "maskable_ppo.pt", map_location="cpu", weights_only=True))
    ppo_net.eval()

    suite = StrategyPolicySuite(
        bc_net=bc_net,
        dqn_net=dqn_net,
        ppo_net=ppo_net,
        bc_pit_threshold=0.28,
        ensemble_weights=(0.60, 0.30, 0.10),
    )

    bg_obs = np.load(MODELS_DIR / "shap_background.npy")

    rain_idx = STATE_FEATURES.index("Rainfall")
    rain_mean = float(sim.feature_mean[rain_idx])
    rain_std = float(sim.feature_std[rain_idx])

    def _weather_pit_mask(x: torch.Tensor) -> torch.Tensor:
        raw_rain = x[:, rain_idx] * rain_std + rain_mean
        is_wet = raw_rain >= 0.5
        m = torch.zeros((x.shape[0], 6), dtype=torch.bool, device=x.device)
        m[:, 0] = True
        m[~is_wet, 1:4] = True
        m[is_wet, 4:6] = True
        return m

    def dqn_pit_adv_fn(x: torch.Tensor) -> torch.Tensor:
        q_all = dqn_net(x, _weather_pit_mask(x))
        return q_all[:, 1:6].max(dim=-1).values - q_all[:, 0]

    def ppo_pit_adv_fn(x: torch.Tensor) -> torch.Tensor:
        logits, _ = ppo_net(x, _weather_pit_mask(x))
        return logits[:, 1:6].max(dim=-1).values - logits[:, 0]

    explainers = {
        "DDQN": BatchedShapleyExplainer(dqn_pit_adv_fn, bg_obs, seed=42),
        "PPO": BatchedShapleyExplainer(ppo_pit_adv_fn, bg_obs, seed=42),
    }

    circuit_vectors = json.loads(CIRCUIT_VECTORS_JSON.read_text(encoding="utf-8"))
    heuristic_fn = make_fixed_heuristic_policy(sim.feature_mean, sim.feature_std)

    return {
        "sim": sim,
        "suite": suite,
        "explainers": explainers,
        "circuit_vectors": circuit_vectors,
        "heuristic_fn": heuristic_fn,
    }


def load_benchmark_tables() -> dict[str, Any]:
    """Loads precomputed Validation, Holdout Test, Era/Slice, Ablation, Multi-Seed, Surrogate Tree, and Global SHAP."""
    out: dict[str, Any] = {
        "val": pd.read_csv(ARTIFACTS_DIR / "val_benchmark_results.csv"),
        "test": pd.read_csv(ARTIFACTS_DIR / "test_benchmark_results.csv"),
        "slices": pd.read_csv(ARTIFACTS_DIR / "test_era_slice_results.csv"),
        "shap_global": pd.read_csv(ARTIFACTS_DIR / "shap_global_importance.csv"),
    }
    abl_p = ARTIFACTS_DIR / "rl_state_ablation.csv"
    if abl_p.exists():
        out["ablation"] = pd.read_csv(abl_p)
    ms_p = ARTIFACTS_DIR / "multiseed_test_summary.csv"
    if ms_p.exists():
        out["multiseed_test"] = pd.read_csv(ms_p)
    tree_p = ARTIFACTS_DIR / "surrogate_tree_rules.txt"
    if tree_p.exists():
        out["surrogate_tree"] = tree_p.read_text(encoding="utf-8")
    return out


def load_test_episodes(sim: EmpiricalSimulatorParams) -> list[dict[str, Any]]:
    """Pre-packs all 18 unseen holdout test races (2021-2026) for instant replay."""
    df = pd.read_csv(RL_CSV, low_memory=False)
    splits = pd.read_csv(SPLITS_CSV)
    return prepack_historical_episodes(df, splits, split_filter="test", sim_params=sim)


def build_live_state_and_mask(
    sim: EmpiricalSimulatorParams,
    *,
    gp: str,
    team: str,
    lap: int,
    compound: str,
    tyre_life: int,
    stint: int,
    mandatory_done: bool,
    position: int,
    field_size: int,
    gap_ahead: float,
    gap_behind: float,
    behind_pitted: bool,
    incident: str,
    rainfall: int,
    track_temp: float,
    clean_pace_delta: float,
    stint_deg_trend: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Constructs exact 18-feature raw & normalized vectors + FIA-compliant action mask."""
    c_meta = sim.circuits.get(gp, sim.default_circuit)
    total_laps = int(c_meta.get("TypicalTotalLaps", 58))
    lap = int(np.clip(lap, 1, total_laps))
    laps_rem = max(0, total_laps - lap)
    race_prog = lap / max(1, total_laps)
    norm_pos = (position - 1) / max(1, field_size - 1)

    hard_map = {
        "HARD": int(c_meta.get("PirelliHardC", 2)),
        "MEDIUM": int(c_meta.get("PirelliMediumC", 3)),
        "SOFT": int(c_meta.get("PirelliSoftC", 4)),
        "INTERMEDIATE": 6,
        "WET": 7,
    }
    hardness_c = hard_map.get(compound, 3)

    inc_code = INCIDENT_TO_CODE.get(incident, 0)
    team_pit_d = float(sim.team_pit_delta.get(team, 0.0))
    pit_green = float(c_meta.get("PitLossGreen", 22.5))
    if inc_code == 4:
        exp_pit_loss = 0.0
    elif inc_code == 3:
        exp_pit_loss = max(8.0, float(c_meta.get("PitLossSC", 10.0)) + team_pit_d)
    elif inc_code == 2:
        exp_pit_loss = max(8.0, float(c_meta.get("PitLossVSC", 13.8)) + team_pit_d)
    else:
        exp_pit_loss = max(8.0, pit_green + team_pit_d)

    # Estimate rejoin position from typical midfield spacing (~2.4s under Green, ~1.3s compressed under SC)
    spacing = 1.3 if inc_code == 3 else (1.8 if inc_code == 2 else 2.5)
    est_loss_places = int(round(max(0.0, exp_pit_loss - gap_behind * 0.5) / spacing))
    est_rejoin_pos = int(np.clip(position + est_loss_places, position, field_size))

    # Approximate team rolling pace from team pit tier when entered manually
    team_pace_prior = float(np.clip(team_pit_d * 0.28, -0.7, 0.9))

    mand_flag = 1 if (mandatory_done or compound in WET_COMPOUNDS or int(rainfall) == 1) else 0

    ov_diff = float(c_meta.get("OvertakeDifficulty", 0.5))

    raw = np.array(
        [
            float(laps_rem),
            float(ov_diff),
            float(norm_pos),
            float(hardness_c),
            float(max(1, tyre_life)),
            float(max(1, stint)),
            float(mand_flag),
            float(np.clip(clean_pace_delta, -5.0, 10.0)),
            float(np.clip(stint_deg_trend, 0.0, 12.0)),
            float(team_pace_prior),
            float(0.0 if position == 1 else gap_ahead),
            float(99.0 if position >= field_size else gap_behind),
            float(1 if behind_pitted else 0),
            float(exp_pit_loss),
            float(est_rejoin_pos),
            float(inc_code),
            float(int(rainfall)),
            float(track_temp),
        ],
        dtype=np.float32,
    )
    norm_obs = sim.normalize_obs(raw)

    # Exact F1StrategyEnv action mask rules
    mask = np.zeros(6, dtype=bool)
    mask_reason = "All regular pit options available."
    if laps_rem <= 0:
        mask[0] = True
        mask_reason = "Final lap (chequered flag): pit lane closed."
    elif laps_rem == 1 and mand_flag == 0 and int(rainfall) == 0:
        for a_idx, c_name in [(1, "SOFT"), (2, "MEDIUM"), (3, "HARD")]:
            if c_name != compound:
                mask[a_idx] = True
        if not mask.any():
            mask[1:4] = True
        mask_reason = "Penultimate lap & FIA Rule D pending: mandatory pit stop onto a second dry compound enforced."
    else:
        mask[0] = True
        on_wet = compound in WET_COMPOUNDS
        weather_mismatch = (int(rainfall) == 1 and not on_wet) or (int(rainfall) == 0 and on_wet)
        if not weather_mismatch and int(rainfall) == 1 and on_wet and tyre_life < 10:
            mask_reason = "Fresh wet tires (<10 laps): immediate double-stop blocked."
        elif not weather_mismatch and int(rainfall) == 0 and tyre_life <= 2:
            mask_reason = "Fresh dry tires (≤2 laps): immediate double-stop blocked."
        elif int(rainfall) == 1:
            mask[4] = True
            mask[5] = True
            mask_reason = "Rain active: only Intermediate & Wet compounds permitted (slicks blocked)."
        else:
            mask[1] = True
            mask[2] = True
            mask[3] = True
            mask_reason = "Dry track: slicks (Soft/Medium/Hard) permitted (wet tires blocked)."

    context = {
        "total_laps": total_laps,
        "laps_remaining": laps_rem,
        "expected_pit_loss": exp_pit_loss,
        "pit_loss_green": pit_green,
        "est_rejoin_pos": est_rejoin_pos,
        "median_clean_lap": float(c_meta.get("MedianCleanLapTime", 88.5)),
        "overtake_difficulty": float(c_meta.get("OvertakeDifficulty", 0.5)),
        "pirelli_c": (
            int(c_meta.get("PirelliHardC", 2)),
            int(c_meta.get("PirelliMediumC", 3)),
            int(c_meta.get("PirelliSoftC", 4)),
        ),
        "mask_reason": mask_reason,
    }
    return raw, norm_obs, mask, context


def evaluate_live_decision(
    bundle: dict[str, Any],
    raw_obs: np.ndarray,
    norm_obs: np.ndarray,
    mask: np.ndarray,
    primary_model: str = "DDQN",
) -> dict[str, Any]:
    """Runs all 3 policies + consensus + live exact-efficiency SHAP (~10 ms on CPU)."""
    suite: StrategyPolicySuite = bundle["suite"]
    scores = suite.consensus_scores(norm_obs, mask)

    dqn_a = suite.dqn_action(norm_obs, mask)
    ppo_a = suite.ppo_action(norm_obs, mask)
    bc_a = suite.bc_action(norm_obs, mask)
    cons_a = int(scores["consensus_action"])

    primary_map = {
        "DDQN": dqn_a,
        "PPO": ppo_a,
        "Consensus": cons_a,
        "BC": bc_a,
    }
    chosen_action = primary_map.get(primary_model, dqn_a)

    # Binary agreement on Pit vs. Stay Out across the 3 base models
    votes_pit = [int(a > 0) for a in (dqn_a, ppo_a, bc_a)]
    chosen_is_pit = int(chosen_action > 0)
    agreement_count = sum(1 for v in votes_pit if v == chosen_is_pit)

    # Compute live SHAP for DDQN (default/best test model) or PPO
    shap_model_key = "PPO" if primary_model == "PPO" else "DDQN"
    explainer: BatchedShapleyExplainer = bundle["explainers"][shap_model_key]
    phi, base_val, pred_val = explainer.explain_single(norm_obs, n_permutations=36)

    def _fmt_raw_val(feat: str, val: float) -> str:
        if feat == "MandatoryCompoundSatisfied":
            return "Yes" if val >= 0.5 else "No"
        if feat == "Rainfall":
            return "Rain" if val >= 0.5 else "Dry"
        if feat == "BehindPittedPrevLap":
            return "Yes" if val >= 0.5 else "No"
        if feat == "IncidentStatus_Code":
            idx = int(round(val))
            return ["Green", "Yellow", "VSC", "SC", "Red"][max(0, min(4, idx))]
        if feat == "NormalizedPosition":
            return f"Top {int(round(val * 100))}%"
        if feat == "CircuitOvertakeDifficulty":
            return f"{int(round(val * 100))}%"
        if feat == "CompoundHardnessC":
            c = int(round(val))
            return f"C{c}" if c <= 5 else ("Inter" if c == 6 else "Wet")
        if feat in ("LapsRemaining", "TyreLife", "Stint", "EstimatedRejoinPosition"):
            return str(int(round(val)))
        return f"{val:.2f}".rstrip("0").rstrip(".")

    shap_df = pd.DataFrame(
        {
            "Feature": STATE_FEATURES,
            "Label": [FEATURE_LABELS[f] for f in STATE_FEATURES],
            "RawValue": [round(float(raw_obs[i]), 2) for i in range(len(STATE_FEATURES))],
            "DisplayValue": [_fmt_raw_val(STATE_FEATURES[i], float(raw_obs[i])) for i in range(len(STATE_FEATURES))],
            "SHAP": [round(float(phi[i]), 4) for i in range(len(STATE_FEATURES))],
            "AbsSHAP": [round(abs(float(phi[i])), 4) for i in range(len(STATE_FEATURES))],
        }
    ).sort_values("AbsSHAP", ascending=False)

    # Human-friendly plain-English summary of top drivers
    top_pos = shap_df[shap_df["SHAP"] > 0.01].head(2)
    top_neg = shap_df[shap_df["SHAP"] < -0.01].head(2)
    reasons: list[str] = []
    if not top_pos.empty:
        pos_txt = ", ".join(f"**{r.Label}** (`{r.DisplayValue}`)" for r in top_pos.itertuples())
        reasons.append(f"Pushes toward **Pit now**: {pos_txt}.")
    if not top_neg.empty:
        neg_txt = ", ".join(f"**{r.Label}** (`{r.DisplayValue}`)" for r in top_neg.itertuples())
        reasons.append(f"Pushes toward **Stay out**: {neg_txt}.")

    # Action comparison table for ECharts
    action_rows = []
    for a_idx in range(6):
        if not mask[a_idx]:
            continue
        action_rows.append(
            {
                "Action": ACTION_SHORT[a_idx],
                "DDQN (%)": round(100.0 * float(scores["q_probs"][a_idx]), 1),
                "PPO (%)": round(100.0 * float(scores["ppo_probs"][a_idx]), 1),
                "BC (%)": round(100.0 * float(scores["bc_probs"][a_idx]), 1),
                "Consensus (%)": round(100.0 * float(scores["consensus_probs"][a_idx]), 1),
                "DDQN Q": round(float(scores["q_values"][a_idx]), 3),
            }
        )

    return {
        "chosen_action": chosen_action,
        "dqn_action": dqn_a,
        "ppo_action": ppo_a,
        "bc_action": bc_a,
        "consensus_action": cons_a,
        "agreement_count": agreement_count,
        "q_values": scores["q_values"],
        "scores": scores,
        "action_df": pd.DataFrame(action_rows),
        "shap_df": shap_df,
        "shap_model_key": shap_model_key,
        "shap_base": base_val,
        "shap_pred": pred_val,
        "plain_reasons": reasons,
    }


def simulate_forward_roadmap(
    bundle: dict[str, Any],
    *,
    gp: str,
    team: str,
    start_lap: int,
    compound: str,
    tyre_life: int,
    stint: int,
    mandatory_done: bool,
    position: int,
    field_size: int,
    incident_now: str,
    rainfall_now: int,
    track_temp: float,
    primary_model: str = "DDQN",
    shock_type: str = "No event",
    shock_lap: int | None = None,
    forced_first_action: int | None = None,
) -> dict[str, Any]:
    """
    Rolls the selected RL policy forward from the current live state to the chequered flag
    in `F1StrategyEnv` to build a multi-stop stint roadmap (optionally with an injected What-If shock!).
    """
    sim: EmpiricalSimulatorParams = bundle["sim"]
    suite: StrategyPolicySuite = bundle["suite"]
    policy_fn = {
        "DDQN": suite.dqn_action,
        "PPO": suite.ppo_action,
        "Consensus": suite.ensemble_action,
        "BC": suite.bc_action,
    }.get(primary_model, suite.dqn_action)

    env = F1StrategyEnv(sim, episodes=[], mode="stochastic", seed=2026)
    # Build deterministic synthetic grid matched to the user's selected circuit
    c = sim.circuits.get(gp, sim.default_circuit)
    env.reset(seed=2026)
    env.meta = dict(c)
    env.meta["GrandPrix"] = gp
    env.meta["Year"] = 2026
    total_laps = int(c.get("TypicalTotalLaps", 58))
    env.total_laps = total_laps
    env.field_size = int(field_size)
    env.meta["TotalLaps"] = total_laps
    env.meta["FieldSize"] = int(field_size)

    # Clean deterministic baseline weather/incident timeline from start_lap onward
    env.inc_seq = np.zeros(total_laps + 1, dtype=int)
    env.rain_seq = np.zeros(total_laps + 1, dtype=int)
    env.temp_seq = np.full(total_laps + 1, float(track_temp), dtype=float)
    env.inc_seq[start_lap] = INCIDENT_TO_CODE.get(incident_now, 0)
    if env.inc_seq[start_lap] in (2, 3) and start_lap + 1 <= total_laps:
        env.inc_seq[start_lap + 1] = env.inc_seq[start_lap]
    if int(rainfall_now) == 1:
        env.rain_seq[start_lap : min(total_laps + 1, start_lap + 12)] = 1

    # Inject optional What-If shock
    if shock_lap is not None and start_lap <= shock_lap < total_laps:
        if shock_type in ("Safety Car (3 laps)", "Safety Car (3 Runden)"):
            env.inc_seq[shock_lap : min(total_laps + 1, shock_lap + 3)] = 3
        elif shock_type in ("Virtual Safety Car (2 laps)", "Virtual Safety Car (2 Runden)"):
            env.inc_seq[shock_lap : min(total_laps + 1, shock_lap + 2)] = 2
        elif shock_type in ("Rain shower (10 laps)", "Regenschauer (10 Runden)"):
            env.rain_seq[shock_lap : min(total_laps + 1, shock_lap + 10)] = 1
            env.temp_seq[shock_lap:] = np.maximum(17.0, env.temp_seq[shock_lap:] - 5.0)

    base_lt = float(c.get("MedianCleanLapTime", 88.5))
    env.clean_med_seq = np.full(total_laps + 1, base_lt, dtype=float)
    for ln in range(1, total_laps + 1):
        inc_add = {0: 0.0, 1: 1.5, 2: 18.0, 3: 28.0, 4: 0.0}[int(env.inc_seq[ln])]
        rain_add = 9.5 if env.rain_seq[ln] == 1 else 0.0
        env.clean_med_seq[ln] = base_lt - 0.055 * (ln - 1) + inc_add + rain_add

    # Position ego & rivals cleanly around current `position` at `start_lap`
    n_rivals = int(field_size) - 1
    env.rival_cum_times = np.zeros((n_rivals, total_laps + 1), dtype=float)
    env.rival_pitted = np.zeros((n_rivals, total_laps + 1), dtype=int)
    base_cum = float(np.sum(env.clean_med_seq[1 : start_lap + 1]))
    ego_t0 = base_cum + (position - 1) * 2.2
    team_pd = float(sim.team_pit_delta.get(team, 0.0))

    rival_slots = [p for p in range(1, int(field_size) + 1) if p != position]
    for r_i, r_pos in enumerate(rival_slots):
        t_r = base_cum + (r_pos - 1) * 2.2
        r_pace = (r_pos - position) * 0.05
        pit_lap_r = int(round(0.46 * total_laps)) + (r_i % 5 - 2)
        env.rival_cum_times[r_i, start_lap] = t_r
        for ln in range(start_lap + 1, total_laps + 1):
            t_r += env.clean_med_seq[ln] + r_pace
            if ln - 1 == pit_lap_r and ln - 1 >= start_lap:
                env.rival_pitted[r_i, ln - 1] = 1
                t_r += float(c.get("PitLossGreen", 22.5))
            env.rival_cum_times[r_i, ln] = t_r

    env.lap = int(start_lap)
    env.start_pos = int(position)
    env.position = int(position)
    env.ego_cum_time = ego_t0
    env.compound = compound
    env.tyre_life = max(1, int(tyre_life))
    env.stint = max(1, int(stint))
    env.stops_done = max(0, int(stint) - 1)
    env.dry_compounds_used = {compound} if compound in DRY_COMPOUNDS else set()
    if mandatory_done and compound in DRY_COMPOUNDS:
        env.dry_compounds_used.add("HARD" if compound != "HARD" else "MEDIUM")
    env.wet_used = 1 if (compound in WET_COMPOUNDS or int(rainfall_now) == 1) else 0
    env.team_pit_delta = team_pd
    env.team_rolling_pace = float(np.clip(team_pd * 0.28, -0.7, 0.9))
    env.intrinsic_pace = 0.0
    env.pit_history = []

    raw0 = env._compute_raw_state()
    obs = sim.normalize_obs(raw0)
    mask = env.valid_action_mask()

    stints: list[dict[str, Any]] = []
    cur_stint_start = int(start_lap)
    cur_comp = compound
    pit_loss_total_s = 0.0
    first_step = True

    if start_lap < total_laps:
        while True:
            if first_step and forced_first_action is not None and mask[int(forced_first_action)]:
                a = int(forced_first_action)
            else:
                a = int(policy_fn(obs, mask))
                if not mask[a]:
                    a = 0 if mask[0] else int(np.flatnonzero(mask)[0])
            first_step = False
            if a in COMPOUND_FROM_ACTION:
                pit_loss_total_s += float(env._expected_pit_loss(int(env.inc_seq[env.lap])))
                stints.append(
                    {
                        "Stint": len(stints) + 1,
                        "Compound": cur_comp,
                        "StartLap": cur_stint_start,
                        "EndLap": env.lap,
                        "Laps": env.lap - cur_stint_start + 1,
                    }
                )
                cur_comp = COMPOUND_FROM_ACTION[a]
                cur_stint_start = env.lap + 1
            obs, _, done, _, info = env.step(a)
            mask = info["action_mask"]
            if done:
                break

    stints.append(
        {
            "Stint": len(stints) + 1,
            "Compound": cur_comp,
            "StartLap": cur_stint_start,
            "EndLap": total_laps,
            "Laps": max(1, total_laps - cur_stint_start + 1),
        }
    )

    return {
        "stints": stints,
        "pit_stops": list(env.pit_history),
        "projected_final_pos": int(env.position),
        "total_laps": total_laps,
        "final_cum_time": float(env.ego_cum_time),
        "pit_loss_total_s": round(pit_loss_total_s, 1),
    }


def compute_action_counterfactuals(
    bundle: dict[str, Any],
    *,
    gp: str,
    team: str,
    start_lap: int,
    compound: str,
    tyre_life: int,
    stint: int,
    mandatory_done: bool,
    position: int,
    field_size: int,
    incident_now: str,
    rainfall_now: int,
    track_temp: float,
    mask: np.ndarray,
    q_values: np.ndarray,
    primary_model: str = "DDQN",
) -> pd.DataFrame:
    """
    Counterfactual Action Rollout & Seconds Decomposition (XRL):
    Simulates every currently legal action (Stay Out vs. Box Soft/Med/Hard/Inter/Wet)
    to the chequered flag and decomposes total time into Pit Loss vs. Tire/Pace Gain.
    """
    rows = []
    for a_idx in range(6):
        if not mask[a_idx]:
            continue
        rm = simulate_forward_roadmap(
            bundle,
            gp=gp,
            team=team,
            start_lap=start_lap,
            compound=compound,
            tyre_life=tyre_life,
            stint=stint,
            mandatory_done=mandatory_done,
            position=position,
            field_size=field_size,
            incident_now=incident_now,
            rainfall_now=rainfall_now,
            track_temp=track_temp,
            primary_model=primary_model,
            forced_first_action=a_idx,
        )
        rows.append(
            {
                "ActionIdx": a_idx,
                "Aktion": ACTION_SHORT[a_idx],
                "Zielposition": int(rm["projected_final_pos"]),
                "FinalCumTime": float(rm["final_cum_time"]),
                "Boxenverlust_s": float(rm["pit_loss_total_s"]),
                "Stopps_gesamt": len(rm["pit_stops"]),
                "DDQN_Q": round(float(q_values[a_idx]), 2),
            }
        )
    if not rows:
        return pd.DataFrame()
    df_cf = pd.DataFrame(rows)
    best_t = float(df_cf["FinalCumTime"].min())
    stay_row = df_cf[df_cf["ActionIdx"] == 0]
    stay_t = float(stay_row["FinalCumTime"].iloc[0]) if not stay_row.empty else best_t
    stay_pit = float(stay_row["Boxenverlust_s"].iloc[0]) if not stay_row.empty else 0.0

    df_cf["DeltaVsBeste_s"] = (df_cf["FinalCumTime"] - best_t).round(1)
    # Net gain vs Stay Out = (stay_t - action_t); Pace/Traffic gain = Net gain + extra pit loss paid
    df_cf["NettoVsStayOut_s"] = (stay_t - df_cf["FinalCumTime"]).round(1)
    df_cf["ExtraBoxenverlust_s"] = (df_cf["Boxenverlust_s"] - stay_pit).round(1)
    df_cf["ReifenPaceGewinn_s"] = (df_cf["NettoVsStayOut_s"] + df_cf["ExtraBoxenverlust_s"]).round(1)
    return df_cf.sort_values(["Zielposition", "FinalCumTime"]).reset_index(drop=True)


def compute_tipping_points(
    bundle: dict[str, Any],
    *,
    gp: str,
    team: str,
    lap: int,
    compound: str,
    tyre_life: int,
    stint: int,
    mandatory_done: bool,
    position: int,
    field_size: int,
    gap_ahead: float,
    gap_behind: float,
    behind_pitted: bool,
    incident: str,
    rainfall: int,
    track_temp: float,
    chosen_action: int,
    primary_model: str = "DDQN",
) -> list[str]:
    """
    Counterfactual State Sensitivity (Kipp-Punkte):
    Finds minimal realistic changes in TyreLife, Track Status (SC/VSC), Undercut, or Weather
    that flip the policy's Pit vs. Stay-Out recommendation.
    """
    sim: EmpiricalSimulatorParams = bundle["sim"]
    suite: StrategyPolicySuite = bundle["suite"]
    policy_fn = {
        "DDQN": suite.dqn_action,
        "PPO": suite.ppo_action,
        "Consensus": suite.ensemble_action,
        "BC": suite.bc_action,
    }.get(primary_model, suite.dqn_action)

    def _eval_variant(**overrides) -> int:
        params = dict(
            gp=gp,
            team=team,
            lap=lap,
            compound=compound,
            tyre_life=tyre_life,
            stint=stint,
            mandatory_done=mandatory_done,
            position=position,
            field_size=field_size,
            gap_ahead=gap_ahead,
            gap_behind=gap_behind,
            behind_pitted=behind_pitted,
            incident=incident,
            rainfall=rainfall,
            track_temp=track_temp,
        )
        params.update(overrides)
        c_m = sim.circuits.get(params["gp"], sim.default_circuit)
        h_map = {
            "HARD": int(c_m.get("PirelliHardC", 2)),
            "MEDIUM": int(c_m.get("PirelliMediumC", 3)),
            "SOFT": int(c_m.get("PirelliSoftC", 4)),
            "INTERMEDIATE": 6,
            "WET": 7,
        }
        auto_p, auto_d = sim.tire_pace_delta(
            h_map.get(params["compound"], 3),
            float(params["tyre_life"]),
            float(params["track_temp"]),
            int(params["rainfall"]),
        )
        _, n_obs, mk, _ = build_live_state_and_mask(
            sim, **params, clean_pace_delta=float(auto_p), stint_deg_trend=float(auto_d)
        )
        return int(policy_fn(n_obs, mk))

    cur_is_pit = chosen_action > 0
    flips: list[str] = []

    # 1. TyreLife sweep (+1..+24 laps if Stay Out, or -1..-24 laps if Pit)
    if not cur_is_pit:
        for delta_tl in range(1, 25):
            tl_try = tyre_life + delta_tl
            if tl_try > 55:
                break
            a_try = _eval_variant(tyre_life=tl_try)
            if a_try > 0:
                flips.append(
                    f"**Tire age ≥ {tl_try} laps** (+{delta_tl} laps) → flips to **{ACTION_SHORT[a_try]}**"
                )
                break
    else:
        for delta_tl in range(1, min(tyre_life, 25)):
            tl_try = tyre_life - delta_tl
            if tl_try < 1:
                break
            a_try = _eval_variant(tyre_life=tl_try)
            if a_try == 0:
                flips.append(
                    f"**Tire age ≤ {tl_try} laps** (-{delta_tl} laps) → flips to **Stay out**"
                )
                break

    # 2. Track Status trigger (SC / VSC vs. Green)
    if incident == "Green":
        for inc_try in ("VSC", "Safety Car"):
            a_try = _eval_variant(incident=inc_try)
            if (a_try > 0) != cur_is_pit:
                flips.append(f"**{inc_try} deployed** → flips to **{ACTION_SHORT[a_try]}**")
                break
    elif incident in ("VSC", "Safety Car"):
        a_try = _eval_variant(incident="Green")
        if (a_try > 0) != cur_is_pit:
            flips.append(f"**Green flag (no {incident})** → flips to **{ACTION_SHORT[a_try]}**")

    # 3. Undercut trigger
    if not behind_pitted:
        a_try = _eval_variant(behind_pitted=True, gap_behind=min(gap_behind, 1.8))
        if (a_try > 0) != cur_is_pit:
            flips.append(f"**Car behind pits (undercut ≤ 1.8 s)** → flips to **{ACTION_SHORT[a_try]}**")

    # 4. Weather flip trigger
    alt_rain = 0 if int(rainfall) == 1 else 1
    a_try = _eval_variant(rainfall=alt_rain)
    if (a_try > 0) != cur_is_pit:
        w_lbl = "Rain starts" if alt_rain == 1 else "Track dries out"
        flips.append(f"**{w_lbl}** → flips to **{ACTION_SHORT[a_try]}**")

    if not flips:
        flips.append("Decision is **stable** in the current race context (no single trigger flips the call).")
    return flips


def run_historical_replay(
    bundle: dict[str, Any],
    episode: dict[str, Any],
    driver: str,
) -> dict[str, Any]:
    """
    Replays one unseen holdout test race & driver across Real F1, DDQN, PPO, Consensus, and Fixed 1-Stop Heuristic.
    Also records per-lap DDQN & Real states so the Lap Inspector can render live SHAP + vector circuit maps!
    """
    sim: EmpiricalSimulatorParams = bundle["sim"]
    suite: StrategyPolicySuite = bundle["suite"]
    heur_fn = bundle["heuristic_fn"]
    comp_to_act = {"SOFT": 1, "MEDIUM": 2, "HARD": 3, "INTERMEDIATE": 4, "WET": 5}

    configs = [
        ("Real F1 Team", None, True),
        ("Masked Dueling DDQN", suite.dqn_action, False),
        ("Maskable PPO", suite.ppo_action, False),
        ("IDSS Consensus", suite.ensemble_action, False),
        ("1-Stop Heuristic", heur_fn, False),
    ]

    pos_trajectories: dict[str, list[int]] = {}
    summary_rows: list[dict[str, Any]] = []
    stint_plans: dict[str, list[dict[str, Any]]] = {}
    lap_snapshots: dict[int, dict[str, Any]] = {}

    real_pit_map = episode["drv_info"][driver].get("RealPitMap", {})
    real_finish_t = None
    total_laps = int(episode["meta"]["TotalLaps"])

    for label, fn, is_real in configs:
        env = F1StrategyEnv(sim, [episode], mode="historical", seed=12345)
        obs, info = env.reset(options={"episode": episode, "driver": driver})
        positions = [int(env.position)]
        cur_start = 1
        cur_comp = env.compound
        stints: list[dict[str, Any]] = []

        while True:
            mask = info["action_mask"]
            raw_s = info["raw_state"]
            ln = int(env.lap)

            if is_real:
                if ln in real_pit_map:
                    cand = comp_to_act.get(str(real_pit_map[ln]), 3)
                    a = cand if mask[cand] else (0 if mask[0] else int(np.flatnonzero(mask)[0]))
                else:
                    a = 0 if mask[0] else int(np.flatnonzero(mask)[0])
            else:
                a = int(fn(obs, mask))
                if not mask[a]:
                    a = 0 if mask[0] else int(np.flatnonzero(mask)[0])

            # Store full state snapshot on DDQN run for interactive Lap Inspector
            if label == "Masked Dueling DDQN":
                lap_snapshots[ln] = {
                    "raw_obs": raw_s.copy(),
                    "norm_obs": obs.copy(),
                    "mask": mask.copy(),
                    "compound": env.compound,
                    "tyre_life": int(env.tyre_life),
                    "position": int(env.position),
                    "ddqn_action": a,
                    "real_pit_here": real_pit_map.get(ln),
                    "incident": INCIDENT_NAMES[int(env.inc_seq[ln])],
                    "rainfall": int(env.rain_seq[ln]),
                    "expected_pit_loss": float(raw_s[13]),
                    "est_rejoin_pos": int(round(float(raw_s[14]))),
                }

            if a in COMPOUND_FROM_ACTION:
                stints.append(
                    {
                        "Stint": len(stints) + 1,
                        "Compound": cur_comp,
                        "StartLap": cur_start,
                        "EndLap": ln,
                        "Laps": ln - cur_start + 1,
                    }
                )
                cur_comp = COMPOUND_FROM_ACTION[a]
                cur_start = ln + 1

            obs, _, done, _, info = env.step(a)
            positions.append(int(info["position"]))
            if done:
                break

        stints.append(
            {
                "Stint": len(stints) + 1,
                "Compound": cur_comp,
                "StartLap": cur_start,
                "EndLap": total_laps,
                "Laps": max(1, total_laps - cur_start + 1),
            }
        )
        stint_plans[label] = stints
        pos_trajectories[label] = positions

        cum_t = float(info["ego_cum_time"])
        if is_real:
            real_finish_t = cum_t
        fp = int(info["position"])
        pts = 0.0 if info["disqualified"] else F1_POINTS.get(fp, 0.0)
        summary_rows.append(
            {
                "Strategy": label,
                "Grid": int(info["start_pos"]),
                "Finish": fp,
                "Gain": int(info["positions_gained"]),
                "Points": pts,
                "Time vs. Real (s)": round(cum_t - (real_finish_t or cum_t), 1),
                "Stops": int(info["stops_done"]),
                "Pit Laps": ", ".join(f"L{l}→{c[:1]}" for l, c in info["pit_history"]) or "–",
            }
        )

    laps_axis = list(range(1, len(next(iter(pos_trajectories.values()))) + 1))
    pos_df = pd.DataFrame({"Lap": laps_axis, **pos_trajectories})

    # Identify SC/VSC and Rain lap ranges for chart annotations
    inc_seq = episode["inc_seq"]
    rain_seq = episode["rain_seq"]
    sc_laps = [int(i) for i in range(1, total_laps + 1) if inc_seq[i] in (2, 3)]
    rain_laps = [int(i) for i in range(1, total_laps + 1) if rain_seq[i] == 1]

    return {
        "summary_df": pd.DataFrame(summary_rows),
        "pos_df": pos_df,
        "stint_plans": stint_plans,
        "lap_snapshots": lap_snapshots,
        "sc_laps": sc_laps,
        "rain_laps": rain_laps,
        "total_laps": total_laps,
    }
