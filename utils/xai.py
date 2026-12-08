"""Minimal Explainable AI (XAI) helpers for Benjamin's DQN (NN/RF) and Victor's RF+RL."""

from __future__ import annotations

import numpy as np
import torch

ACTIONS = ["Stay out", "Pit Soft", "Pit Medium", "Pit Hard"]
VICTOR_COMPOUNDS = {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
VICTOR_INCIDENTS = {"Green": 0, "Yellow flag": 0, "Safety car": 1, "VSC": 2, "Red flag": 1}


def build_victor_obs(
    *,
    lap: int,
    tyre_age: int,
    air_temp: float,
    track_temp: float,
    rain: bool,
    gap_ahead: float,
    gap_behind: float,
    position: int,
    compound: str,
    incident: str,
    used_compounds: list[str] | tuple[str, ...],
) -> tuple[np.ndarray, str | None]:
    # Warn when wet tire is passed since Victor's model only knows dry compounds
    warning = None
    if compound not in VICTOR_COMPOUNDS:
        warning = f"Victor RF+RL only supports dry compounds (mapped {compound} to SOFT)."

    # Derive FIA two-compound rule flag from current + previously used dry tires
    dry_used = {c for c in (compound, *used_compounds) if c in VICTOR_COMPOUNDS}
    obs = np.array(
        [
            float(min(lap, 55)),
            float(min(tyre_age, 55)),
            float(air_temp),
            float(track_temp),
            1.0 if rain else 0.0,
            float(min(gap_ahead, 99.0)),
            float(min(gap_behind, 99.0)),
            float(min(position, 20)),
            float(VICTOR_COMPOUNDS.get(compound, 0)),
            float(VICTOR_INCIDENTS.get(incident, 0)),
            1.0 if len(dry_used) >= 2 else 0.0,
        ],
        dtype=np.float32,
    )
    return obs, warning


def explain_dqn_decision(
    model,
    obs: np.ndarray,
    *,
    rain: bool = False,
    env=None,
    warning: str | None = None,
) -> dict:
    # Read raw Q-values directly from the SB3 Q-network
    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        q_vals = model.q_net(obs_t).squeeze(0).cpu().numpy().astype(float)

    # Compute winning action, runner-up, and scale-invariant confidence (%)
    order = np.argsort(q_vals)[::-1]
    raw_idx, second_idx = int(order[0]), int(order[1])
    margin = float(q_vals[raw_idx] - q_vals[second_idx])
    q_span = float(q_vals[raw_idx] - q_vals[order[-1]])
    confidence_pct = 100.0 * (margin / q_span) if q_span > 1e-9 else 0.0
    pit_advantage = float(np.max(q_vals[1:]) - q_vals[0])

    # Mirror Benjamin's env_v2.py legality & FIA Rule D overrides when env is provided
    final_idx = raw_idx
    override_reason = None
    if env is not None:
        if not env.action_valid(raw_idx):
            final_idx = 0
            override_reason = "Environment blocked pit (final lap or fresh 1-lap tire)."
        elif env._required() and not env._satisfied() and env.t == env.T - 1:
            dry_names = ("SOFT", "MEDIUM", "HARD")
            wanted = dry_names[raw_idx - 1] if (raw_idx > 0 and not rain) else None
            if raw_idx == 0 or wanted in env.dry_used or wanted is None:
                final_idx = next((i + 1 for i, c in enumerate(dry_names) if c not in env.dry_used), 3)
                override_reason = "FIA Rule D enforced mandatory pit on penultimate lap."

    labels = ["Stay out", "Pit Inter (Soft)", "Pit Inter (Med)", "Pit Inter (Hard)"] if rain else ACTIONS
    return {
        "raw_action_idx": raw_idx,
        "final_action_idx": final_idx,
        "raw_action": labels[raw_idx],
        "final_action": labels[final_idx],
        "second_action": labels[second_idx],
        "decision_source": "Rule Override" if override_reason else "Q-Network",
        "override_reason": override_reason,
        "q_values": dict(zip(labels, np.round(q_vals, 3).tolist())),
        "margin": round(margin, 3),
        "confidence_pct": round(confidence_pct, 1),
        "pit_advantage": round(pit_advantage, 3),
        "warning": warning,
    }
