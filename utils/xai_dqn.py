"""Whitebox XAI helpers for DQN (NN and RF pace simulators)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
for _p in (ROOT_DIR, ROOT_DIR / "dqn_sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dqn_sim import advisor as dqn_advisor  # noqa: E402
from dqn_sim import explain as dqn_explain  # noqa: E402
from dqn_sim import loader as dqn_loader  # noqa: E402

ACTIONS = ["Stay out", "Pit Soft", "Pit Medium", "Pit Hard"]
GROUP_LABELS = {
    "tyres": "Tires & wear",
    "rejoin": "Rejoin traffic",
    "gaps": "Gaps ahead / behind",
    "track_status": "Track status / pit loss",
    "stops_rule": "2-compound rule & stops",
    "race_stage": "Race stage",
    "weather": "Weather",
    "position": "Track position",
}


def load_dqn_models() -> dict[str, Any]:
    # Load promoted DQN (NN/RF) models, seeds, and confidence cards read-only
    return {
        "races": dqn_loader.load_races(),
        "pace_nn": dqn_loader.load_pace("nn"),
        "pace_rf": dqn_loader.load_pace("rf"),
        "dqn_nn": dqn_loader.load_dqn("nn"),
        "dqn_rf": dqn_loader.load_dqn("rf"),
        "nn_seeds": dqn_loader.load_seeds("nn"),
        "rf_seeds": dqn_loader.load_seeds("rf"),
        "dqn_conf": dqn_loader.load_confidence_card(),
        "dqn_card": dqn_loader.load_card(),
    }


def _dqn_q_values(model, obs: np.ndarray) -> np.ndarray:
    # Read the 4 raw Q-values directly from the SB3 Q-network
    with torch.no_grad():
        return model.q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).cpu().numpy().astype(float)


def explain_dqn(
    sim_key: str,
    res: dict[str, Any],
    env,
    info: dict[str, Any],
    input_gaps: tuple[float, float],
    *,
    rain: bool,
) -> dict[str, Any]:
    # Read Q-values and check environment rules (invalid pit or FIA Rule D)
    model = res[f"dqn_{sim_key}"]
    seeds = res[f"{sim_key}_seeds"] or [model]
    primary = int(res["dqn_card"].get(sim_key, {}).get("primary_seed", 0))
    primary = primary if primary < len(seeds) else 0
    conf_cfg = res["dqn_conf"].get(sim_key, {})

    obs = env._obs()
    q_vals = _dqn_q_values(seeds[primary], obs)
    env_rain = float(env.R["rain"][min(env.t, env.T)]) >= 0.5
    raw_idx = int(np.argmax(q_vals))
    final_idx, override_reason = raw_idx, None

    if not env.action_valid(raw_idx):
        final_idx = 0
        override_reason = "Environment blocked pit (final lap or 1-lap-old tire)."
    elif env._required() and not env._satisfied() and env.t == env.T - 1:
        dry_names = ("SOFT", "MEDIUM", "HARD")
        wanted = dry_names[raw_idx - 1] if (raw_idx > 0 and not env_rain) else None
        if raw_idx == 0 or wanted in env.dry_used or wanted is None:
            # Match env_v2.py Rule D compound priority (HARD -> MEDIUM -> SOFT)
            forced_name = next((c for c in ("HARD", "MEDIUM", "SOFT") if c not in env.dry_used), "HARD")
            final_idx = dry_names.index(forced_name) + 1
            override_reason = f"FIA Rule D enforced mandatory pit onto {forced_name} on penultimate lap."

    # Reuse official tau-calibrated confidence & counterfactual + occlusion explanation
    tau = float(conf_cfg.get("tau", 1.0))
    ref_raw = conf_cfg.get("reference_obs")
    ref = np.asarray(ref_raw, dtype=np.float32) if ref_raw is not None else None
    conf = dqn_explain.assess(env, seeds, primary, tau)
    expl = dqn_explain.explain(env, seeds, primary, ref)

    conf_pct = 100.0 if override_reason else float(min(round(conf["probability"] * 100.0), 99))
    margin_txt = f" · Q-margin {conf['q_margin']:.2f}" if conf["q_margin"] is not None else ""
    seed_text = f"{conf['votes']}/{conf['n_models']} seeds agree{margin_txt}"

    # Extract 1-line world-model facts (pit loss & rejoin position) before advisor rollout
    inc = int(env.R["inc"][min(env.t, env.T)])
    pit_loss_s = round(float(env._pit_loss(inc)), 1)
    rj_norm, _, _, _ = env._rejoin(inc)
    rejoin_pos = 1 + int(round(rj_norm * max(env.F - 1, 1)))

    # Flag reference-race gap adjustment separately so the UI can show it once across NN & RF
    ref_race = str(info.get("reference", "reference race"))
    notes: list[str] = []
    if rain and not env_rain:
        notes.append("Reference race is dry (model receives rain=0 internally).")
    eff_a, eff_b = float(info.get("effective_gap_ahead", input_gaps[0])), float(info.get("effective_gap_behind", input_gaps[1]))
    gap_parts = []
    if abs(eff_a - input_gaps[0]) > 1.0:
        gap_parts.append(f"gap ahead {input_gaps[0]:.1f} s → {eff_a:.1f} s")
    if abs(eff_b - input_gaps[1]) > 1.0:
        gap_parts.append(f"gap behind {input_gaps[1]:.1f} s → {eff_b:.1f} s")
    gap_adjustment = (
        f"Reference field ({ref_race}): rival spacing fixed — {', '.join(gap_parts)}."
        if gap_parts else None
    )

    # Query DQN advisor roadmap so planned next stop matches the DQN page 1:1
    rec = dqn_advisor.recommend(env, seeds[primary])
    next_in = rec.get("prochain_arret_dans_N_tours")
    roadmap = rec.get("feuille_de_route") or []
    final_label = "Pit Intermediate" if (env_rain and final_idx > 0) else ACTIONS[final_idx]
    next_comp = str(roadmap[0]).split("->")[-1].strip() if roadmap and "->" in str(roadmap[0]) else ""
    if final_idx > 0 or next_in == 0:
        plan_text = f"Box now -> {final_label.replace('Pit ', '')}"
    elif next_in is not None and roadmap:
        plan_text = f"Next stop: {str(roadmap[0]).replace('tour ', 'Lap ')} (in {next_in} lap{'s' if next_in != 1 else ''})"
    else:
        plan_text = "No further stop planned"
    if final_idx == 0 and next_in == 1:
        notes.append("Boxes next lap (live query starts without previous lap-time degradation).")

    # Compute 8-group occlusion effects for the same chosen vs. alternative pair as explain()
    valid = dqn_explain.valid_actions(env)
    chosen_a = dqn_explain.best_action(q_vals, valid)
    driver_effects: dict[str, float] = {}
    driver_pair: tuple[str, str] | None = None
    if len(valid) > 1 and ref is not None:
        alt_a = max((x for x in valid if x > 0), key=lambda x: q_vals[x]) if chosen_a == 0 else 0
        raw_eff = dqn_explain._group_effects(seeds[primary], obs, ref, chosen_a, alt_a)
        driver_effects = {
            GROUP_LABELS.get(k, k): round(float(v), 3)
            for k, v in sorted(raw_eff.items(), key=lambda kv: -kv[1])
        }
        action_names = ["Stay out", "Pit Intermediate", "Pit Intermediate", "Pit Intermediate"] if env_rain else ACTIONS
        driver_pair = (action_names[chosen_a], action_names[alt_a])

    # In rain all 3 pit heads map to Intermediate, so collapse them to one clean Pit Intermediate row
    q_pairs = [("Stay out", float(q_vals[0])), ("Pit Intermediate", float(np.max(q_vals[1:])))] if env_rain else list(zip(ACTIONS, q_vals))
    ranked_q = sorted(q_pairs, key=lambda kv: -kv[1])
    best_q = ranked_q[0][1]
    q_table = [
        {"Rank": f"#{i + 1}", "Action": lbl, "Q-Value": round(float(val), 3), "Gap to #1": round(float(val - best_q), 3)}
        for i, (lbl, val) in enumerate(ranked_q)
    ]

    return {
        "action": final_label,
        "is_pit": final_idx > 0,
        "pit_next_lap": (final_idx == 0 and next_in == 1),
        "next_compound": next_comp,
        "plan_text": plan_text,
        "confidence_pct": conf_pct,
        "seed_text": seed_text,
        "source": "Rule Override" if override_reason else "Q-Network",
        "override_reason": override_reason,
        "q_values": {lbl: round(float(val), 3) for lbl, val in ranked_q},
        "q_table": q_table,
        "driver_effects": driver_effects,
        "driver_pair": driver_pair,
        "why_lines": expl.get("lines", []),
        "env_rain": env_rain,
        "ref_race": ref_race,
        "gap_adjustment": gap_adjustment,
        "pit_loss_s": pit_loss_s,
        "rejoin_pos": rejoin_pos,
        "notes": notes,
    }
