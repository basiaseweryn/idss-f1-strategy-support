"""Minimal Whitebox XAI helpers (Method 1: Local Model Inspection) for DQN (NN/RF), CBR, and RL."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
RL_DIR = ROOT_DIR / "rl"
for _p in (ROOT_DIR, ROOT_DIR / "dqn_sim", RL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dqn_sim import advisor as dqn_advisor  # noqa: E402
from dqn_sim import explain as dqn_explain  # noqa: E402
from dqn_sim import loader as dqn_loader  # noqa: E402
from models import MaskableActorCriticNet  # noqa: E402
from simulator import STATE_FEATURES  # noqa: E402
from ui_helpers import ACTION_SHORT, build_live_state_and_mask, load_rl_bundle  # noqa: E402
from utils.cbr import COMPOUND_ORDER, _find_col, _normalize_incident, retrieve_similar_cases  # noqa: E402
from utils.cbr_settings import effective_weights  # noqa: E402

ACTIONS = ["Stay out", "Pit Soft", "Pit Medium", "Pit Hard"]
DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
INC_TO_RL = {"Safety car": "Safety Car", "Yellow flag": "Yellow Flag", "Red flag": "Red Flag"}


def load_xai_models() -> dict[str, Any]:
    # Load promoted DQN (NN/RF) models, seeds, confidence cards, and RL (Maskable PPO) read-only
    rl_bundle = load_rl_bundle()
    ppo_seeds = []
    for seed in (42, 101, 202):
        path = RL_DIR / "models" / f"maskable_ppo_s{seed}.pt"
        if path.exists():
            net = MaskableActorCriticNet(state_dim=len(STATE_FEATURES), n_actions=6, hidden_dim=128)
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            net.eval()
            ppo_seeds.append(net)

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
        "rl_bundle": rl_bundle,
        "ppo_seeds": ppo_seeds,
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
            final_idx = next((i + 1 for i, c in enumerate(dry_names) if c not in env.dry_used), 3)
            override_reason = "FIA Rule D enforced mandatory pit on penultimate lap."

    # Reuse official tau-calibrated confidence & counterfactual + occlusion explanation from dqn_sim/explain.py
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

    # Flag silent reference-race adjustments so inputs stay transparent
    notes: list[str] = []
    if rain and not env_rain:
        notes.append("Reference race is dry (model receives rain=0 internally).")
    eff_a, eff_b = float(info.get("effective_gap_ahead", input_gaps[0])), float(info.get("effective_gap_behind", input_gaps[1]))
    if abs(eff_a - input_gaps[0]) > 1.0 or abs(eff_b - input_gaps[1]) > 1.0:
        notes.append(f"Gaps adjusted to reference race ({input_gaps[0]:.1f}/{input_gaps[1]:.1f}s -> {eff_a:.1f}/{eff_b:.1f}s).")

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

    labels = ["Stay out", "Pit Inter (S)", "Pit Inter (M)", "Pit Inter (H)"] if env_rain else ACTIONS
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
        "q_values": {k: round(float(v), 3) for k, v in zip(labels, q_vals)},
        "why_lines": expl.get("lines", []),
        "pit_loss_s": pit_loss_s,
        "rejoin_pos": rejoin_pos,
        "notes": notes,
    }


def explain_cbr(
    df: pd.DataFrame,
    query: dict[str, Any],
    weights: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    k: int = 5,
) -> dict[str, Any]:
    # Apply the exact same effective_weights rule as cbr_approach.py (e.g. GapToCarAhead=0 on P1)
    eff_weights = effective_weights(query, weights)
    top_df = retrieve_similar_cases(df, query, eff_weights, bounds, k=k)
    if top_df.empty:
        return {"empty": True, "action": "No match", "is_pit": False, "top1_sim": 0.0, "mean_sim": 0.0}

    # Compute exact additive feature contributions and active weights for Case #1
    inc_col = _find_col(df, ["IncidentStatus", "TrackStatus", "Flag", "Status"])
    q_inc = _normalize_incident(query["IncidentStatus"])
    boost_active = q_inc != "green"
    row1 = top_df.iloc[0]

    raw_sims: list[tuple[str, float, float]] = []
    if eff_weights.get("GrandPrix", 0) > 0:
        raw_sims.append(("GrandPrix", eff_weights["GrandPrix"], float(row1["GrandPrix"] == query["GrandPrix"])))
    if eff_weights.get("IncidentStatus", 0) > 0 and inc_col:
        eff_w = eff_weights["IncidentStatus"] * (3.0 if boost_active else 1.0)
        c_inc = _normalize_incident(row1[inc_col])
        s_inc = 1.0 if c_inc == q_inc else (0.9 if (q_inc in {"sc", "vsc"} and c_inc in {"sc", "vsc"}) else 0.0)
        raw_sims.append(("IncidentStatus", eff_w, s_inc))
    if eff_weights.get("Rainfall", 0) > 0:
        raw_sims.append(("Rainfall", eff_weights["Rainfall"], float(row1["Rainfall"] == query["Rainfall"])))
    if eff_weights.get("Compound", 0) > 0:
        qi, ci = COMPOUND_ORDER.get(query["Compound"], -1), COMPOUND_ORDER.get(row1["Compound"], -1)
        raw_sims.append(("Compound", eff_weights["Compound"], 0.0 if (qi == -1 or ci == -1) else max(0.0, 1.0 - 0.5 * abs(ci - qi))))
    for col in ("RaceProgress", "TyreLife", "TrackTemp", "Position", "GapToCarAhead"):
        w = eff_weights.get(col, 0.0)
        if w > 0 and col in row1.index:
            c_min, c_max = bounds[col]
            qn = float(np.clip((query[col] - c_min) / (c_max - c_min), 0.0, 1.0))
            val = query[col] if pd.isna(row1[col]) else float(row1[col])
            cn = float(np.clip((val - c_min) / (c_max - c_min), 0.0, 1.0))
            raw_sims.append((col, w, 1.0 - abs(qn - cn)))

    w_tot = sum(w for _, w, _ in raw_sims) or 1.0
    contributions = {name: round(100.0 * w * s / w_tot, 1) for name, w, s in raw_sims}
    # Show all active weights including 0.0 features (e.g. GapToCarAhead on P1) and 3x SC boost
    active_weights = {
        feat: round(float(w) * (3.0 if (feat == "IncidentStatus" and boost_active) else 1.0), 1)
        for feat, w in eff_weights.items()
    }

    # Inspect each historical driver's current tire and actual next pit stop (when + to which compound)
    cases, w_pit, w_stay = [], 0.0, 0.0
    comp_votes: dict[str, float] = {}
    next_pit_deltas: list[int] = []
    next_comp_votes: dict[str, float] = {}
    for _, row in top_df.iterrows():
        yr, gp, drv, mlap = int(row["Year"]), str(row["GrandPrix"]), str(row["Driver"]), int(row["LapNumber"])
        sim_pct = float(row["Similarity"])
        cur_comp = str(row["Compound"])
        cur_age = int(row.get("TyreLife", 0)) if pd.notna(row.get("TyreLife")) else 0
        cur_stint = int(row.get("Stint", 1))
        hist = df[(df["Year"] == yr) & (df["GrandPrix"] == gp) & (df["Driver"] == drv)].sort_values("LapNumber")
        next_stints = hist[(hist["LapNumber"] >= mlap) & (hist["Stint"] > cur_stint)] if "Stint" in hist.columns else pd.DataFrame()

        if not next_stints.empty:
            pit_lap = int(next_stints.iloc[0]["LapNumber"])
            new_comp = str(next_stints.iloc[0]["Compound"])
            delta_l = pit_lap - mlap
            pitted_soon = delta_l <= 2
            next_pit_str = f"Lap {pit_lap} -> {new_comp} (+{delta_l}L)"
            next_pit_deltas.append(delta_l)
            next_comp_votes[new_comp] = next_comp_votes.get(new_comp, 0.0) + sim_pct
        else:
            pitted_soon, new_comp, next_pit_str = False, cur_comp, "No more pit"

        if pitted_soon:
            w_pit += sim_pct
            comp_votes[new_comp] = comp_votes.get(new_comp, 0.0) + sim_pct
        else:
            w_stay += sim_pct
        cases.append({
            "Case": f"{yr} {gp} · {drv}",
            "Lap": mlap,
            "Sim (%)": round(sim_pct, 1),
            "Tire": f"{cur_comp} ({cur_age}L)",
            "Next Pit": next_pit_str,
        })

    pit_share = w_pit / ((w_pit + w_stay) or 1.0)
    top1_sim = float(top_df.iloc[0]["Similarity"])
    mean_sim = float(top_df["Similarity"].mean())
    is_pit = pit_share >= 0.5
    best_comp = max(comp_votes, key=comp_votes.get).title() if comp_votes else "Medium"

    if next_pit_deltas:
        med_delta = int(round(float(np.median(next_pit_deltas))))
        top_next_comp = max(next_comp_votes, key=next_comp_votes.get)
        plan_text = f"Typical next pit: +{med_delta}L -> {top_next_comp} ({len(next_pit_deltas)}/{len(cases)} pitted)"
    else:
        plan_text = f"None of top-{len(cases)} pitted again"

    return {
        "empty": False,
        "action": f"Pit {best_comp}" if is_pit else "Stay out",
        "is_pit": is_pit,
        "pit_next_lap": (not is_pit and bool(next_pit_deltas) and int(round(float(np.median(next_pit_deltas)))) == 1),
        "next_compound": max(next_comp_votes, key=next_comp_votes.get) if next_comp_votes else "",
        "plan_text": plan_text,
        "top1_sim": round(top1_sim, 1),
        "mean_sim": round(mean_sim, 1),
        "boost_active": boost_active,
        "active_weights": active_weights,
        "contributions": contributions,
        "cases_df": pd.DataFrame(cases),
    }


def explain_rl(
    res: dict[str, Any],
    *,
    gp: str,
    lap: int,
    compound: str,
    tyre_age: int,
    stops_done: int,
    used_compounds: list[str] | tuple[str, ...],
    position: int,
    gap_ahead: float,
    gap_behind: float,
    incident: str,
    rain: bool,
    track_temp: float,
) -> dict[str, Any]:
    # Build 18-feature RL state with empirical tire degradation from rl/simulator.py
    sim = res["rl_bundle"]["sim"]
    c_meta = sim.circuits.get(gp, sim.default_circuit)
    hard_map = {
        "HARD": int(c_meta.get("PirelliHardC", 2)), "MEDIUM": int(c_meta.get("PirelliMediumC", 3)),
        "SOFT": int(c_meta.get("PirelliSoftC", 4)), "INTERMEDIATE": 6, "WET": 7,
    }
    pace_delta, stint_deg = sim.tire_pace_delta(hard_map.get(compound, 3), float(tyre_age), float(track_temp), 1 if rain else 0)
    dry_used = {c for c in (compound, *used_compounds) if c in DRY_COMPOUNDS}

    raw, norm, mask, meta = build_live_state_and_mask(
        sim, gp=gp, team="Ferrari", lap=lap, compound=compound, tyre_life=tyre_age,
        stint=stops_done + 1, mandatory_done=len(dry_used) >= 2, position=position, field_size=20,
        gap_ahead=gap_ahead, gap_behind=gap_behind, behind_pitted=False,
        incident=INC_TO_RL.get(incident, incident), rainfall=1 if rain else 0, track_temp=track_temp,
        clean_pace_delta=float(pace_delta), stint_deg_trend=float(stint_deg),
    )

    # Read masked PPO action probabilities and check 3-seed agreement (s42, s101, s202)
    xt = torch.as_tensor(norm, dtype=torch.float32).unsqueeze(0)
    mt = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
    ppo_net = res["rl_bundle"]["suite"].ppo_net
    with torch.no_grad():
        logits, _ = ppo_net(xt, mt)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    best_idx = int(np.argmax(probs))

    seed_agree = 0
    for net in res["ppo_seeds"]:
        with torch.no_grad():
            lg, _ = net(xt, mt)
            seed_agree += int((int(torch.argmax(lg, dim=-1).item()) > 0) == (best_idx > 0))
    n_seeds = max(1, len(res["ppo_seeds"]))

    masked_list = [ACTION_SHORT[a] for a in range(6) if not mask[a]]
    return {
        "action": ACTION_SHORT[best_idx],
        "is_pit": best_idx > 0,
        "plan_text": f"Pit loss: {float(raw[STATE_FEATURES.index('ExpectedPitTimeLoss')]):.1f} s · Rejoin P{int(raw[STATE_FEATURES.index('EstimatedRejoinPosition')])}",
        "confidence_pct": round(float(probs[best_idx] * 100.0), 1),
        "seed_text": f"{seed_agree}/{n_seeds} seeds agree",
        "probs": {ACTION_SHORT[a]: round(float(probs[a] * 100.0), 1) for a in range(6) if mask[a]},
        "masked_actions": masked_list,
        "mask_reason": meta["mask_reason"],
    }
