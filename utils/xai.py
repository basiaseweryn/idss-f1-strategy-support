"""Scientific Explainable AI (XAI) engine for Benjamin (DQN NN/RF), CBR, and Our RL."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support
from sklearn.tree import DecisionTreeClassifier, export_text
from stable_baselines3 import DQN

ROOT_DIR = Path(__file__).resolve().parents[1]
RL_DIR = ROOT_DIR / "rl"
for _p in (ROOT_DIR, ROOT_DIR / "dqn_sim", RL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dqn_sim import advisor as dqn_advisor  # noqa: E402
from dqn_sim import live as dqn_live  # noqa: E402
from dqn_sim import simdata as sd  # noqa: E402
from models import DuelingDQNNet, MaskableActorCriticNet  # noqa: E402
from simulator import STATE_FEATURES  # noqa: E402
from ui_helpers import ACTION_SHORT, build_live_state_and_mask, load_rl_bundle, simulate_forward_roadmap  # noqa: E402
from utils.cbr import COMPOUND_ORDER, _find_col, _normalize_incident, retrieve_similar_cases  # noqa: E402

ACTIONS_4 = ["Stay out", "Pit Soft", "Pit Medium", "Pit Hard"]
DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
INC_TO_RL = {"Safety car": "Safety Car", "Yellow flag": "Yellow Flag", "Red flag": "Red Flag"}
SURROGATE_FEATURES = [
    "Lap", "RaceProgress", "Position", "IsSoft", "IsHard", "TireAge",
    "StopsDone", "HasTwoCompounds", "GapAhead", "GapBehind", "IsSC_or_VSC",
]
SHAP_LEVERS = ["Lap", "Tire Age", "Compound", "Track Status", "Position", "Stops & Rule D", "Gaps", "Track Temp"]
CACHE_PATH = ROOT_DIR / "utils" / "xai_calibration_cache.json"


def _ecdf_pct(value: float, quantiles: list[float] | None) -> float:
    # Map scalar margin to empirical 0-100 percentile rank
    if not quantiles:
        return 50.0
    q_arr = np.asarray(quantiles, dtype=float)
    return float(np.clip(np.searchsorted(q_arr, value, side="right") / len(q_arr) * 100.0, 0.0, 100.0))


def _q_values(model, obs: np.ndarray) -> np.ndarray:
    # Run single-state forward pass on SB3 Q-network
    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return model.q_net(obs_t).squeeze(0).cpu().numpy().astype(float)


def _effective_benjamin_action(q_vals: np.ndarray, env) -> tuple[int, str | None]:
    # Apply Benjamin's exact env_v2 legality and penultimate-lap FIA Rule D override
    raw_idx = int(np.argmax(q_vals))
    if env is None:
        return raw_idx, None
    env_rain = float(env.R["rain"][min(env.t, env.T)]) >= 0.5
    if not env.action_valid(raw_idx):
        return 0, "Environment blocked pit (final lap or fresh 1-lap tire)."
    if env._required() and not env._satisfied() and env.t == env.T - 1:
        dry_names = ("SOFT", "MEDIUM", "HARD")
        wanted = dry_names[raw_idx - 1] if (raw_idx > 0 and not env_rain) else None
        if raw_idx == 0 or wanted in env.dry_used or wanted is None:
            forced = next((i + 1 for i, c in enumerate(dry_names) if c not in env.dry_used), 3)
            return forced, "FIA Rule D enforced mandatory pit on penultimate lap."
    return raw_idx, None


def _collapse_actions(q_vals: np.ndarray, valid_mask: list[bool], collapse_rain: bool) -> tuple[list[str], list[float], list[int]]:
    # Group identical rain pit heads (1,2,3 -> INTERMEDIATE) when rain=1
    if collapse_rain:
        pit_valid = [a for a in (1, 2, 3) if valid_mask[a]]
        labels, vals, idxs = ["Stay out"], [float(q_vals[0])], [0]
        if pit_valid:
            best_pit = max(pit_valid, key=lambda a: q_vals[a])
            labels.append("Pit Intermediate")
            vals.append(float(q_vals[best_pit]))
            idxs.append(best_pit)
        return labels, vals, idxs

    labels, vals, idxs = [], [], []
    for i, name in enumerate(ACTIONS_4):
        if valid_mask[i]:
            labels.append(name)
            vals.append(float(q_vals[i]))
            idxs.append(i)
    return labels, vals, idxs


def _rl_state_with_physics(
    sim,
    *,
    gp: str,
    lap: int,
    compound: str,
    tyre_age: int,
    stops_done: int,
    mandatory_done: bool,
    position: int,
    gap_ahead: float,
    gap_behind: float,
    incident: str,
    rain: bool,
    track_temp: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    # Compute empirical tire pace & stint degradation directly from rl/simulator.py
    c_meta = sim.circuits.get(gp, sim.default_circuit)
    hard_map = {
        "HARD": int(c_meta.get("PirelliHardC", 2)), "MEDIUM": int(c_meta.get("PirelliMediumC", 3)),
        "SOFT": int(c_meta.get("PirelliSoftC", 4)), "INTERMEDIATE": 6, "WET": 7,
    }
    pace_delta, stint_deg = sim.tire_pace_delta(hard_map.get(compound, 3), float(tyre_age), float(track_temp), 1 if rain else 0)
    return build_live_state_and_mask(
        sim, gp=gp, team="Ferrari", lap=lap, compound=compound, tyre_life=tyre_age,
        stint=stops_done + 1, mandatory_done=mandatory_done, position=position, field_size=20,
        gap_ahead=gap_ahead, gap_behind=gap_behind, behind_pitted=False,
        incident=INC_TO_RL.get(incident, incident), rainfall=1 if rain else 0, track_temp=track_temp,
        clean_pace_delta=float(pace_delta), stint_deg_trend=float(stint_deg),
    )


def load_xai_resources() -> dict[str, Any]:
    # Load read-only Benjamin models/seeds and our multi-seed RL bundle
    from dqn_sim import loader as dqn_loader

    nn_seeds = [DQN.load(p, device="cpu") for p in sorted((ROOT_DIR / "dqn_sim" / "experiments" / "runs").glob("dqn_nn_rj_s*/best_model.zip"))]
    rf_seeds = [DQN.load(p, device="cpu") for p in sorted((ROOT_DIR / "dqn_sim" / "experiments" / "runs").glob("dqn_rf_rj_s*/best_model.zip"))]

    rl_bundle = load_rl_bundle()
    n_feat = len(STATE_FEATURES)
    our_ppo_seeds, our_ddqn_seeds = [], []
    for s in (42, 101, 202):
        ppo_p, dqn_p = RL_DIR / "models" / f"maskable_ppo_s{s}.pt", RL_DIR / "models" / f"dueling_dqn_s{s}.pt"
        if ppo_p.exists():
            net = MaskableActorCriticNet(state_dim=n_feat, n_actions=6, hidden_dim=128)
            net.load_state_dict(torch.load(ppo_p, map_location="cpu", weights_only=True))
            net.eval()
            our_ppo_seeds.append(net)
        if dqn_p.exists():
            net = DuelingDQNNet(state_dim=n_feat, n_actions=6, hidden_dim=128)
            net.load_state_dict(torch.load(dqn_p, map_location="cpu", weights_only=True))
            net.eval()
            our_ddqn_seeds.append(net)

    return {
        "races": dqn_loader.load_races(),
        "pace_nn": dqn_loader.load_pace("nn"),
        "pace_rf": dqn_loader.load_pace("rf"),
        "dqn_nn": dqn_loader.load_dqn("nn"),
        "dqn_rf": dqn_loader.load_dqn("rf"),
        "nn_seeds": nn_seeds,
        "rf_seeds": rf_seeds,
        "rl_bundle": rl_bundle,
        "our_ppo_seeds": our_ppo_seeds,
        "our_ddqn_seeds": our_ddqn_seeds,
    }


def _fit_surrogate_summary(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray, max_depth: int = 3) -> dict[str, Any]:
    # Fit out-of-sample surrogate tree with sqrt class weights and plain-English rules
    classes, counts = np.unique(y_tr, return_counts=True)
    n_tot, n_cls = len(y_tr), max(1, len(classes))
    class_weight = {int(c): float(np.sqrt(n_tot / (n_cls * cnt))) for c, cnt in zip(classes, counts)}
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=20, class_weight=class_weight, random_state=42)
    tree.fit(x_tr, y_tr)
    pred = tree.predict(x_va)

    overall_fid = float(np.mean(pred == y_va) * 100.0)
    _, maj_cnts = np.unique(y_va, return_counts=True)
    maj_base = float(np.max(maj_cnts) / len(y_va) * 100.0)
    bal_acc = float(balanced_accuracy_score(y_va, pred) * 100.0)

    y_bin, p_bin = (y_va > 0).astype(int), (pred > 0).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_bin, p_bin, average="binary", zero_division=0)
    names = [ACTIONS_4[c] if c < len(ACTIONS_4) else f"Act {c}" for c in tree.classes_]
    rules = export_text(tree, feature_names=SURROGATE_FEATURES, class_names=names, decimals=1)
    for col, false_txt, true_txt in (
        ("IsSoft", "Tire != Soft", "Tire == Soft"),
        ("IsHard", "Tire != Hard", "Tire == Hard"),
        ("HasTwoCompounds", "Rule D pending (1 dry comp)", "Rule D satisfied (2+ comps)"),
        ("IsSC_or_VSC", "Track is Green", "Track is SC/VSC"),
    ):
        rules = rules.replace(f"{col} <= 0.5", false_txt).replace(f"{col} >  0.5", true_txt)

    pit_f1_pct = round(float(f1 * 100.0), 1)
    return {
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
        "overall_fidelity": round(overall_fid, 1), "majority_baseline": round(maj_base, 1),
        "balanced_accuracy": round(bal_acc, 1), "pit_rate_true": round(float(y_bin.mean() * 100.0), 1),
        "pit_precision": round(float(prec * 100.0), 1), "pit_recall": round(float(rec * 100.0), 1),
        "pit_f1": pit_f1_pct, "reliable": pit_f1_pct >= 25.0, "rules_text": rules,
    }


def load_or_build_calibration(res: dict[str, Any], force: bool = False) -> dict[str, Any]:
    # Reuse cached v3 calibration JSON for instant startup (<50 ms)
    if CACHE_PATH.exists() and not force:
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if cached.get("version") == 3:
            return cached

    splits_df = pd.read_csv(RL_DIR / "data" / "master_race_splits_70_15_15.csv")
    split_map = {(int(r.Year), str(r.GrandPrix)): str(r.Split) for r in splits_df.itertuples()}
    df = pd.read_csv(ROOT_DIR / "data" / "f1_race_states_combined_2021_2026.csv", low_memory=False)
    df["Split"] = [split_map.get((int(y), str(g)), "other") for y, g in zip(df["Year"], df["GrandPrix"])]

    valid_gps = {r["gp"] for r in res["races"]}
    df = df[df["GrandPrix"].isin(valid_gps) & df["Compound"].isin(DRY_COMPOUNDS) & (df["LapNumber"] >= 3)].copy()

    train_df = df[df["Split"] == "training"].sample(n=min(1200, int((df["Split"] == "training").sum())), random_state=42)
    val_df = df[df["Split"] == "validation"].sample(n=min(700, int((df["Split"] == "validation").sum())), random_state=42)

    inc_map = {"Green": "Green", "Clear": "Green", "Yellow Flag": "Yellow flag", "VSC": "VSC", "Virtual Safety Car": "VSC", "Safety Car": "Safety car", "Red Flag": "Red flag"}
    sim_rl = res["rl_bundle"]["sim"]
    ppo_net = res["rl_bundle"]["suite"].ppo_net
    ddqn_net = res["rl_bundle"]["suite"].dqn_net

    def _eval_split(sub: pd.DataFrame, collect_ecdf: bool) -> dict[str, Any]:
        x_rows = []
        y_out = {"benjamin_nn": [], "benjamin_rf": [], "our_ppo": []}
        pit_m = {"benjamin_nn": [], "benjamin_rf": [], "our_ddqn": []}
        comp_m = {"benjamin_nn": [], "benjamin_rf": [], "our_ddqn": []}

        for row in sub.itertuples():
            gp, lap = str(row.GrandPrix), int(row.LapNumber)
            age = int(max(1, getattr(row, "TyreLife", 10)))
            pos = int(np.clip(getattr(row, "Position", 10), 1, 20))
            comp = str(row.Compound)
            inc = inc_map.get(str(getattr(row, "IncidentStatus", "Green")), "Green")
            gap_a = float(np.clip(getattr(row, "GapToCarAhead", 2.0) or 2.0, 0.0, 30.0))
            gap_b = float(np.clip(getattr(row, "GapToCarBehind", 2.0) or 2.0, 0.0, 30.0))
            ttemp = float(getattr(row, "TrackTemp", 32.0) or 32.0)
            stint = int(max(1, getattr(row, "Stint", 1)))
            stops = max(0, stint - 1)
            used = ("MEDIUM",) if (stops > 0 and comp != "MEDIUM") else (("HARD",) if stops > 0 else ())

            sc = dqn_live.Scenario(
                circuit=gp, lap=max(2, lap), compound=comp, tyre_age=age, position=pos,
                gap_ahead=gap_a, gap_behind=gap_b, incident=inc, rain=False, track_temp=ttemp,
                start_pos=pos, compounds_used=used, stops_done=stops,
            )
            env_nn, _ = dqn_live.build_env(sc, res["races"], res["pace_nn"])
            env_rf, _ = dqn_live.build_env(sc, res["races"], res["pace_rf"])
            q_nn, q_rf = _q_values(res["dqn_nn"], env_nn._obs()), _q_values(res["dqn_rf"], env_rf._obs())
            act_nn, _ = _effective_benjamin_action(q_nn, env_nn)
            act_rf, _ = _effective_benjamin_action(q_rf, env_rf)

            _, norm_rl, mask_rl, _ = _rl_state_with_physics(
                sim_rl, gp=gp, lap=lap, compound=comp, tyre_age=age, stops_done=stops,
                mandatory_done=stops > 0, position=pos, gap_ahead=gap_a, gap_behind=gap_b,
                incident=inc, rain=False, track_temp=ttemp,
            )
            with torch.no_grad():
                xt = torch.as_tensor(norm_rl, dtype=torch.float32).unsqueeze(0)
                mt = torch.as_tensor(mask_rl, dtype=torch.bool).unsqueeze(0)
                logits, _ = ppo_net(xt, mt)
                ppo_act = int(torch.argmax(logits, dim=-1).item())
                q_our = ddqn_net(xt, mt).squeeze(0).cpu().numpy().astype(float)

            total_laps = int(env_nn.T)
            x_rows.append([
                lap, lap / max(1, total_laps), pos,
                1 if comp == "SOFT" else 0, 1 if comp == "HARD" else 0,
                age, stops, 1 if stops > 0 else 0, gap_a, gap_b,
                1 if inc in ("Safety car", "VSC") else 0,
            ])
            y_out["benjamin_nn"].append(act_nn)
            y_out["benjamin_rf"].append(act_rf)
            y_out["our_ppo"].append(min(ppo_act, 3))

            if collect_ecdf:
                for key, qv in (("benjamin_nn", q_nn), ("benjamin_rf", q_rf)):
                    pit_sorted = np.sort(qv[1:])[::-1]
                    pit_m[key].append(float(abs(pit_sorted[0] - qv[0])))
                    comp_m[key].append(float(pit_sorted[0] - pit_sorted[1]))
                valid_our_pit = [q_our[a] for a in (1, 2, 3) if mask_rl[a]]
                if valid_our_pit:
                    sp = sorted(valid_our_pit, reverse=True)
                    pit_m["our_ddqn"].append(float(abs(sp[0] - q_our[0])))
                    if len(sp) >= 2:
                        comp_m["our_ddqn"].append(float(sp[0] - sp[1]))

        return {"X": np.asarray(x_rows, dtype=float), "y": {k: np.asarray(v, dtype=int) for k, v in y_out.items()}, "pit_m": pit_m, "comp_m": comp_m}

    tr = _eval_split(train_df, collect_ecdf=False)
    va = _eval_split(val_df, collect_ecdf=True)
    qs = np.linspace(0.0, 1.0, 101)

    cal = {
        "version": 3,
        "n_val_ecdf": int(len(val_df)),
        "ecdf_pit": {k: np.quantile(v, qs).round(5).tolist() for k, v in va["pit_m"].items() if v},
        "ecdf_comp": {k: np.quantile(v, qs).round(5).tolist() for k, v in va["comp_m"].items() if v},
        "surrogates": {
            k: _fit_surrogate_summary(tr["X"], tr["y"][k], va["X"], va["y"][k], max_depth=3)
            for k in ("benjamin_nn", "benjamin_rf", "our_ppo")
        },
    }
    CACHE_PATH.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    return cal


def explain_dqn_decision(
    model_id: str,
    model,
    obs: np.ndarray,
    cal: dict[str, Any],
    *,
    rain: bool = False,
    env=None,
    info: dict[str, Any] | None = None,
    input_gaps: tuple[float, float] | None = None,
    seed_models: list | None = None,
) -> dict[str, Any]:
    # Extract Q-values, rain-collapse identical pit heads, and apply env rules
    q_vals = _q_values(model, obs)
    env_rain = bool(env is not None and float(env.R["rain"][min(env.t, env.T)]) >= 0.5)
    valid_mask = [env.action_valid(a) for a in range(4)] if env is not None else [True, True, True, True]
    labels, vals, idxs = _collapse_actions(q_vals, valid_mask, collapse_rain=env_rain)

    order = np.argsort(vals)[::-1]
    raw_idx = idxs[int(order[0])]
    best_label = labels[int(order[0])]
    second_label = labels[int(order[1])] if len(order) > 1 else "None"
    second_margin = float(vals[int(order[0])] - vals[int(order[1])]) if len(order) > 1 else 0.0

    pit_pairs = [(i, v) for i, v in zip(idxs, vals) if i > 0]
    best_pit_q = max((v for _, v in pit_pairs), default=float(q_vals[0]))
    pit_advantage = float(best_pit_q - q_vals[0])
    c_act = _ecdf_pct(abs(pit_advantage), cal["ecdf_pit"].get(model_id))
    c_comp = (
        _ecdf_pct(sorted((v for _, v in pit_pairs), reverse=True)[0] - sorted((v for _, v in pit_pairs), reverse=True)[1], cal["ecdf_comp"].get(model_id))
        if len(pit_pairs) >= 2 else None
    )

    final_idx, override_reason = _effective_benjamin_action(q_vals, env)

    # Measure multi-seed agreement across Benjamin's independently trained seeds
    epistemic_label, epistemic_score = "Single checkpoint", 0.5
    if seed_models:
        main_is_pit = final_idx > 0
        agree = sum(1 for m in seed_models if (_effective_benjamin_action(_q_values(m, obs), env)[0] > 0) == main_is_pit)
        epistemic_score = agree / len(seed_models)
        epistemic_label = f"{agree}/{len(seed_models)} seeds agree"

    # Keep input-quality diagnostics strictly separate from model certainty
    flags: list[str] = []
    input_status = "Exact"
    if env is not None and rain and not env_rain:
        input_status = "Clamped / Partial"
        flags.append("Ref race is dry: advisor feeds rain=0 internally")
    if info and input_gaps is not None:
        eff_a, eff_b = float(info.get("effective_gap_ahead", input_gaps[0])), float(info.get("effective_gap_behind", input_gaps[1]))
        if abs(eff_a - input_gaps[0]) > 1.0 or abs(eff_b - input_gaps[1]) > 1.0:
            input_status = "Clamped / Partial"
            flags.append(f"Gaps clamped by ref race ({input_gaps[0]:.1f}/{input_gaps[1]:.1f}s -> {eff_a:.1f}/{eff_b:.1f}s)")

    if override_reason:
        confidence_pct, decision_source = 100.0, "Rule Override"
    else:
        confidence_pct, decision_source = 0.65 * c_act + 0.35 * 100.0 * epistemic_score, "Q-Network"

    # Query Benjamin's pace simulator and full advisor roadmap (before mutating env)
    world_model: dict[str, Any] = {}
    planned_stop_in: int | None = None
    planned_stop_text = "No further stop planned"
    if env is not None:
        inc = int(env.R["inc"][min(env.t, env.T)])
        pit_loss_s = float(env._pit_loss(inc))
        rj_norm, _, rj_traf, _ = env._rejoin(inc)
        rj_pos = 1 + int(round(rj_norm * max(env.F - 1, 1)))
        cur_f = sd.pace_features(
            env.comp_c, sd.ROLE.get(env.compound, 1), min(env.tyre_life, env.caps.get(env.comp_c, 40)),
            float(env.R["rain"][min(env.t, env.T)]), env.R["track"][min(env.t, env.T)], env.R["air"][min(env.t, env.T)],
            env.t / env.T, env.t, env.E["team_pace"], env.R["circuit"]["lap_time"], env.R["circuit"]["pit_green"],
        )
        cur_delta = float(env.pace.predict(cur_f)[0])
        fresh_gains = {}
        for cname in ("SOFT", "MEDIUM", "HARD"):
            ff = sd.pace_features(
                env._comp_c(cname), sd.ROLE.get(cname, 1), 2, float(env.R["rain"][min(env.t, env.T)]),
                env.R["track"][min(env.t, env.T)], env.R["air"][min(env.t, env.T)],
                env.t / env.T, env.t, env.E["team_pace"], env.R["circuit"]["lap_time"], env.R["circuit"]["pit_green"],
            )
            fresh_gains[cname] = round(cur_delta - float(env.pace.predict(ff)[0]), 2)
        world_model = {
            "type": "benjamin_pace", "pit_loss_s": round(pit_loss_s, 1), "rejoin_pos": rj_pos,
            "places_lost": rj_pos - int(env.position), "traffic_cars": int(round(rj_traf * 10)),
            "fresh_gain_s_per_lap": fresh_gains,
        }

        # Read Benjamin's full rollout roadmap so card matches his DQN page 1:1
        rec = dqn_advisor.recommend(env, model)
        planned_stop_in = rec.get("prochain_arret_dans_N_tours")
        roadmap = rec.get("feuille_de_route") or []
        if final_idx > 0 or planned_stop_in == 0:
            planned_stop_text = f"Box now -> {('Inter' if env_rain else ACTIONS_4[final_idx].replace('Pit ', ''))}"
        elif planned_stop_in is not None and roadmap:
            first_step = str(roadmap[0]).replace("tour ", "Lap ")
            planned_stop_text = f"Next stop: {first_step} (in {planned_stop_in} lap{'s' if planned_stop_in != 1 else ''})"
        if final_idx == 0 and planned_stop_in == 1:
            flags.append("Boxes next lap (reset_live starts with stint_gap=0 on lap 0)")

    final_label = "Pit Intermediate" if (env_rain and final_idx > 0) else ACTIONS_4[final_idx]
    summary = (
        f"{final_label} ({planned_stop_text}) · Pit gap {pit_advantage:+.2f} ({c_act:.0f}th pct), {epistemic_label}."
        if not override_reason else f"{final_label}: {override_reason}"
    )
    return {
        "raw_action_idx": raw_idx, "final_action_idx": final_idx,
        "raw_action": best_label, "final_action": final_label, "second_action": second_label,
        "decision_source": decision_source, "input_status": input_status, "override_reason": override_reason,
        "planned_stop_in": planned_stop_in, "planned_stop_text": planned_stop_text,
        "q_values": {k: round(v, 3) for k, v in zip(labels, vals)},
        "margin": round(second_margin, 3), "pit_advantage": round(pit_advantage, 3),
        "confidence_pct": round(confidence_pct, 1), "c_act_pct": round(c_act, 1),
        "c_comp_pct": round(c_comp, 1) if c_comp is not None else None,
        "certainty_method": "Race-rank ECDF (65%) + multi-seed agreement (35%)",
        "epistemic_label": epistemic_label, "flags": flags,
        "world_model": world_model, "summary": summary,
    }


def explain_cbr_decision(
    df: pd.DataFrame,
    query: dict[str, Any],
    weights: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    k: int = 5,
) -> dict[str, Any]:
    # Retrieve top-k cases using teammates' unmodified CBR function
    top_df = retrieve_similar_cases(df, query, weights, bounds, k=k)
    if top_df.empty:
        return {"empty": True, "final_action": "No match", "confidence_pct": 0.0}

    inc_col = _find_col(df, ["IncidentStatus", "TrackStatus", "Flag", "Status"])
    q_inc = _normalize_incident(query["IncidentStatus"])
    boost_active = q_inc != "green"

    def _row_breakdown(row: pd.Series) -> dict[str, tuple[float, float]]:
        raw_sims: list[tuple[str, float, float]] = []
        if weights.get("GrandPrix", 0) > 0:
            raw_sims.append(("GrandPrix", weights["GrandPrix"], float(row["GrandPrix"] == query["GrandPrix"])))
        if weights.get("IncidentStatus", 0) > 0 and inc_col:
            eff_w = weights["IncidentStatus"] * (3.0 if boost_active else 1.0)
            c_inc = _normalize_incident(row[inc_col])
            s_inc = 1.0 if c_inc == q_inc else (0.9 if (q_inc in {"sc", "vsc"} and c_inc in {"sc", "vsc"}) else 0.0)
            raw_sims.append(("IncidentStatus", eff_w, s_inc))
        if weights.get("Rainfall", 0) > 0:
            raw_sims.append(("Rainfall", weights["Rainfall"], float(row["Rainfall"] == query["Rainfall"])))
        if weights.get("Compound", 0) > 0:
            qi, ci = COMPOUND_ORDER.get(query["Compound"], -1), COMPOUND_ORDER.get(row["Compound"], -1)
            raw_sims.append(("Compound", weights["Compound"], 0.0 if (qi == -1 or ci == -1) else max(0.0, 1.0 - 0.5 * abs(ci - qi))))
        for col in ("RaceProgress", "TyreLife", "TrackTemp", "Position", "GapToCarAhead"):
            w = weights.get(col, 0.0)
            if w > 0 and col in row.index:
                c_min, c_max = bounds[col]
                qn = float(np.clip((query[col] - c_min) / (c_max - c_min), 0.0, 1.0))
                val = query[col] if pd.isna(row[col]) else float(row[col])
                cn = float(np.clip((val - c_min) / (c_max - c_min), 0.0, 1.0))
                raw_sims.append((col, w, 1.0 - abs(qn - cn)))

        w_tot = sum(w for _, w, _ in raw_sims) or 1.0
        return {name: (100.0 * w * s / w_tot, 100.0 * w * (1.0 - s) / w_tot) for name, w, s in raw_sims}

    cases_out, pos_deltas = [], []
    w_pit, w_stay = 0.0, 0.0
    comp_votes: dict[str, float] = {}

    for _, row in top_df.iterrows():
        yr, gp, drv, mlap = int(row["Year"]), str(row["GrandPrix"]), str(row["Driver"]), int(row["LapNumber"])
        sim_pct = float(row["Similarity"])
        race_drv = df[(df["Year"] == yr) & (df["GrandPrix"] == gp) & (df["Driver"] == drv)].sort_values("LapNumber")
        win = race_drv[(race_drv["LapNumber"] >= mlap) & (race_drv["LapNumber"] <= mlap + 2)]
        cur_stint = int(row.get("Stint", 1))
        later = win[win["Stint"] > cur_stint] if "Stint" in win.columns else pd.DataFrame()
        pitted = not later.empty
        new_comp = str(later.iloc[0]["Compound"]) if pitted else str(row["Compound"])

        fut = race_drv[race_drv["LapNumber"] >= mlap + 5]
        d_pos = (float(row["Position"]) - float(fut.iloc[0]["Position"])) if not fut.empty else 0.0
        pos_deltas.append(d_pos)

        if pitted:
            w_pit += sim_pct
            comp_votes[new_comp] = comp_votes.get(new_comp, 0.0) + sim_pct
        else:
            w_stay += sim_pct

        cases_out.append({
            "case": f"{yr} {gp} · {drv}", "matched_lap": mlap, "similarity": round(sim_pct, 1),
            "action_in_2_laps": f"Pit -> {new_comp}" if pitted else "Stay out",
            "pos_delta_5laps": round(d_pos, 1), "breakdown": _row_breakdown(row),
        })

    tot_sim = (w_pit + w_stay) or 1.0
    pit_share = w_pit / tot_sim
    mean_sim = float(top_df["Similarity"].mean() / 100.0)
    confidence_pct = 100.0 * mean_sim * (2.0 * max(pit_share, 1.0 - pit_share) - 1.0)

    if pit_share >= 0.5:
        best_c = max(comp_votes, key=comp_votes.get) if comp_votes else "MEDIUM"
        final_action, final_idx = f"Pit {best_c.title()}", 1
    else:
        final_action, final_idx = "Stay out", 0

    top1_bd = cases_out[0]["breakdown"]
    deductions = sorted(((f, v[1]) for f, v in top1_bd.items() if v[1] >= 0.1), key=lambda x: x[1], reverse=True)
    top_deductions = ", ".join(f"{f} (−{d:.1f} pp)" for f, d in deductions[:2]) or "Near-exact match"

    contrast = None
    if len(cases_out) >= 2:
        b1, b2 = cases_out[0]["breakdown"], cases_out[1]["breakdown"]
        diffs = {f: b1[f][0] - b2[f][0] for f in b1 if f in b2}
        top_f = max(diffs, key=lambda x: abs(diffs[x]))
        contrast = f"Case #1 beats #2 mainly on {top_f} ({diffs[top_f]:+.1f} pp)."

    # Exact rank-stability test: cancel 3x IncidentStatus boost via weight / 3
    rank_stable = True
    if boost_active and weights.get("IncidentStatus", 0) > 0:
        w_no_boost = dict(weights, IncidentStatus=weights["IncidentStatus"] / 3.0)
        no_boost_top = retrieve_similar_cases(df, query, w_no_boost, bounds, k=2)
        top2_keys = {f"{int(r.Year)} {r.GrandPrix} · {r.Driver}" for _, r in no_boost_top.iterrows()}
        rank_stable = cases_out[0]["case"] in top2_keys

    return {
        "empty": False, "final_action": final_action, "final_action_idx": final_idx,
        "confidence_pct": round(confidence_pct, 1), "certainty_method": "Mean top-k similarity × weighted action consensus",
        "pit_consensus_pct": round(pit_share * 100.0, 1), "mean_similarity": round(mean_sim * 100.0, 1),
        "avg_pos_delta_5laps": round(float(np.mean(pos_deltas)), 2),
        "boost_active": boost_active, "rank_stable": rank_stable,
        "contrast": contrast, "top_deductions": top_deductions,
        "cases": cases_out, "top1_breakdown": top1_bd,
        "summary": f"{final_action}: {pit_share*100:.0f}% weighted pit share across top-{len(cases_out)} cases (mean sim {mean_sim*100:.1f}%).",
    }


def explain_our_rl_decision(
    res: dict[str, Any],
    cal: dict[str, Any],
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
    # Build exact 18-feature state using empirical tire physics from rl/simulator.py
    sim = res["rl_bundle"]["sim"]
    dry_used = {c for c in (compound, *used_compounds) if c in DRY_COMPOUNDS}
    raw, norm, mask, meta = _rl_state_with_physics(
        sim, gp=gp, lap=lap, compound=compound, tyre_age=tyre_age, stops_done=stops_done,
        mandatory_done=len(dry_used) >= 2, position=position, gap_ahead=gap_ahead,
        gap_behind=gap_behind, incident=incident, rain=rain, track_temp=track_temp,
    )

    xt = torch.as_tensor(norm, dtype=torch.float32).unsqueeze(0)
    mt = torch.as_tensor(mask, dtype=torch.bool).unsqueeze(0)
    suite = res["rl_bundle"]["suite"]

    with torch.no_grad():
        ppo_logits, ppo_v = suite.ppo_net(xt, mt)
        ppo_probs = torch.softmax(ppo_logits, dim=-1).squeeze(0).cpu().numpy()
        ppo_act = int(np.argmax(ppo_probs))

        h_dqn = suite.dqn_net.trunk(xt)
        v_dqn = float(suite.dqn_net.value_head(h_dqn).item())
        adv_raw = suite.dqn_net.adv_head(h_dqn).squeeze(0).cpu().numpy()
        dqn_act = int(np.argmax(suite.dqn_net(xt, mt).squeeze(0).cpu().numpy()))

        bc_probs = torch.softmax(suite.bc_net(xt, mt), dim=-1).squeeze(0).cpu().numpy()
        bc_act = int(np.argmax(bc_probs))

    ppo_seed_acts = []
    for net in res["our_ppo_seeds"]:
        with torch.no_grad():
            lg, _ = net(xt, mt)
            ppo_seed_acts.append(int(torch.argmax(lg, dim=-1).item()))
    seed_agree = sum(1 for a in ppo_seed_acts if (a > 0) == (ppo_act > 0))
    n_seeds = max(1, len(ppo_seed_acts))

    n_valid = int(mask.sum())
    if n_valid <= 1:
        c_act = 100.0
    else:
        p_valid = np.clip(ppo_probs[mask], 1e-9, 1.0)
        c_act = 100.0 * (1.0 + float(np.sum(p_valid * np.log(p_valid))) / np.log(n_valid))
    confidence_pct = 0.65 * c_act + 0.35 * 100.0 * (seed_agree / n_seeds)

    mask_reasons = {}
    for a in range(6):
        if not mask[a]:
            if rain and a in (1, 2, 3):
                mask_reasons[ACTION_SHORT[a]] = "Wet track (slicks unsafe)"
            elif not rain and a in (4, 5):
                mask_reasons[ACTION_SHORT[a]] = "Dry track (wet tires illegal)"
            elif tyre_age < 2 and a > 0:
                mask_reasons[ACTION_SHORT[a]] = "Anti-double-stop (tire age < 2)"
            else:
                mask_reasons[ACTION_SHORT[a]] = meta["mask_reason"]

    # Faithful 10-lap seconds balance directly from sim.tire_pace_delta
    c_meta = sim.circuits.get(gp, sim.default_circuit)
    hard_map = {
        "HARD": int(c_meta.get("PirelliHardC", 2)), "MEDIUM": int(c_meta.get("PirelliMediumC", 3)),
        "SOFT": int(c_meta.get("PirelliSoftC", 4)), "INTERMEDIATE": 6, "WET": 7,
    }
    cur_c = hard_map.get(compound, 3)
    best_pit_idx = max((a for a in range(1, 6) if mask[a]), key=lambda a: ppo_probs[a], default=2)
    pit_comp_name = {1: "SOFT", 2: "MEDIUM", 3: "HARD", 4: "INTERMEDIATE", 5: "WET"}[best_pit_idx]
    fresh_c = hard_map.get(pit_comp_name, 3)
    horizon = min(10, max(1, int(raw[0])))
    tire_gain_10l = sum(
        sim.tire_pace_delta(cur_c, float(tyre_age + k), float(track_temp), 1 if rain else 0)[0]
        - sim.tire_pace_delta(fresh_c, float(1 + k), float(track_temp), 1 if rain else 0)[0]
        for k in range(horizon)
    )
    pit_loss_s = float(raw[STATE_FEATURES.index("ExpectedPitTimeLoss")])
    sc_saving_s = max(0.0, float(c_meta.get("PitLossGreen", 22.5)) - pit_loss_s) if incident in ("VSC", "Safety car", "Red flag") else 0.0
    rejoin_pos = int(raw[STATE_FEATURES.index("EstimatedRejoinPosition")])

    return {
        "final_action_idx": ppo_act, "final_action": ACTION_SHORT[ppo_act],
        "ddqn_action": ACTION_SHORT[dqn_act], "bc_action": ACTION_SHORT[bc_act],
        "bc_pit_prob": round(float(bc_probs[1:].sum() * 100.0), 1),
        "ppo_probs": {ACTION_SHORT[a]: round(float(ppo_probs[a] * 100.0), 1) for a in range(6) if mask[a]},
        "ppo_v": round(float(ppo_v.item()), 3), "ddqn_v": round(v_dqn, 3),
        "ddqn_adv": {ACTION_SHORT[a]: round(float(adv_raw[a] - adv_raw[mask].mean()), 3) for a in range(6) if mask[a]},
        "confidence_pct": round(confidence_pct, 1), "c_act_pct": round(c_act, 1),
        "certainty_method": "PPO entropy certainty (65%) + 3-seed agreement (35%)",
        "epistemic_label": f"{seed_agree}/{n_seeds} PPO seeds · DDQN={ACTION_SHORT[dqn_act]}",
        "mask_reason": meta["mask_reason"], "masked_actions": mask_reasons,
        "seconds_balance": {
            "horizon_laps": horizon, "pit_target": pit_comp_name.title(),
            "pit_loss_s": round(pit_loss_s, 1), "sc_saving_s": round(sc_saving_s, 1),
            "rejoin_pos": rejoin_pos, "tire_gain_s": round(float(tire_gain_10l), 1),
            "net_no_traffic_s": round(float(tire_gain_10l) - pit_loss_s, 1),
        },
        "summary": f"{ACTION_SHORT[ppo_act]} ({ppo_probs[ppo_act]*100:.0f}% PPO prob, {seed_agree}/{n_seeds} seeds); Human BC={ACTION_SHORT[bc_act]}.",
    }


def summarize_consensus(r_nn: dict, r_rf: dict, r_cbr: dict, r_rl: dict) -> str:
    # Build one plain-English race-engineer sentence across the 4 active IDSS systems
    systems = [("DQN (NN)", r_nn), ("DQN (RF)", r_rf), ("CBR", r_cbr), ("Our RL (PPO)", r_rl)]
    pit_now = [n for n, r in systems if r.get("final_action_idx", 0) > 0]
    next_lap = [n for n, r in systems if r.get("final_action_idx", 0) == 0 and r.get("planned_stop_in") == 1]
    stay_all = [n for n, r in systems if r.get("final_action_idx", 0) == 0]

    note = f" Note: {', '.join(next_lap)} plan to box on the very next lap (+1L)." if next_lap else ""
    if not pit_now:
        return f"All 4 systems advise Stay Out on this lap.{note}"
    if not stay_all:
        return "All 4 systems advise Boxing Now — tire wear, track status, or mandatory compound rules favor stopping immediately."
    if len(stay_all) >= len(pit_now):
        return f"{len(stay_all)}/4 advise Stay Out now; dissenting: {', '.join(pit_now)}.{note}"
    return f"{len(pit_now)}/4 advise Pit Stop now; dissenting: {', '.join(stay_all)}.{note}"


def compute_pit_window_and_tipping_points(
    res: dict[str, Any],
    cal: dict[str, Any],
    sc: dqn_live.Scenario,
    *,
    max_laps: int,
) -> dict[str, Any]:
    # 1. Kinematic Stint Forecast: roll Benjamin forward via real env.step(0) so stint_gap evolves!
    horizon = min(20, max(1, max_laps - sc.lap))
    sim_rl = res["rl_bundle"]["sim"]
    ppo_net = res["rl_bundle"]["suite"].ppo_net
    dry_used = {c for c in (sc.compound, *sc.compounds_used) if c in DRY_COMPOUNDS}

    env_nn, _ = dqn_live.build_env(sc, res["races"], res["pace_nn"])
    env_rf, _ = dqn_live.build_env(sc, res["races"], res["pace_rf"])
    done_nn = done_rf = False
    open_lap: dict[str, int | None] = {"DQN (NN)": None, "DQN (RF)": None, "Our RL (PPO)": None}
    kin_rows = []

    def _signed(qv: np.ndarray, mid: str, eff_act: int) -> float:
        adv = float(np.max(qv[1:]) - qv[0])
        sgn = 1.0 if eff_act > 0 else -1.0
        return float(sgn * max(1.0, _ecdf_pct(abs(adv), cal["ecdf_pit"].get(mid))))

    for k in range(horizon + 1):
        lap_k, age_k = sc.lap + k, sc.tyre_age + k
        if k > 0:
            if not done_nn:
                _, _, done_nn, _, _ = env_nn.step(0)
            if not done_rf:
                _, _, done_rf, _, _ = env_rf.step(0)

        if not done_nn:
            q_nn = _q_values(res["dqn_nn"], env_nn._obs())
            a_nn, _ = _effective_benjamin_action(q_nn, env_nn)
            s_nn, p_nn = _signed(q_nn, "benjamin_nn", a_nn), a_nn > 0
        else:
            s_nn, p_nn = -100.0, False

        if not done_rf:
            q_rf = _q_values(res["dqn_rf"], env_rf._obs())
            a_rf, _ = _effective_benjamin_action(q_rf, env_rf)
            s_rf, p_rf = _signed(q_rf, "benjamin_rf", a_rf), a_rf > 0
        else:
            s_rf, p_rf = -100.0, False

        _, n_rl, m_rl, _ = _rl_state_with_physics(
            sim_rl, gp=sc.circuit, lap=lap_k, compound=sc.compound, tyre_age=age_k,
            stops_done=sc.stops_done, mandatory_done=len(dry_used) >= 2, position=sc.position,
            gap_ahead=sc.gap_ahead, gap_behind=sc.gap_behind, incident=sc.incident,
            rain=sc.rain, track_temp=sc.track_temp,
        )
        with torch.no_grad():
            lg, _ = ppo_net(torch.as_tensor(n_rl).unsqueeze(0), torch.as_tensor(m_rl).unsqueeze(0))
            pr = torch.softmax(lg, dim=-1).squeeze(0).cpu().numpy()
        s_ppo, p_ppo = float((pr[1:].sum() - pr[0]) * 100.0), bool(pr[1:].sum() > pr[0])

        for name, is_pit in (("DQN (NN)", p_nn), ("DQN (RF)", p_rf), ("Our RL (PPO)", p_ppo)):
            if open_lap[name] is None and is_pit:
                open_lap[name] = lap_k
        kin_rows.append({"Lap": lap_k, "TireAge": age_k, "DQN (NN)": s_nn, "DQN (RF)": s_rf, "Our RL (PPO)": s_ppo})

    # 2. Honest cell classifier distinguishing immediate PIT vs. PIT (+1L after warmup) vs. STAY
    memo: dict[tuple[int, str, int], dict[str, str]] = {}

    def _cell_states(age_v: int, inc_v: str, pos_v: int) -> dict[str, str]:
        key = (age_v, inc_v, pos_v)
        if key in memo:
            return memo[key]
        sc_t = copy.copy(sc)
        sc_t.tyre_age, sc_t.incident, sc_t.position = age_v, inc_v, pos_v

        def _ben_state(pace, model) -> str:
            e, _ = dqn_live.build_env(sc_t, res["races"], pace)
            a0, _ = _effective_benjamin_action(_q_values(model, e._obs()), e)
            if a0 > 0:
                return "PIT"
            obs1, _, done1, _, _ = e.step(0)
            if not done1 and _effective_benjamin_action(_q_values(model, obs1), e)[0] > 0:
                return "PIT (+1L)"
            return "STAY"

        _, n_rl, m_rl, _ = _rl_state_with_physics(
            sim_rl, gp=sc.circuit, lap=sc.lap, compound=sc.compound, tyre_age=age_v,
            stops_done=sc.stops_done, mandatory_done=len(dry_used) >= 2, position=pos_v,
            gap_ahead=sc.gap_ahead, gap_behind=sc.gap_behind, incident=inc_v,
            rain=sc.rain, track_temp=sc.track_temp,
        )
        with torch.no_grad():
            lg, _ = ppo_net(torch.as_tensor(n_rl).unsqueeze(0), torch.as_tensor(m_rl).unsqueeze(0))
            ppo_st = "PIT" if int(torch.argmax(lg, dim=-1).item()) > 0 else "STAY"

        out_c = {"DQN (NN)": _ben_state(res["pace_nn"], res["dqn_nn"]), "DQN (RF)": _ben_state(res["pace_rf"], res["dqn_rf"]), "Our RL (PPO)": ppo_st}
        memo[key] = out_c
        return out_c

    # 3. 1D Counterfactual Tipping Points (including Benjamin +1L warmup detection)
    base = _cell_states(sc.tyre_age, sc.incident, sc.position)
    tip_rows = []
    for m_name in ("DQN (NN)", "DQN (RF)", "Our RL (PPO)"):
        base_is_pit = base[m_name] != "STAY"
        age_flip = "Never (2–50)"
        for delta in range(1, 45):
            for cand in (sc.tyre_age + delta, sc.tyre_age - delta):
                if 2 <= cand <= 50:
                    st_c = _cell_states(cand, sc.incident, sc.position)[m_name]
                    if (st_c != "STAY") != base_is_pit:
                        tag = " [+1L]" if st_c == "PIT (+1L)" else ""
                        age_flip = f"Age {cand} ({cand - sc.tyre_age:+d} laps){tag}"
                        break
            if age_flip != "Never (2–50)":
                break
        st_flips = []
        for st_opt in ("Green", "VSC", "Safety car"):
            if st_opt != sc.incident:
                st_c = _cell_states(sc.tyre_age, st_opt, sc.position)[m_name]
                if (st_c != "STAY") != base_is_pit:
                    st_flips.append(f"{st_opt}{' [+1L]' if st_c == 'PIT (+1L)' else ''}")
        pos_flip = "No flip (P1–P20)"
        for p_cand in sorted(range(1, 21), key=lambda p: abs(p - sc.position)):
            if p_cand != sc.position:
                st_c = _cell_states(sc.tyre_age, sc.incident, p_cand)[m_name]
                if (st_c != "STAY") != base_is_pit:
                    pos_flip = f"P{p_cand}{' [+1L]' if st_c == 'PIT (+1L)' else ''}"
                    break
        tip_rows.append({
            "Model": m_name, "Current": base[m_name],
            "Flips at Tire Age": age_flip,
            "Flips on Track Status": ", ".join(st_flips) if st_flips else "No flip",
            "Flips at Position": pos_flip,
        })

    # 4. 2D Strategy Regime Maps (Track Status x Tire Age)
    statuses = ["Green", "VSC", "Safety car"]
    ages = list(range(5, 51, 5))
    heatmaps = {m: pd.DataFrame(index=statuses, columns=[f"Age {a}" for a in ages]) for m in ("DQN (NN)", "DQN (RF)", "Our RL (PPO)")}
    for st_name in statuses:
        for a_val in ages:
            res_cell = _cell_states(a_val, st_name, sc.position)
            for m_name, val_str in res_cell.items():
                heatmaps[m_name].loc[st_name, f"Age {a_val}"] = val_str

    return {"kinematic_df": pd.DataFrame(kin_rows), "open_lap": open_lap, "tipping_df": pd.DataFrame(tip_rows), "heatmaps": heatmaps}


def compare_rollouts(res: dict[str, Any], sc: dqn_live.Scenario) -> dict[str, Any]:
    # Run forced-first-action rollouts for Benjamin NN, Benjamin RF, Cross-Sim, and Our RL (PPO)
    def _benjamin_branch(pace, model, first_action: int) -> tuple[int, int, dict[int, int]]:
        env, _ = dqn_live.build_env(sc, res["races"], pace)
        traj = {int(env.t): int(env.position)}
        obs, _, done, _, _ = env.step(first_action)
        traj[int(min(env.t, env.T))] = int(env.position)
        while not done:
            a = int(model.predict(obs, deterministic=True)[0])
            obs, _, done, _, _ = env.step(a)
            traj[int(min(env.t, env.T))] = int(env.position)
        return int(env.position), int(env.stops), traj

    e_nn, _ = dqn_live.build_env(sc, res["races"], res["pace_nn"])
    best_pit_nn = 1 + int(np.argmax(_q_values(res["dqn_nn"], e_nn._obs())[1:]))
    e_rf, _ = dqn_live.build_env(sc, res["races"], res["pace_rf"])
    best_pit_rf = 1 + int(np.argmax(_q_values(res["dqn_rf"], e_rf._obs())[1:]))

    nn_stay, nn_pit = _benjamin_branch(res["pace_nn"], res["dqn_nn"], 0), _benjamin_branch(res["pace_nn"], res["dqn_nn"], best_pit_nn)
    rf_stay, rf_pit = _benjamin_branch(res["pace_rf"], res["dqn_rf"], 0), _benjamin_branch(res["pace_rf"], res["dqn_rf"], best_pit_rf)
    cross_stay, cross_pit = _benjamin_branch(res["pace_rf"], res["dqn_nn"], 0), _benjamin_branch(res["pace_rf"], res["dqn_nn"], best_pit_nn)

    dry_used = {c for c in (sc.compound, *sc.compounds_used) if c in DRY_COMPOUNDS}
    _, norm_rl, mask_rl, _ = _rl_state_with_physics(
        res["rl_bundle"]["sim"], gp=sc.circuit, lap=sc.lap, compound=sc.compound, tyre_age=sc.tyre_age,
        stops_done=sc.stops_done, mandatory_done=len(dry_used) >= 2, position=sc.position,
        gap_ahead=sc.gap_ahead, gap_behind=sc.gap_behind, incident=sc.incident, rain=sc.rain, track_temp=sc.track_temp,
    )
    with torch.no_grad():
        lg, _ = res["rl_bundle"]["suite"].ppo_net(torch.as_tensor(norm_rl).unsqueeze(0), torch.as_tensor(mask_rl).unsqueeze(0))
        pr = torch.softmax(lg, dim=-1).squeeze(0).cpu().numpy()
    best_pit_rl = max((a for a in range(1, 6) if mask_rl[a]), key=lambda a: pr[a], default=2)
    rl_kwargs = dict(
        gp=sc.circuit, team="Ferrari", start_lap=sc.lap, compound=sc.compound, tyre_life=sc.tyre_age,
        stint=sc.stops_done + 1, mandatory_done=len(dry_used) >= 2, position=sc.position, field_size=20,
        incident_now=INC_TO_RL.get(sc.incident, sc.incident), rainfall_now=1 if sc.rain else 0,
        track_temp=sc.track_temp, primary_model="PPO",
    )
    rl_stay = simulate_forward_roadmap(res["rl_bundle"], **rl_kwargs, forced_first_action=0)
    rl_pit = simulate_forward_roadmap(res["rl_bundle"], **rl_kwargs, forced_first_action=best_pit_rl)

    laps_all = sorted(set(nn_stay[2]) | set(nn_pit[2]))
    traj_df = pd.DataFrame({
        "Lap": laps_all,
        "DQN (NN) · Stay Out": [nn_stay[2].get(l) for l in laps_all],
        "DQN (NN) · Box Now": [nn_pit[2].get(l) for l in laps_all],
        "DQN (RF) · Stay Out": [rf_stay[2].get(l) for l in laps_all],
        "DQN (RF) · Box Now": [rf_pit[2].get(l) for l in laps_all],
    }).set_index("Lap")

    rows = [
        {"Model": "DQN (NN) in NN sim", "Stay Out Finish": f"P{nn_stay[0]}", "Box Now Finish": f"P{nn_pit[0]}", "Gain (+ = better)": f"{nn_stay[0] - nn_pit[0]:+d} pos", "Stops (Stay / Box)": f"{nn_stay[1]} / {nn_pit[1]}"},
        {"Model": "DQN (RF) in RF sim", "Stay Out Finish": f"P{rf_stay[0]}", "Box Now Finish": f"P{rf_pit[0]}", "Gain (+ = better)": f"{rf_stay[0] - rf_pit[0]:+d} pos", "Stops (Stay / Box)": f"{rf_stay[1]} / {rf_pit[1]}"},
        {"Model": "Cross-Sim (NN policy in RF sim)", "Stay Out Finish": f"P{cross_stay[0]}", "Box Now Finish": f"P{cross_pit[0]}", "Gain (+ = better)": f"{cross_stay[0] - cross_pit[0]:+d} pos", "Stops (Stay / Box)": f"{cross_stay[1]} / {cross_pit[1]}"},
        {"Model": "Our RL · PPO (F1StrategyEnv)", "Stay Out Finish": f"P{rl_stay['projected_final_pos']}", "Box Now Finish": f"P{rl_pit['projected_final_pos']}", "Gain (+ = better)": f"{rl_stay['projected_final_pos'] - rl_pit['projected_final_pos']:+d} pos ({rl_stay['final_cum_time'] - rl_pit['final_cum_time']:+.1f}s)", "Stops (Stay / Box)": f"{sc.stops_done + len(rl_stay['pit_stops'])} / {sc.stops_done + len(rl_pit['pit_stops'])}"},
    ]
    return {"table": pd.DataFrame(rows), "trajectory_df": traj_df}


def explain_scenario_shap_snapshot(
    res: dict[str, Any],
    sc: dqn_live.Scenario,
    cbr_df: pd.DataFrame,
    *,
    max_laps: int,
    n_pairs: int = 8,
) -> dict[str, Any]:
    # Sample 16 deterministic real F1 reference laps (12 Green + 4 SC/VSC) as contrast baseline
    dry = cbr_df[cbr_df["Compound"].isin(DRY_COMPOUNDS) & (cbr_df["LapNumber"] >= 3)]
    inc_col = _find_col(dry, ["IncidentStatus", "TrackStatus", "Flag", "Status"])
    norm_inc = dry[inc_col].map(_normalize_incident) if inc_col else pd.Series("green", index=dry.index)
    bg_green = dry[norm_inc == "green"].sample(n=min(12, int((norm_inc == "green").sum())), random_state=42)
    bg_sc = dry[norm_inc.isin(["sc", "vsc"])].sample(n=min(4, int(norm_inc.isin(["sc", "vsc"]).sum())), random_state=42)
    bg_df = pd.concat([bg_green, bg_sc], ignore_index=True)

    inc_map = {"green": "Green", "sc": "Safety car", "vsc": "VSC", "yellow": "Yellow flag", "red": "Red flag"}
    bg_states = []
    for row in bg_df.itertuples():
        stint = int(max(1, getattr(row, "Stint", 1)))
        stops = max(0, stint - 1)
        comp = str(row.Compound)
        used = ("MEDIUM",) if (stops > 0 and comp != "MEDIUM") else (("HARD",) if stops > 0 else ())
        bg_states.append({
            "Lap": int(np.clip(row.LapNumber, 2, max_laps)),
            "Tire Age": int(max(1, getattr(row, "TyreLife", 10))),
            "Compound": comp,
            "Track Status": inc_map.get(_normalize_incident(getattr(row, inc_col, "Green")), "Green") if inc_col else "Green",
            "Position": int(np.clip(getattr(row, "Position", 10), 1, 20)),
            "Stops & Rule D": (stops, used),
            "Gaps": (float(np.clip(getattr(row, "GapToCarAhead", 2.0) or 2.0, 0.0, 30.0)), float(np.clip(getattr(row, "GapToCarBehind", 2.0) or 2.0, 0.0, 30.0))),
            "Track Temp": float(getattr(row, "TrackTemp", 32.0) or 32.0),
        })

    cur_state = {
        "Lap": int(sc.lap), "Tire Age": int(sc.tyre_age), "Compound": sc.compound,
        "Track Status": sc.incident, "Position": int(sc.position),
        "Stops & Rule D": (int(sc.stops_done), tuple(sc.compounds_used)),
        "Gaps": (float(sc.gap_ahead), float(sc.gap_behind)), "Track Temp": float(sc.track_temp),
    }

    sim_rl = res["rl_bundle"]["sim"]
    ppo_net = res["rl_bundle"]["suite"].ppo_net
    models = ("DQN (NN)", "DQN (RF)", "Our RL (PPO)")

    def _score_state(st: dict[str, Any]) -> dict[str, float]:
        stops, used = st["Stops & Rule D"]
        ga, gb = st["Gaps"]
        sc_t = copy.copy(sc)
        sc_t.lap, sc_t.tyre_age, sc_t.compound = st["Lap"], st["Tire Age"], st["Compound"]
        sc_t.incident, sc_t.position = st["Track Status"], st["Position"]
        sc_t.stops_done, sc_t.compounds_used = stops, used
        sc_t.gap_ahead, sc_t.gap_behind, sc_t.track_temp = ga, gb, st["Track Temp"]

        e_nn, _ = dqn_live.build_env(sc_t, res["races"], res["pace_nn"])
        e_rf, _ = dqn_live.build_env(sc_t, res["races"], res["pace_rf"])
        q_nn, q_rf = _q_values(res["dqn_nn"], e_nn._obs()), _q_values(res["dqn_rf"], e_rf._obs())

        dry_used = {c for c in (sc_t.compound, *used) if c in DRY_COMPOUNDS}
        _, n_rl, m_rl, _ = _rl_state_with_physics(
            sim_rl, gp=sc.circuit, lap=sc_t.lap, compound=sc_t.compound, tyre_age=sc_t.tyre_age,
            stops_done=stops, mandatory_done=len(dry_used) >= 2, position=sc_t.position,
            gap_ahead=ga, gap_behind=gb, incident=sc_t.incident, rain=sc.rain, track_temp=sc_t.track_temp,
        )
        with torch.no_grad():
            lg, _ = ppo_net(torch.as_tensor(n_rl).unsqueeze(0), torch.as_tensor(m_rl).unsqueeze(0))
            pr = torch.softmax(lg, dim=-1).squeeze(0).cpu().numpy()

        return {
            "DQN (NN)": float(np.max(q_nn[1:]) - q_nn[0]),
            "DQN (RF)": float(np.max(q_rf[1:]) - q_rf[0]),
            "Our RL (PPO)": float((pr[1:].sum() - pr[0]) * 100.0),
        }

    # Paired antithetic permutations sharing identical background rows (reproducible seed=42)
    rng = np.random.default_rng(42)
    n_f = len(SHAP_LEVERS)
    phi = {m: np.zeros(n_f, dtype=float) for m in models}
    base_sum = {m: 0.0 for m in models}
    cur_scores = _score_state(cur_state)

    for _ in range(n_pairs):
        bg = bg_states[int(rng.integers(0, len(bg_states)))]
        bg_score = _score_state(bg)
        p = rng.permutation(n_f)
        for order in (p, p[::-1]):
            st = dict(bg)
            prev = bg_score
            for m in models:
                base_sum[m] += bg_score[m]
            for idx in order:
                st[SHAP_LEVERS[idx]] = cur_state[SHAP_LEVERS[idx]]
                nxt = _score_state(st)
                for m in models:
                    phi[m][idx] += nxt[m] - prev[m]
                prev = nxt

    n_perms = 2 * n_pairs
    out = {}
    for m in models:
        vals = phi[m] / n_perms
        abs_tot = float(np.sum(np.abs(vals)))
        shares = (vals / abs_tot * 100.0) if abs_tot > 1e-9 else np.zeros(n_f)
        out[m] = {
            "base": round(base_sum[m] / n_perms, 2),
            "pred": round(cur_scores[m], 2),
            "unit": "pp" if m == "Our RL (PPO)" else "ΔQ",
            "df": pd.DataFrame({
                "Input": SHAP_LEVERS,
                "Raw SHAP": np.round(vals, 3),
                "Signed Share (%)": np.round(shares, 1),
            }),
        }
    return out
