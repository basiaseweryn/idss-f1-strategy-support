import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
for _p in (ROOT_DIR, ROOT_DIR / "dqn_sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dqn_sim import live as dqn_live  # noqa: E402
from dqn_sim import loader as dqn_loader  # noqa: E402
from utils.cbr import load_and_prepare_data  # noqa: E402
from utils.cbr_settings import DEFAULT_WEIGHTS  # noqa: E402
from utils.xai import (  # noqa: E402
    compare_rollouts,
    compute_pit_window_and_tipping_points,
    explain_cbr_decision,
    explain_dqn_decision,
    explain_our_rl_decision,
    explain_scenario_shap_snapshot,
    load_or_build_calibration,
    load_xai_resources,
    summarize_consensus,
)


@st.cache_data
def get_cbr_and_circuits():
    # Load CBR case base once and intersect circuits across all models
    cbr_df, _, cbr_bounds = load_and_prepare_data("data/f1_race_states_combined_2021_2026.csv")
    cbr_gps = set(cbr_df["GrandPrix"].dropna().unique())
    races = dqn_loader.load_races()

    years_by_gp: dict[str, list[int]] = {}
    max_laps_by_gp: dict[str, int] = {}
    for r in races:
        gp = r["gp"]
        if gp in cbr_gps:
            years_by_gp.setdefault(gp, []).append(int(r["year"]))
            max_laps_by_gp[gp] = max(max_laps_by_gp.get(gp, 58), int(r["T"]))

    circuits = sorted(years_by_gp)
    years_by_gp = {gp: sorted(set(yrs)) for gp, yrs in years_by_gp.items()}
    return cbr_df, cbr_bounds, circuits, years_by_gp, max_laps_by_gp


@st.cache_resource(show_spinner="Loading models & calibrated XAI tables...")
def get_xai_bundle():
    # Load pretrained policies, multi-seed ensembles, and cached calibration
    res = load_xai_resources()
    cal = load_or_build_calibration(res, force=False)
    return res, cal


CBR_DF, CBR_BOUNDS, CIRCUITS, YEARS_BY_GP, MAX_LAPS_BY_GP = get_cbr_and_circuits()

if "xai_cfg" not in st.session_state:
    default_gp = "Spanish Grand Prix" if "Spanish Grand Prix" in CIRCUITS else CIRCUITS[0]
    st.session_state["xai_cfg"] = {
        "circuit": default_gp,
        "start_pos": 5,
        "k_cases": 5,
        "team_pit_delta": 0.0,
        "follow_reference_events": False,
        "reference_year": "Auto",
    }

cfg = st.session_state["xai_cfg"]


@st.dialog("Race Settings")
def open_race_settings() -> None:
    # Edit static settings that stay constant during a race
    circuit = st.selectbox("Circuit", CIRCUITS, index=CIRCUITS.index(cfg["circuit"]))
    start_pos = st.number_input("Starting grid position", 1, 22, int(cfg["start_pos"]))
    k_cases = st.slider("Top-k similar cases (CBR)", 1, 20, int(cfg["k_cases"]))

    with st.expander("Advanced DQN Settings", expanded=False):
        team_pit_delta = st.slider("Team pit-stop delta (s)", -1.5, 2.0, float(cfg["team_pit_delta"]), 0.1)
        follow_ref = st.checkbox("Follow reference race future events (SC/VSC)", value=bool(cfg["follow_reference_events"]))
        year_opts = ["Auto"] + [str(y) for y in YEARS_BY_GP[circuit]]
        cur_ref = cfg["reference_year"] if cfg["reference_year"] in year_opts else "Auto"
        ref_year = st.selectbox("Reference race year", year_opts, index=year_opts.index(cur_ref))

    if st.button("Save settings", type="primary", width="stretch"):
        st.session_state["xai_cfg"] = {
            "circuit": circuit,
            "start_pos": int(start_pos),
            "k_cases": int(k_cases),
            "team_pit_delta": float(team_pit_delta),
            "follow_reference_events": bool(follow_ref),
            "reference_year": ref_year,
        }
        st.rerun()


# Slim top bar: active race settings + How-to-read popover + settings gear
max_laps = MAX_LAPS_BY_GP[cfg["circuit"]]
ref_txt = "Auto ref" if cfg["reference_year"] == "Auto" else f"Ref {cfg['reference_year']}"
head_l, head_h, head_r = st.columns([10.5, 1.8, 0.7], vertical_alignment="center")
with head_l:
    st.caption(
        f"**{cfg['circuit']}** ({max_laps} laps) · Grid P{cfg['start_pos']} · "
        f"Top-{cfg['k_cases']} CBR · Pit delta {cfg['team_pit_delta']:+.1f} s · {ref_txt}"
    )
with head_h:
    with st.popover("How to read", icon=":material/help:", width="stretch"):
        st.markdown(
            "- **Model Certainty (%):** Hover any card's `?` icon to see its scale (race-rank percentile + multi-seed agreement for DQN, entropy + 3 seeds for PPO, similarity × action agreement for CBR).\n"
            "- **Input Status:** Shown separately from certainty (`Exact` vs. `Clamped / Partial` if a reference race adjusted gaps/rain).\n"
            "- **Planned Stop & `PIT (+1L)`:** The DQN live wrapper starts lap 0 with `stint_gap=0`; stepping 1 lap forward reveals the planned stop (`Next stop: Lap X`) and `PIT (+1L)` thresholds.\n"
            "- **What-If Rollout:** Simulates forcing `Stay Out` vs. `Box Now` to the checkered flag and plots lap-by-lap position drop & recovery."
        )
with head_r:
    if st.button("", icon=":material/settings:", help="Open race settings", width="content"):
        open_race_settings()

LIVE_DEFAULTS = {
    "xai_lap": min(25, max_laps), "xai_tyre_age": 18, "xai_pos": 5,
    "xai_gap_ahead": 1.4, "xai_gap_behind": 1.8, "xai_compound": "MEDIUM",
    "xai_incident": "Green", "xai_weather": "Dry", "xai_track_temp": 34.0,
    "xai_stops_done": 0, "xai_used_compounds": [],
}
for k, v in LIVE_DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state["xai_lap"] = min(int(st.session_state["xai_lap"]), max_laps)


def _advance_laps(delta: int) -> None:
    # Step lap and tire age jointly for realistic stint progression
    cur_lap = int(st.session_state["xai_lap"])
    new_lap = min(max_laps, cur_lap + delta)
    st.session_state["xai_lap"] = new_lap
    st.session_state["xai_tyre_age"] = min(65, int(st.session_state["xai_tyre_age"]) + (new_lap - cur_lap))


TIRE_LABELS = {"SOFT": "🔴 Soft", "MEDIUM": "🟡 Med", "HARD": "⚪ Hard", "INTERMEDIATE": "🟢 Inter", "WET": "🔵 Wet"}
STATUS_LABELS = {"Green": "🟢 Green", "Yellow flag": "🟡 Yel", "VSC": "🟠 VSC", "Safety car": "⚠️ SC", "Red flag": "🔴 Red"}
WEATHER_LABELS = {"Dry": ":material/wb_sunny: Dry", "Rain": ":material/rainy: Rain"}

# Compact 3-row live race cockpit
with st.container(border=True):
    r1 = st.columns([2.2, 1.0, 1.0, 1.1, 1.1], vertical_alignment="bottom")
    with r1[0]:
        lap_in, btn1, btn5 = st.columns([1.4, 0.7, 0.7], vertical_alignment="bottom")
        with lap_in:
            lap = st.number_input(f"Lap (max {max_laps})", 1, max_laps, step=1, key="xai_lap")
        with btn1:
            st.button("+1", on_click=_advance_laps, args=(1,), help="Advance lap & tire age by +1", width="stretch")
        with btn5:
            st.button("+5", on_click=_advance_laps, args=(5,), help="Advance lap & tire age by +5", width="stretch")
    with r1[1]:
        tyre_age = st.number_input("Tire age", 1, 65, step=1, key="xai_tyre_age")
    with r1[2]:
        position = st.number_input("Position", 1, 22, step=1, key="xai_pos")
    with r1[3]:
        gap_ahead = st.number_input("Gap ahead (s)", 0.0, 180.0, step=0.2, key="xai_gap_ahead")
    with r1[4]:
        gap_behind = st.number_input("Gap behind (s)", 0.0, 180.0, step=0.2, key="xai_gap_behind")

    r2 = st.columns([1.7, 1.9, 0.9], vertical_alignment="bottom")
    with r2[0]:
        compound = st.segmented_control("Current tire", list(TIRE_LABELS), format_func=TIRE_LABELS.get, key="xai_compound", width="stretch") or "MEDIUM"
    with r2[1]:
        incident = st.segmented_control("Track status", list(STATUS_LABELS), format_func=STATUS_LABELS.get, key="xai_incident", width="stretch") or "Green"
    with r2[2]:
        weather = st.segmented_control("Weather", list(WEATHER_LABELS), format_func=WEATHER_LABELS.get, key="xai_weather", width="stretch") or "Dry"

    r3 = st.columns([1.0, 1.0, 2.5], vertical_alignment="bottom")
    with r3[0]:
        track_temp = st.number_input("Track temp (°C)", 10.0, 60.0, step=0.5, key="xai_track_temp")
    with r3[1]:
        stops_done = st.number_input("Stops done", 0, 5, step=1, key="xai_stops_done")
    with r3[2]:
        used_compounds = st.multiselect("Other tires already used (FIA Rule D)", list(TIRE_LABELS), format_func=TIRE_LABELS.get, key="xai_used_compounds")

# Evaluate all 4 active IDSS systems live
res, cal = get_xai_bundle()
is_rain = weather == "Rain"
ref_tuple = None if cfg["reference_year"] == "Auto" else (int(cfg["reference_year"]), cfg["circuit"])

sc = dqn_live.Scenario(
    circuit=cfg["circuit"], lap=max(2, int(lap)), compound=compound, tyre_age=int(tyre_age),
    position=int(position), gap_ahead=float(gap_ahead), gap_behind=float(gap_behind),
    incident=incident, rain=is_rain, track_temp=float(track_temp), start_pos=int(cfg["start_pos"]),
    compounds_used=tuple(used_compounds), stops_done=int(stops_done),
    follow_reference_events=bool(cfg["follow_reference_events"]),
    team_pit_delta=float(cfg["team_pit_delta"]), reference=ref_tuple,
)

env_nn, info_nn = dqn_live.build_env(sc, res["races"], res["pace_nn"])
r_nn = explain_dqn_decision("benjamin_nn", res["dqn_nn"], env_nn._obs(), cal, rain=is_rain, env=env_nn, info=info_nn, input_gaps=(float(gap_ahead), float(gap_behind)), seed_models=res["nn_seeds"])

env_rf, info_rf = dqn_live.build_env(sc, res["races"], res["pace_rf"])
r_rf = explain_dqn_decision("benjamin_rf", res["dqn_rf"], env_rf._obs(), cal, rain=is_rain, env=env_rf, info=info_rf, input_gaps=(float(gap_ahead), float(gap_behind)), seed_models=res["rf_seeds"])

q_cbr = {
    "GrandPrix": cfg["circuit"], "IncidentStatus": incident, "Rainfall": 1 if is_rain else 0,
    "Compound": compound, "RaceProgress": float(lap) / max(1, max_laps), "TyreLife": int(tyre_age),
    "TrackTemp": float(track_temp), "Position": int(position), "GapToCarAhead": float(gap_ahead),
}
r_cbr = explain_cbr_decision(CBR_DF, q_cbr, DEFAULT_WEIGHTS, CBR_BOUNDS, k=int(cfg["k_cases"]))

r_rl = explain_our_rl_decision(
    res, cal, gp=cfg["circuit"], lap=int(lap), compound=compound, tyre_age=int(tyre_age),
    stops_done=int(stops_done), used_compounds=used_compounds, position=int(position),
    gap_ahead=float(gap_ahead), gap_behind=float(gap_behind), incident=incident, rain=is_rain, track_temp=float(track_temp),
)

# Zone 1: Plain-English Consensus + 4 Cards (Benjamin NN, Benjamin RF, CBR, Our RL)
st.info(summarize_consensus(r_nn, r_rf, r_cbr, r_rl), icon=":material/forum:")

summary_cards = [
    ("DQN (NN)", r_nn["final_action"], r_nn["final_action_idx"] > 0, r_nn["planned_stop_text"], r_nn["confidence_pct"], r_nn["certainty_method"], r_nn["epistemic_label"], r_nn["decision_source"], r_nn["input_status"], r_nn["flags"]),
    ("DQN (RF)", r_rf["final_action"], r_rf["final_action_idx"] > 0, r_rf["planned_stop_text"], r_rf["confidence_pct"], r_rf["certainty_method"], r_rf["epistemic_label"], r_rf["decision_source"], r_rf["input_status"], r_rf["flags"]),
    ("CBR · Top-k Cases", r_cbr["final_action"], r_cbr.get("final_action_idx", 0) > 0, f"Pit consensus: {r_cbr.get('pit_consensus_pct', 0):.0f}% (+2L)", r_cbr["confidence_pct"], r_cbr.get("certainty_method", ""), f"Mean sim {r_cbr.get('mean_similarity', 0):.0f}%", "Case-Based", "3x SC Boost" if r_cbr.get("boost_active") else "Exact", []),
    ("Our RL · Maskable PPO", r_rl["final_action"], r_rl["final_action_idx"] > 0, f"DDQN: {r_rl['ddqn_action']} · BC: {r_rl['bc_action']}", r_rl["confidence_pct"], r_rl["certainty_method"], r_rl["epistemic_label"], "Masked PPO", "Exact", []),
]

cols = st.columns(4)
for col, (title, action, is_pit, subline, conf, method_help, epist, source, in_status, flags) in zip(cols, summary_cards):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            if is_pit:
                st.error(f"**{action}**", icon=":material/tire_repair:")
            else:
                st.success(f"**{action}**", icon=":material/directions_car:")
            st.caption(f"**{subline}**")
            st.metric("Model Certainty", f"{conf:.1f} %", help=method_help)
            b_col = "orange" if source == "Rule Override" else "blue"
            i_col = "green" if in_status == "Exact" else "orange"
            st.badge(source, color=b_col)
            st.badge(f"Input: {in_status}", color=i_col)
            st.caption(epist)
            for fl in flags[:2]:
                st.caption(f":orange[{fl}]")

# Zone 2: Progressive Disclosure via segmented control (on-demand execution)
VIEWS = {
    "local": ":material/psychology: Local Why & World-Model",
    "window": ":material/timeline: Pit-Window, Tipping Points & 2D Maps",
    "rollout": ":material/route: What-If Rollout",
    "global": ":material/account_tree: Global Surrogate Rules & Audit",
}
active_view = st.segmented_control(
    "Explainability View",
    options=list(VIEWS),
    format_func=VIEWS.get,
    default="local",
    label_visibility="collapsed",
    width="stretch",
) or "local"

if active_view == "local":
    c1, c2 = st.columns(2)
    for col, name, r in ((c1, "DQN (NN)", r_nn), (c2, "DQN (RF)", r_rf)):
        with col:
            with st.container(border=True):
                st.markdown(f"**{name}**")
                st.caption(r["summary"])
                q_df = pd.DataFrame({"Action": list(r["q_values"]), "Q-Value": list(r["q_values"].values())})
                st.bar_chart(q_df, x="Action", y="Q-Value", horizontal=True, height=150)
                c_comp_txt = f"{r['c_comp_pct']:.0f}th pct" if r["c_comp_pct"] is not None else "Only 1 legal tire"
                st.caption(f"Pit-vs-Stay strength: **{r['c_act_pct']:.0f}th pct** · Tire-choice clarity: **{c_comp_txt}**")
                wm = r["world_model"]
                gains = ", ".join(f"{k[0]} {v:+.2f}s" for k, v in wm["fresh_gain_s_per_lap"].items())
                st.caption(f"World model: Pit loss **{wm['pit_loss_s']} s** -> Rejoin **P{wm['rejoin_pos']}** ({wm['places_lost']:+d} pos, {wm['traffic_cars']} cars) · Fresh pace gain/lap: {gains}")

    left_b, right_b = st.columns(2)
    with left_b:
        with st.container(border=True):
            st.markdown("**CBR · Exact Additive Similarity & Top-k Consensus**")
            if not r_cbr.get("empty"):
                st.caption(r_cbr["summary"])
                st.caption(f"Why not 100 %? Biggest gaps: **{r_cbr['top_deductions']}**")
                if r_cbr["contrast"]:
                    stab_txt = f" · Rank stability without 3x SC boost: **{'High' if r_cbr['rank_stable'] else 'Boost-dependent'}**" if r_cbr["boost_active"] else ""
                    st.caption(f"{r_cbr['contrast']}{stab_txt}")
                bd_df = pd.DataFrame([{"Feature": f, "Contribution (+pp)": round(v[0], 1), "Deduction (-pp)": round(v[1], 1)} for f, v in r_cbr["top1_breakdown"].items()])
                st.bar_chart(bd_df.set_index("Feature")[["Contribution (+pp)", "Deduction (-pp)"]], height=175)
                case_rows = [{"Case": c["case"], "Lap": c["matched_lap"], "Sim%": c["similarity"], "Action (+2L)": c["action_in_2_laps"], "ΔPos (+5L)": c["pos_delta_5laps"]} for c in r_cbr["cases"]]
                st.dataframe(pd.DataFrame(case_rows), hide_index=True, width="stretch")

    with right_b:
        with st.container(border=True):
            st.markdown("**Our RL · PPO / Dueling DDQN / Human BC & Simulator Physics**")
            st.caption(r_rl["summary"])
            p_df = pd.DataFrame({"Action": list(r_rl["ppo_probs"]), "PPO Prob (%)": list(r_rl["ppo_probs"].values())})
            st.bar_chart(p_df, x="Action", y="PPO Prob (%)", horizontal=True, height=150)
            sb = r_rl["seconds_balance"]
            sc_txt = f" (incl. **+{sb['sc_saving_s']}s** SC/VSC discount)" if sb["sc_saving_s"] > 0 else ""
            st.caption(
                f"Dueling DDQN state value $V(s)={r_rl['ddqn_v']:+.2f}$ -> `{r_rl['ddqn_action']}` · Human teams (BC) pit prob: **{r_rl['bc_pit_prob']:.0f}%**\n\n"
                f"Simulator {sb['horizon_laps']}-lap physics (`Pit {sb['pit_target']}` vs. Stay): Fresh tire gain **+{sb['tire_gain_s']}s** − Pit loss **{sb['pit_loss_s']}s**{sc_txt} = **{sb['net_no_traffic_s']:+.1f}s** before traffic (est. rejoin **P{sb['rejoin_pos']}**)."
            )
            if r_rl["masked_actions"]:
                st.caption("Blocked by rules: " + " · ".join(f"`{k}` ({v})" for k, v in r_rl["masked_actions"].items()))

    # On-demand Scenario-SHAP Snapshot across the 3 RL models (never CBR)
    with st.container(border=True):
        show_shap = st.toggle(
            "Compute Live Scenario-SHAP Snapshot (3 RL models, on-demand ~0.2s)",
            value=False,
            key="xai_show_shap",
        )
        if show_shap:
            with st.spinner("Computing antithetic Scenario-SHAP across 8 cockpit inputs..."):
                shap_res = explain_scenario_shap_snapshot(res, sc, CBR_DF, max_laps=max_laps)
            st.caption(
                "Contrasts your current inputs against 16 real F1 reference laps (12 Green + 4 SC/VSC). "
                "`> 0` pushes toward **Pit Stop**, `< 0` pushes toward **Stay Out**. Normalized to signed `%` share per model for fair cross-scale comparison "
                "*(marginal SHAP swaps Lap & Tire Age independently — use View 2 for coupled stint projection; CBR is omitted because it already uses exact analytical weights)*."
            )
            s_cols = st.columns(3)
            for col, m_name in zip(s_cols, ("DQN (NN)", "DQN (RF)", "Our RL (PPO)")):
                sd_m = shap_res[m_name]
                with col:
                    st.markdown(f"**{m_name}**")
                    st.bar_chart(sd_m["df"], x="Input", y="Signed Share (%)", horizontal=True, height=220)
                    st.caption(f"Base `{sd_m['base']:+.2f}` -> Current `{sd_m['pred']:+.2f}` ({sd_m['unit']})")

elif active_view == "window":
    pw = compute_pit_window_and_tipping_points(res, cal, sc, max_laps=max_laps)

    with st.container(border=True):
        st.markdown("**What Would Flip Today's Decision? (1D Counterfactual Tipping Points)**")
        st.caption("Smallest single change on the current lap that flips each model between `STAY` and `PIT` (`[+1L]` = DQN (NN/RF) boxes on the next lap after 1-lap `stint_gap` warmup).")
        st.dataframe(pw["tipping_df"], hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("**When Does the Pit Window Open? (`Lap + k` & `Tire Age + k` rolled forward)**")
        open_txt = " · ".join(f"**{m}:** {f'Lap {l}' if l else 'Stays out'}" for m, l in pw["open_lap"].items())
        st.caption(f"Pit-Stop Urge (`-100` = clearly Stay Out · `0` = threshold · `+100` = clearly Box Now; DQN (NN/RF) steps forward via real `env.step(0)`) — {open_txt}")
        st.line_chart(pw["kinematic_df"].set_index("Lap")[["DQN (NN)", "DQN (RF)", "Our RL (PPO)"]], height=230)

    st.markdown("**2D Strategy Regime Maps (`Track Status × Tire Age` at current Lap)**")
    def _style_cell(val: str) -> str:
        # Highlight immediate PIT in coral red, +1L warmup PIT in amber, STAY in green
        if val == "PIT":
            return "background-color: rgba(239, 68, 68, 0.28); font-weight: 600;"
        if val == "PIT (+1L)":
            return "background-color: rgba(245, 158, 11, 0.28); font-weight: 600;"
        return "background-color: rgba(34, 197, 94, 0.16);"

    m_cols = st.columns(3)
    for col, (m_name, hm_df) in zip(m_cols, pw["heatmaps"].items()):
        with col:
            with st.container(border=True):
                st.caption(f"**{m_name}**")
                st.dataframe(hm_df.style.map(_style_cell), width="stretch")

elif active_view == "rollout":
    with st.spinner("Running counterfactual rollouts to checkered flag..."):
        ro = compare_rollouts(res, sc)
    with st.container(border=True):
        st.markdown("**Counterfactual Trajectory Rollout: Forced `Box Now` vs. `Stay Out Now`**")
        st.caption("Compares final finish position when forcing `Stay out` vs. `Box now` on the current lap and following each policy afterwards (including DQN (NN) policy cross-checked in the RF simulator).")
        st.dataframe(ro["table"], hide_index=True, width="stretch")
    with st.container(border=True):
        st.markdown("**Lap-by-Lap Position Trajectory (Drop on Pit Stop vs. Recovery)**")
        st.caption("Lower position number = closer to P1. Shows the immediate rejoin drop when boxing now vs. how fast fresh tires recover.")
        st.line_chart(ro["trajectory_df"], height=240)

elif active_view == "global":
    st.caption(f"Surrogate trees (depth 3, sqrt class weighting) trained on `training` split and evaluated out-of-sample on {cal['n_val_ecdf']} `validation` states (`master_race_splits_70_15_15.csv`).")
    audit_rows = []
    for key, label in (("benjamin_nn", "DQN (NN)"), ("benjamin_rf", "DQN (RF)"), ("our_ppo", "Our RL · Maskable PPO")):
        s = cal["surrogates"][key]
        audit_rows.append({
            "Model": label, "Val Pit Rate": f"{s['pit_rate_true']:.1f}%",
            "Out-of-Sample Fidelity": f"{s['overall_fidelity']:.1f}%", "Majority Baseline": f"{s['majority_baseline']:.1f}%",
            "Balanced Acc": f"{s['balanced_accuracy']:.1f}%", "Pit Precision": f"{s['pit_precision']:.1f}%",
            "Pit Recall": f"{s['pit_recall']:.1f}%", "Pit F1": f"{s['pit_f1']:.1f}%",
            "Tree Reliability": "Reliable" if s["reliable"] else "Low (rare pits)",
        })
    st.dataframe(pd.DataFrame(audit_rows), hide_index=True, width="stretch")

    g_cols = st.columns(3)
    for col, (key, label) in zip(g_cols, (("benjamin_nn", "DQN (NN)"), ("benjamin_rf", "DQN (RF)"), ("our_ppo", "Our RL · Maskable PPO"))):
        s = cal["surrogates"][key]
        with col:
            with st.container(border=True):
                st.markdown(f"**{label} — Learned IF–THEN Rules (Depth 3)**")
                if not s["reliable"]:
                    st.warning(f"Low reliability (Pit F1 = {s['pit_f1']:.1f}%, Val Pit Rate = {s['pit_rate_true']:.1f}%): too few pit events for stable global rules — rely on Local Why & 2D Maps.", icon=":material/warning:")
                st.code(s["rules_text"], language="text")
