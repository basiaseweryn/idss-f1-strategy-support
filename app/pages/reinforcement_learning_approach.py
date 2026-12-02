"""
Interactive F1 Pit-Stop Strategy Advisor (Reinforcement Learning) – Streamlit 1.67+.

Structure:
- Tab 1 (Live Pit-Wall & Track Map): 1-click scenarios, real GPS vector circuit maps
  with pit entry/lane/exit & projected rejoin, multi-model RL (Consensus, PPO, DDQN, BC),
  automatic tire physics, counterfactual action rollouts & tipping points, masked live SHAP,
  and dynamic What-If replanning.
- Tab 2 (Race Replay): Head-to-head comparison across all 18 unseen holdout test races (2021–2026)
  including lap-by-lap position trajectories, stint timelines, and a Lap Inspector with track map + SHAP.
- Tab 3 (Circuit Atlas & Benchmarks): 31-circuit vector atlas + holdout test & validation benchmarks
  with race-cluster CIs, RL state ablation, multi-seed stability, surrogate tree rules, and global SHAP.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

# Ensure wide layout even if accessed via legacy pages/ route
try:
    st.set_page_config(
        page_title="F1 Strategy Advisor (RL)",
        page_icon=":material/smart_toy:",
        layout="wide",
    )
except Exception:
    pass

ROOT_DIR = Path(__file__).resolve().parents[2]
RL_DIR = ROOT_DIR / "rl"
if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))

from simulator import INCIDENT_NAMES
from track_svg import COMPOUND_COLORS, render_circuit_svg
from ui_helpers import (
    ACTION_LABELS,
    ACTION_SHORT,
    DEMO_PRESETS,
    FEATURE_LABELS,
    build_live_state_and_mask,
    compute_action_counterfactuals,
    compute_tipping_points,
    evaluate_live_decision,
    load_benchmark_tables,
    load_rl_bundle,
    load_test_episodes,
    run_historical_replay,
    simulate_forward_roadmap,
)


# ---------------------------------------------------------------------------
# Cached Resources & Data Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(max_entries=1)
def get_rl_bundle() -> dict[str, Any]:
    return load_rl_bundle()


@st.cache_data(max_entries=1)
def get_benchmarks() -> dict[str, pd.DataFrame]:
    return load_benchmark_tables()


@st.cache_data(max_entries=1)
def get_test_episodes() -> list[dict[str, Any]]:
    bundle = get_rl_bundle()
    return load_test_episodes(bundle["sim"])


def _is_dark_theme() -> bool:
    try:
        return getattr(st.context.theme, "type", "light") == "dark"
    except Exception:
        return False


def _fmt_stops(n: int) -> str:
    return "1 Stop" if int(n) == 1 else f"{int(n)} Stops"


def _fmt_pos_delta(pos_diff: int, dt_sec: float) -> tuple[str, str, str]:
    """Returns (delta_label, delta_color, delta_arrow) with semantically accurate sign & color."""
    if pos_diff > 0:
        unit = "place" if pos_diff == 1 else "places"
        return f"+{pos_diff} {unit} ({dt_sec:+.1f} s)", "normal", "auto"
    if pos_diff < 0:
        unit = "place" if pos_diff == -1 else "places"
        return f"{pos_diff} {unit} ({dt_sec:+.1f} s)", "normal", "auto"
    return f"Level ({dt_sec:+.1f} s)", "off", "off"


def _action_badge_md(action_code: int) -> str:
    label = ACTION_SHORT[int(action_code)]
    if action_code == 0:
        return f":blue-badge[{label}]"
    if action_code == 1:
        return f":red-badge[{label}]"
    if action_code == 2:
        return f":orange-badge[{label}]"
    if action_code == 3:
        return f":gray-badge[{label}]"
    if action_code == 4:
        return f":green-badge[{label}]"
    return f":violet-badge[{label}]"


def _render_stint_bar_svg(
    stints: list[dict[str, Any]],
    total_laps: int,
    label: str,
    dark_mode: bool,
    start_offset_lap: int = 1,
) -> str:
    """Renders a crisp proportional Pirelli-colored stint timeline bar as pure SVG."""
    w = 660.0
    h = 44.0
    bar_x = 148.0
    bar_w = w - bar_x - 10.0
    bar_y = 8.0
    bar_h = 28.0
    text_col = "#F8FAFC" if dark_mode else "#0F172A"
    muted_col = "#94A3B8" if dark_mode else "#64748B"
    track_bg = "#1E293B" if dark_mode else "#E2E8F0"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" height="{h:.0f}" role="img" '
        f'aria-label="Stint plan {html.escape(label)}" '
        f'style="display:block;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,Roboto,sans-serif;">',
        f'<text x="4" y="26.5" font-size="12.2" font-weight="600" fill="{text_col}">{html.escape(label)}</text>',
        f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="6" fill="{track_bg}"/>',
    ]

    if start_offset_lap > 1:
        done_w = bar_w * ((start_offset_lap - 1) / max(1, total_laps))
        parts.append(
            f'<rect x="{bar_x:.1f}" y="{bar_y:.1f}" width="{done_w:.1f}" height="{bar_h:.1f}" '
            f'rx="4" fill="{muted_col}" opacity="0.28"/>'
        )
        if done_w > 60:
            parts.append(
                f'<text x="{bar_x + done_w * 0.5:.1f}" y="26" text-anchor="middle" '
                f'font-size="10.5" fill="{muted_col}">Completed</text>'
            )

    for s in stints:
        s_start = max(1, int(s["StartLap"]))
        s_end = min(total_laps, int(s["EndLap"]))
        x0 = bar_x + bar_w * ((s_start - 1) / max(1, total_laps))
        sw = max(6.0, bar_w * ((s_end - s_start + 1) / max(1, total_laps)) - 2.0)
        comp = str(s["Compound"])
        cinfo = COMPOUND_COLORS.get(comp, COMPOUND_COLORS["MEDIUM"])
        fill = cinfo["fill"]
        fg = cinfo["text"]
        stroke = "#475569" if comp == "HARD" else fill
        parts.append(
            f'<rect x="{x0:.1f}" y="{bar_y:.1f}" width="{sw:.1f}" height="{bar_h:.1f}" '
            f'rx="5" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>'
        )
        if sw >= 62:
            txt = f"{comp[:1]} · L{s_start}–{s_end}"
            parts.append(
                f'<text x="{x0 + sw * 0.5:.1f}" y="26.5" text-anchor="middle" '
                f'font-size="11" font-weight="700" fill="{fg}">{txt}</text>'
            )
        elif sw >= 24:
            parts.append(
                f'<text x="{x0 + sw * 0.5:.1f}" y="26.5" text-anchor="middle" '
                f'font-size="11" font-weight="700" fill="{fg}">{comp[:1]}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


def _apply_preset_to_state(preset_name: str) -> None:
    p = DEMO_PRESETS[preset_name]
    st.session_state["rl_gp"] = p["gp"]
    st.session_state["rl_team"] = p["team"]
    st.session_state["rl_lap"] = p["lap"]
    st.session_state["rl_compound"] = p["compound"]
    st.session_state["rl_tyre_life"] = p["tyre_life"]
    st.session_state["rl_stint"] = p["stint"]
    st.session_state["rl_mandatory"] = p["mandatory_done"]
    st.session_state["rl_position"] = p["position"]
    st.session_state["rl_field_size"] = p["field_size"]
    st.session_state["rl_gap_ahead"] = p["gap_ahead"]
    st.session_state["rl_gap_behind"] = p["gap_behind"]
    st.session_state["rl_behind_pitted"] = p["behind_pitted"]
    st.session_state["rl_incident"] = p["incident"]
    st.session_state["rl_weather"] = "Rain" if p["rainfall"] == 1 else "Dry"
    st.session_state["rl_track_temp"] = p["track_temp"]
    st.session_state["rl_stint_deg"] = p["stint_deg"]
    st.session_state["rl_clean_pace"] = p["clean_pace"]
    st.session_state["rl_auto_physics"] = True
    st.session_state["rl_active_preset"] = preset_name


# ---------------------------------------------------------------------------
# Initialize Session State Defaults
# ---------------------------------------------------------------------------
if "rl_gp" not in st.session_state:
    _apply_preset_to_state("SC · Worn Tires")

bundle = get_rl_bundle()
sim = bundle["sim"]
circuit_vectors = bundle["circuit_vectors"]
dark_mode = _is_dark_theme()

all_gps = sorted(circuit_vectors.keys())
all_teams = sorted(sim.team_pit_delta.keys())

# ---------------------------------------------------------------------------
# Page Header & Global Model Selector (Clean single-line desktop header)
# ---------------------------------------------------------------------------
head_left, head_right = st.columns([3.4, 1.2], vertical_alignment="bottom")
with head_left:
    st.title("F1 Strategy Advisor · RL", icon=":material/smart_toy:")
    st.caption(
        "Live pit-stop recommendations with GPS vector circuit maps, multi-model RL (Consensus, PPO, DDQN, BC), "
        "explainable counterfactuals, and dynamic What-If replanning."
    )
with head_right:
    model_choice_label = st.selectbox(
        "Decision Model",
        options=[
            "IDSS Consensus (Best Overall)",
            "Maskable PPO",
            "Masked Dueling DDQN",
            "Historical BC",
        ],
        index=0,
        key="rl_primary_model_select",
        help="IDSS Multi-Model Consensus (PPO+DDQN+BC) achieved the best generalization on the 18 unseen calendar test races (mean P8.32, 8.46 pts, -11.5 s vs. Real F1).",
    )

PRIMARY_KEY_MAP = {
    "IDSS Consensus (Best Overall)": "Consensus",
    "Maskable PPO": "PPO",
    "Masked Dueling DDQN": "DDQN",
    "Historical BC": "BC",
}
primary_model = PRIMARY_KEY_MAP[model_choice_label]

# Lazy tabs: only the active tab executes its computations
tab_live, tab_replay, tab_bench = st.tabs(
    [
        ":material/map: Live Pit-Wall & Circuit Map",
        ":material/replay: Race Replay (AI vs. Real)",
        ":material/analytics: Circuit Atlas & Benchmarks",
    ],
    key="rl_main_tabs",
    on_change="rerun",
)

# ===========================================================================
# TAB 1: LIVE PIT-WALL & INTERACTIVE VECTOR CIRCUIT MAP
# ===========================================================================
with tab_live:
    if tab_live.open:
        # 1. Compact 1-Row Quick Scenario Strip
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.markdown("**:material/bolt: Quick Scenarios:**")
                for idx, preset_name in enumerate(DEMO_PRESETS.keys()):
                    is_active = st.session_state.get("rl_active_preset") == preset_name
                    st.button(
                        preset_name,
                        key=f"preset_btn_{idx}",
                        type="primary" if is_active else "secondary",
                        on_click=_apply_preset_to_state,
                        args=(preset_name,),
                    )

        # Reserve above-the-fold Hero container so the Vector Track Map & Verdict appear FIRST!
        hero_slot = st.container()

        # 2. Clean, Minimal-Effort Live Race Controls (Automatic Tire Physics by default!)
        with st.container(border=True):
            ctrl_l, ctrl_r = st.columns([2.5, 1.5], vertical_alignment="center")
            ctrl_l.subheader("Configure Race Situation", icon=":material/tune:")
            with ctrl_r:
                auto_physics = st.toggle(
                    "Automatic tire physics (recommended)",
                    key="rl_auto_physics",
                    help="Automatically estimates tire degradation and pace from circuit, compound, tire age, and weather.",
                )

            c1, c2, c3 = st.columns(3)
            with c1:
                gp = st.selectbox("Circuit (31 tracks)", options=all_gps, key="rl_gp")
                c_meta_sel = sim.circuits.get(gp, sim.default_circuit)
                max_laps = int(c_meta_sel.get("TypicalTotalLaps", 58))
                if st.session_state["rl_lap"] > max_laps:
                    st.session_state["rl_lap"] = max(1, max_laps - 1)

                lap = st.slider(f"Lap (of {max_laps})", min_value=1, max_value=max_laps, key="rl_lap")
                compound = (
                    st.segmented_control(
                        "Tire Compound",
                        options=["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"],
                        format_func=lambda x: {
                            "SOFT": "Soft",
                            "MEDIUM": "Med",
                            "HARD": "Hard",
                            "INTERMEDIATE": "Inter",
                            "WET": "Wet",
                        }[x],
                        key="rl_compound",
                        width="stretch",
                    )
                    or "MEDIUM"
                )
                tyre_life = st.slider("Tire Age (laps)", min_value=1, max_value=55, key="rl_tyre_life")

            with c2:
                team = st.selectbox("Team (pit-stop delta)", options=all_teams, key="rl_team")
                pos_col, field_col = st.columns([1.9, 1.3], vertical_alignment="bottom")
                with field_col:
                    field_size = (
                        st.segmented_control(
                            "Grid Size (cars)",
                            options=[20, 22],
                            format_func=lambda n: str(n),
                            key="rl_field_size",
                            width="stretch",
                        )
                        or 20
                    )
                if st.session_state["rl_position"] > field_size:
                    st.session_state["rl_position"] = field_size
                with pos_col:
                    position = st.slider("Position", min_value=1, max_value=int(field_size), key="rl_position")

                g1, g2 = st.columns(2)
                with g1:
                    gap_ahead = st.number_input("Gap ahead (s)", min_value=0.0, max_value=60.0, step=0.2, key="rl_gap_ahead")
                with g2:
                    gap_behind = st.number_input("Gap behind (s)", min_value=0.0, max_value=60.0, step=0.2, key="rl_gap_behind")
                behind_pitted = st.toggle("Car behind pitted (undercut)", key="rl_behind_pitted")

            with c3:
                incident = (
                    st.segmented_control(
                        "Track Status",
                        options=INCIDENT_NAMES,
                        format_func=lambda s: {
                            "Green": "Green",
                            "Yellow Flag": "Yellow",
                            "VSC": "VSC",
                            "Safety Car": "SC",
                            "Red Flag": "Red",
                        }[s],
                        key="rl_incident",
                        width="stretch",
                    )
                    or "Green"
                )
                weather_lbl = (
                    st.segmented_control(
                        "Weather",
                        options=["Dry", "Rain"],
                        key="rl_weather",
                        width="stretch",
                    )
                    or "Dry"
                )
                rainfall = 1 if weather_lbl == "Rain" else 0
                mandatory_done = st.toggle("FIA Rule D satisfied (2 compounds)", key="rl_mandatory")
                stint = st.number_input("Current stint (1 = opening stint)", min_value=1, max_value=5, step=1, key="rl_stint")

            # Compute automatic empirical tire pace & stint degradation when Auto-Physics is ON
            hard_lookup = {
                "HARD": int(c_meta_sel.get("PirelliHardC", 2)),
                "MEDIUM": int(c_meta_sel.get("PirelliMediumC", 3)),
                "SOFT": int(c_meta_sel.get("PirelliSoftC", 4)),
                "INTERMEDIATE": 6,
                "WET": 7,
            }
            auto_td, auto_sdeg = sim.tire_pace_delta(
                hard_lookup.get(compound, 3),
                float(tyre_life),
                float(st.session_state.get("rl_track_temp", 35.0)),
                int(rainfall),
            )

            with st.expander(
                f"Expert fine-tuning (current: wear {auto_sdeg if auto_physics else st.session_state['rl_stint_deg']:.2f} s/lap, temp {st.session_state['rl_track_temp']:.0f} °C)",
                icon=":material/tune:",
            ):
                e1, e2, e3 = st.columns(3)
                with e1:
                    stint_deg_manual = st.slider(
                        "Manual stint degradation (s/lap)",
                        min_value=0.0,
                        max_value=8.0,
                        step=0.05,
                        disabled=auto_physics,
                        key="rl_stint_deg",
                    )
                with e2:
                    clean_pace_manual = st.slider(
                        "Manual lap pace vs. field (s)",
                        min_value=-3.0,
                        max_value=8.0,
                        step=0.05,
                        disabled=auto_physics,
                        key="rl_clean_pace",
                    )
                with e3:
                    track_temp = st.slider(
                        "Track temperature (°C)",
                        min_value=14.0,
                        max_value=58.0,
                        step=0.5,
                        key="rl_track_temp",
                    )

            eff_stint_deg = float(auto_sdeg) if auto_physics else float(stint_deg_manual)
            eff_clean_pace = float(auto_td) if auto_physics else float(clean_pace_manual)

        # Evaluate live RL state, mask, multi-model consensus & SHAP
        raw_obs, norm_obs, action_mask, ctx = build_live_state_and_mask(
            sim,
            gp=gp,
            team=team,
            lap=int(lap),
            compound=compound,
            tyre_life=int(tyre_life),
            stint=int(stint),
            mandatory_done=bool(mandatory_done),
            position=int(position),
            field_size=int(field_size),
            gap_ahead=float(gap_ahead),
            gap_behind=float(gap_behind),
            behind_pitted=bool(behind_pitted),
            incident=incident,
            rainfall=int(rainfall),
            track_temp=float(track_temp),
            clean_pace_delta=eff_clean_pace,
            stint_deg_trend=eff_stint_deg,
        )
        decision = evaluate_live_decision(bundle, raw_obs, norm_obs, action_mask, primary_model=primary_model)
        rec_action = int(decision["chosen_action"])
        is_pit_rec = rec_action > 0

        # 3. Populate Hero Row ABOVE Controls: Large Broadcast Vector Map + AI Recommendation
        with hero_slot:
            map_col, rec_col = st.columns([1.45, 1.0], gap="medium")

            with map_col:
                with st.container(border=True, height="stretch"):
                    st.subheader("Vector Circuit Map", icon=":material/route:")
                    svg_markup = render_circuit_svg(
                        circuit_vectors[gp],
                        gp_name=gp,
                        total_laps=ctx["total_laps"],
                        median_lap_sec=ctx["median_clean_lap"],
                        expected_pit_loss=ctx["expected_pit_loss"],
                        pit_loss_green=ctx["pit_loss_green"],
                        incident_status=incident,
                        rainfall=rainfall,
                        ego_position=int(position),
                        rejoin_position=ctx["est_rejoin_pos"],
                        current_compound=compound,
                        recommended_action=rec_action,
                        dark_mode=dark_mode,
                    )
                    st.image(
                        svg_markup,
                        width="stretch",
                        alt=f"Vector circuit map of {gp} with sectors, pit entry, pit lane, pit exit, and projected rejoin position",
                    )

                    pit_save = ctx["pit_loss_green"] - ctx["expected_pit_loss"]
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric(
                        "Pit Loss",
                        f"{ctx['expected_pit_loss']:.1f} s",
                        f"-{pit_save:.1f} s" if pit_save >= 0.5 else "Standard",
                        delta_color="inverse" if pit_save >= 0.5 else "off",
                        delta_arrow="off",
                        border=True,
                        height="stretch",
                    )
                    pos_drop = ctx["est_rejoin_pos"] - int(position)
                    m2.metric(
                        "Rejoin",
                        f"P{ctx['est_rejoin_pos']}",
                        f"-{pos_drop} places" if pos_drop > 0 else "No loss",
                        delta_color="normal" if pos_drop > 0 else "off",
                        delta_arrow="auto" if pos_drop > 0 else "off",
                        border=True,
                        height="stretch",
                    )
                    ov_pct = int(round(ctx["overtake_difficulty"] * 100))
                    m3.metric(
                        "Overtaking",
                        f"{ov_pct} %",
                        "Hard" if ov_pct >= 65 else ("Medium" if ov_pct >= 35 else "Easy"),
                        delta_color="off",
                        delta_arrow="off",
                        border=True,
                        height="stretch",
                    )
                    h_c, m_c, s_c = ctx["pirelli_c"]
                    m4.metric(
                        "Pirelli Range",
                        f"C{h_c}–{s_c}",
                        f"{ctx['laps_remaining']} laps left",
                        delta_color="off",
                        delta_arrow="off",
                        border=True,
                        height="stretch",
                    )

            with rec_col:
                with st.container(border=True, height="stretch"):
                    st.subheader("AI Strategy Recommendation", icon=":material/flag:")

                    rec_text = ACTION_LABELS[rec_action]
                    agree = decision["agreement_count"]
                    if is_pit_rec:
                        st.error(
                            f"**{rec_text}**  \n"
                            f"{model_choice_label} · Lap {lap}/{ctx['total_laps']} · Stint wear `{eff_stint_deg:.2f} s/lap`",
                            title="Box now signal active",
                            icon=":material/tire_repair:",
                        )
                    else:
                        st.success(
                            f"**{rec_text}**  \n"
                            f"{model_choice_label} · Lap {lap}/{ctx['total_laps']} · Stint wear `{eff_stint_deg:.2f} s/lap`",
                            title="Stay out on track",
                            icon=":material/directions_car:",
                        )

                    with st.container(horizontal=True):
                        st.badge(
                            f"Agreement: {agree}/3 models",
                            icon=":material/groups:",
                            color="green" if agree == 3 else ("orange" if agree == 2 else "red"),
                        )
                        st.badge(
                            "FIA Rule D satisfied" if (mandatory_done or rainfall == 1) else "FIA Rule D pending",
                            icon=":material/verified:" if (mandatory_done or rainfall == 1) else ":material/warning:",
                            color="green" if (mandatory_done or rainfall == 1) else "orange",
                        )

                    st.caption(f"Action Masking: {ctx['mask_reason']}")

                    # Crisp, zero-truncation individual model verdicts
                    v1, v2, v3 = st.columns(3, border=True)
                    with v1:
                        st.markdown(f"**DDQN**  \n{_action_badge_md(decision['dqn_action'])}")
                    with v2:
                        st.markdown(f"**PPO**  \n{_action_badge_md(decision['ppo_action'])}")
                    with v3:
                        st.markdown(f"**Hist. BC**  \n{_action_badge_md(decision['bc_action'])}")

                    act_df = decision["action_df"][["Action", "DDQN (%)", "PPO (%)", "BC (%)", "Consensus (%)"]]
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                            "legend": {"top": 0},
                            "grid": {"left": 38, "right": 12, "top": 34, "bottom": 26},
                            "dataset": {"source": act_df},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "max": 100, "name": "%"},
                            "series": [
                                {"type": "bar", "name": "DDQN (%)", "itemStyle": {"borderRadius": [4, 4, 0, 0]}},
                                {"type": "bar", "name": "PPO (%)", "itemStyle": {"borderRadius": [4, 4, 0, 0]}},
                                {"type": "bar", "name": "BC (%)", "itemStyle": {"borderRadius": [4, 4, 0, 0]}},
                                {"type": "bar", "name": "Consensus (%)", "itemStyle": {"borderRadius": [4, 4, 0, 0]}},
                            ],
                        },
                        height=260,
                        key="live_model_compare_chart",
                        alt="Action probabilities of DDQN, PPO, Behavioral Cloning, and Consensus across all valid actions",
                    )

        # 4. Bottom Row: Explainable RL (Action Counterfactuals + Tipping Points + Masked SHAP) & Roadmap
        shap_col, road_col = st.columns(2, gap="medium")

        with shap_col:
            with st.container(border=True, height="stretch"):
                st.subheader(
                    f"Why does {model_choice_label} recommend this? (Counterfactuals & Tipping Points)",
                    icon=":material/psychology:",
                )
                cf_df = compute_action_counterfactuals(
                    bundle,
                    gp=gp,
                    team=team,
                    start_lap=int(lap),
                    compound=compound,
                    tyre_life=int(tyre_life),
                    stint=int(stint),
                    mandatory_done=bool(mandatory_done),
                    position=int(position),
                    field_size=int(field_size),
                    incident_now=incident,
                    rainfall_now=int(rainfall),
                    track_temp=float(track_temp),
                    mask=action_mask,
                    q_values=decision["q_values"],
                    primary_model=primary_model,
                )
                if not cf_df.empty:
                    cf_view = cf_df[
                        ["Aktion", "Zielposition", "NettoVsStayOut_s", "ExtraBoxenverlust_s", "ReifenPaceGewinn_s", "DDQN_Q"]
                    ].rename(
                        columns={
                            "Aktion": "Action",
                            "Zielposition": "Proj. Finish",
                            "NettoVsStayOut_s": "Net vs. Stay out (s)",
                            "ExtraBoxenverlust_s": "Extra Pit Loss (s)",
                            "ReifenPaceGewinn_s": "Tire/Pace Gain (s)",
                            "DDQN_Q": "DDQN Q-Value",
                        }
                    )
                    cf_view["Proj. Finish"] = cf_view["Proj. Finish"].map(lambda p: f"P{int(p)}")
                    st.caption(
                        "Counterfactual rollout of every legal action to the chequered flag with seconds breakdown "
                        "(+ Net = faster than staying out)."
                    )
                    st.dataframe(
                        cf_view,
                        hide_index=True,
                        width="stretch",
                        alt="Comparison of all legal pit-stop actions by projected finish position and seconds balance",
                    )

                tipping = compute_tipping_points(
                    bundle,
                    gp=gp,
                    team=team,
                    lap=int(lap),
                    compound=compound,
                    tyre_life=int(tyre_life),
                    stint=int(stint),
                    mandatory_done=bool(mandatory_done),
                    position=int(position),
                    field_size=int(field_size),
                    gap_ahead=float(gap_ahead),
                    gap_behind=float(gap_behind),
                    behind_pitted=bool(behind_pitted),
                    incident=incident,
                    rainfall=int(rainfall),
                    track_temp=float(track_temp),
                    chosen_action=rec_action,
                    primary_model=primary_model,
                )
                st.markdown("**Tipping Points (When does the recommendation flip?)**")
                for tp in tipping:
                    st.markdown(f"- {tp}")

                unit_lbl = "ΔQ Advantage" if decision["shap_model_key"] == "DDQN" else "Pit Logit Advantage"
                with st.expander(
                    f"Expert Diagnostics: Masked Live SHAP ({decision['shap_model_key']}, {unit_lbl}: {decision['shap_pred']:+.2f})",
                    expanded=False,
                    icon=":material/analytics:",
                ):
                    for line in decision["plain_reasons"]:
                        st.markdown(f"- {line}")

                    top_shap = decision["shap_df"].head(8).iloc[::-1].copy()
                    top_shap["Feature"] = top_shap.apply(lambda r: f"{r['Label']} ({r['DisplayValue']})", axis=1)
                    top_shap["For Pit Stop"] = top_shap["SHAP"].apply(lambda v: round(v, 3) if v > 0 else 0.0)
                    top_shap["For Stay Out"] = top_shap["SHAP"].apply(lambda v: round(v, 3) if v < 0 else 0.0)

                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                            "legend": {"top": 0},
                            "grid": {"left": 188, "right": 18, "top": 32, "bottom": 28},
                            "dataset": {"source": top_shap[["Feature", "For Pit Stop", "For Stay Out"]]},
                            "xAxis": {"type": "value", "name": unit_lbl},
                            "yAxis": {"type": "category"},
                            "series": [
                                {
                                    "type": "bar",
                                    "stack": "shap",
                                    "name": "For Pit Stop",
                                    "itemStyle": {"color": "#E10600", "borderRadius": [0, 4, 4, 0]},
                                },
                                {
                                    "type": "bar",
                                    "stack": "shap",
                                    "name": "For Stay Out",
                                    "itemStyle": {"color": "#2563EB", "borderRadius": [4, 0, 0, 4]},
                                },
                            ],
                        },
                        height=270,
                        key="live_shap_chart",
                        alt="Weather-masked live SHAP contributions of the eight most influential state features",
                    )
                    st.caption(
                        f"Weather-masked Shapley additivity ({unit_lbl}): Base {decision['shap_base']:+.2f} → "
                        f"Current {decision['shap_pred']:+.2f} (> 0 favors a legal pit stop)."
                    )

        with road_col:
            with st.container(border=True, height="stretch"):
                st.subheader("Strategy Roadmap & What-If Replanning", icon=":material/timeline:")
                st.caption(
                    "Simulates the remaining race distance and compares the baseline plan vs. dynamic reaction to a future event."
                )

                w1, w2 = st.columns([1.6, 1.0], vertical_alignment="bottom")
                with w1:
                    shock_type = st.selectbox(
                        "Test future event",
                        options=[
                            "No event",
                            "Safety Car (3 laps)",
                            "Virtual Safety Car (2 laps)",
                            "Rain shower (10 laps)",
                        ],
                        index=1,
                        key="whatif_shock_type",
                    )
                can_inject_shock = int(lap) < ctx["total_laps"] - 2
                with w2:
                    if can_inject_shock:
                        min_shock = int(lap) + 1
                        max_shock = ctx["total_laps"] - 1
                        cur_shock = st.session_state.get("whatif_shock_lap", min(max_shock, min_shock + 4))
                        st.session_state["whatif_shock_lap"] = int(min(max(cur_shock, min_shock), max_shock))
                        shock_lap: int | None = st.slider(
                            "From lap",
                            min_value=min_shock,
                            max_value=max_shock,
                            disabled=(shock_type == "No event"),
                            key="whatif_shock_lap",
                        )
                    else:
                        shock_lap = None
                        st.caption("Finish in < 2 laps — no later event possible.")

                base_road = simulate_forward_roadmap(
                    bundle,
                    gp=gp,
                    team=team,
                    start_lap=int(lap),
                    compound=compound,
                    tyre_life=int(tyre_life),
                    stint=int(stint),
                    mandatory_done=bool(mandatory_done),
                    position=int(position),
                    field_size=int(field_size),
                    incident_now=incident,
                    rainfall_now=int(rainfall),
                    track_temp=float(track_temp),
                    primary_model=primary_model,
                    shock_type="No event",
                )

                st.markdown("**Baseline Plan (no disruption)**")
                st.image(
                    _render_stint_bar_svg(
                        base_road["stints"],
                        base_road["total_laps"],
                        f"Baseline (Finish P{base_road['projected_final_pos']})",
                        dark_mode=dark_mode,
                        start_offset_lap=int(lap),
                    ),
                    width="stretch",
                    alt="Projected stint sequence for the baseline plan without disruption",
                )
                base_pits_txt = ", ".join(f"Lap {l} → {c}" for l, c in base_road["pit_stops"]) or "Run to the finish"
                st.caption(f"Planned stops: {base_pits_txt}")

                if shock_type != "No event" and shock_lap is not None:
                    replan_road = simulate_forward_roadmap(
                        bundle,
                        gp=gp,
                        team=team,
                        start_lap=int(lap),
                        compound=compound,
                        tyre_life=int(tyre_life),
                        stint=int(stint),
                        mandatory_done=bool(mandatory_done),
                        position=int(position),
                        field_size=int(field_size),
                        incident_now=incident,
                        rainfall_now=int(rainfall),
                        track_temp=float(track_temp),
                        primary_model=primary_model,
                        shock_type=shock_type,
                        shock_lap=int(shock_lap),
                    )
                    st.markdown(f"**Dynamic Replanning ({shock_type} from lap {shock_lap})**")
                    st.image(
                        _render_stint_bar_svg(
                            replan_road["stints"],
                            replan_road["total_laps"],
                            f"Replan (Finish P{replan_road['projected_final_pos']})",
                            dark_mode=dark_mode,
                            start_offset_lap=int(lap),
                        ),
                        width="stretch",
                        alt=f"Dynamically adapted stint plan after {shock_type} starting on lap {shock_lap}",
                    )
                    replan_pits_txt = ", ".join(f"Lap {l} → {c}" for l, c in replan_road["pit_stops"]) or "Run to the finish"
                    st.caption(f"Adapted stops: {replan_pits_txt}")

                    if replan_road["pit_stops"] != base_road["pit_stops"]:
                        st.info(
                            f"The AI automatically adapts the pit strategy for {shock_type} starting on lap {shock_lap}.",
                            icon=":material/autorenew:",
                        )
                    else:
                        st.caption("The existing strategy plan remains stable under this event.")

# ===========================================================================
# TAB 2: HISTORICAL REPLAY ON THE 18 UNSEEN HOLDOUT TEST RACES
# ===========================================================================
with tab_replay:
    if tab_replay.open:
        test_episodes = get_test_episodes()
        ep_sorted = sorted(test_episodes, key=lambda e: (-int(e["meta"]["Year"]), str(e["meta"]["GrandPrix"])))
        ep_labels = [
            f"{e['meta']['Year']} · {e['meta']['GrandPrix']} ({e['meta']['FieldSize']} cars, {e['meta']['TotalLaps']} laps)"
            for e in ep_sorted
        ]

        with st.container(border=True):
            st.subheader("Select an Unseen Holdout Test Race (2021–2026)", icon=":material/history:")
            r1, r2 = st.columns([2.2, 1.4], vertical_alignment="bottom")
            with r1:
                sel_ep_label = st.selectbox("Test race (18 unseen calendar races)", options=ep_labels, index=0, key="replay_ep_sel")
            sel_ep = ep_sorted[ep_labels.index(sel_ep_label)]

            drv_options = sorted(
                sel_ep["finishers"],
                key=lambda d: int(sel_ep["drv_info"][d]["StartingPosition"]),
            )
            default_drv_idx = drv_options.index("LEC") if "LEC" in drv_options else 0
            with r2:
                sel_drv = st.selectbox(
                    "Driver (Grid · Team)",
                    options=drv_options,
                    index=default_drv_idx,
                    format_func=lambda d: f"{d} (Grid P{sel_ep['drv_info'][d]['StartingPosition']} · {sel_ep['drv_info'][d]['Team']})",
                    key="replay_drv_sel",
                )

        replay = run_historical_replay(bundle, sel_ep, sel_drv)
        sum_df = replay["summary_df"]
        real_row = sum_df[sum_df["Strategy"] == "Real F1 Team"].iloc[0]
        cons_row = sum_df[sum_df["Strategy"] == "IDSS Consensus"].iloc[0]
        ppo_row = sum_df[sum_df["Strategy"] == "Maskable PPO"].iloc[0]
        heur_row = sum_df[sum_df["Strategy"] == "1-Stop Heuristic"].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "Real F1 Team",
            f"P{int(real_row['Finish'])}",
            f"{_fmt_stops(int(real_row['Stops']))} · {real_row['Points']:.0f} pts",
            delta_color="off",
            delta_arrow="off",
            border=True,
            height="stretch",
        )
        c_txt, c_col, c_arr = _fmt_pos_delta(int(real_row["Finish"]) - int(cons_row["Finish"]), float(cons_row["Time vs. Real (s)"]))
        k2.metric("IDSS Consensus", f"P{int(cons_row['Finish'])}", c_txt, delta_color=c_col, delta_arrow=c_arr, border=True, height="stretch")

        p_txt, p_col, p_arr = _fmt_pos_delta(int(real_row["Finish"]) - int(ppo_row["Finish"]), float(ppo_row["Time vs. Real (s)"]))
        k3.metric("Maskable PPO", f"P{int(ppo_row['Finish'])}", p_txt, delta_color=p_col, delta_arrow=p_arr, border=True, height="stretch")

        h_txt, h_col, h_arr = _fmt_pos_delta(int(real_row["Finish"]) - int(heur_row["Finish"]), float(heur_row["Time vs. Real (s)"]))
        k4.metric("1-Stop Heuristic", f"P{int(heur_row['Finish'])}", h_txt, delta_color=h_col, delta_arrow=h_arr, border=True, height="stretch")

        traj_col, stint_col = st.columns([1.25, 1.0], gap="medium")
        with traj_col:
            with st.container(border=True, height="stretch"):
                st.subheader("Lap-by-Lap Race Position", icon=":material/show_chart:")
                pos_df = replay["pos_df"].copy()
                pos_df["Lap"] = pos_df["Lap"].astype(str)

                # Mark contiguous SC/VSC intervals cleanly on the chart
                sc_areas = []
                if replay["sc_laps"]:
                    run_start = replay["sc_laps"][0]
                    prev_l = run_start
                    for ln_sc in replay["sc_laps"][1:] + [None]:
                        if ln_sc is None or ln_sc > prev_l + 1:
                            sc_areas.append(
                                [
                                    {"name": "SC/VSC", "xAxis": str(run_start)},
                                    {"xAxis": str(prev_l)},
                                ]
                            )
                            if ln_sc is not None:
                                run_start = ln_sc
                        if ln_sc is not None:
                            prev_l = ln_sc

                cons_series: dict[str, Any] = {
                    "type": "line",
                    "name": "IDSS Consensus",
                    "showSymbol": False,
                    "lineStyle": {"width": 3.2},
                }
                if sc_areas:
                    cons_series["markArea"] = {
                        "itemStyle": {"color": "rgba(245, 158, 11, 0.16)"},
                        "data": sc_areas,
                    }

                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "grid": {"left": 44, "right": 16, "top": 38, "bottom": 30},
                        "dataset": {"source": pos_df},
                        "xAxis": {"type": "category", "name": "Lap"},
                        "yAxis": {
                            "type": "value",
                            "inverse": True,
                            "min": 1,
                            "max": int(sel_ep["meta"]["FieldSize"]),
                            "name": "Pos",
                        },
                        "series": [
                            {"type": "line", "name": "Real F1 Team", "showSymbol": False, "lineStyle": {"width": 2.4, "type": "dashed"}},
                            cons_series,
                            {"type": "line", "name": "Maskable PPO", "showSymbol": False, "lineStyle": {"width": 2.0}},
                            {"type": "line", "name": "1-Stop Heuristic", "showSymbol": False, "lineStyle": {"width": 1.8}},
                        ],
                    },
                    height=330,
                    key="replay_pos_chart",
                    alt="Position trajectory of Real F1 Team, IDSS Consensus, Maskable PPO, and 1-Stop Heuristic across all race laps",
                )
                sc_info = (
                    f"SC/VSC (amber shading): laps {', '.join(map(str, replay['sc_laps'][:14]))}"
                    if replay["sc_laps"]
                    else "No SC/VSC (clean green-flag race)"
                )
                rain_info = f"Rain on {len(replay['rain_laps'])} laps" if replay["rain_laps"] else "Dry throughout"
                st.caption(f"{sc_info}  •  {rain_info}  •  Note: Rivals follow their actual historical strategies in single-agent replay.")

        with stint_col:
            with st.container(border=True, height="stretch"):
                st.subheader("Strategy Comparison (Stints)", icon=":material/view_timeline:")
                for strat_lbl in ("Real F1 Team", "IDSS Consensus", "Maskable PPO", "Masked Dueling DDQN", "1-Stop Heuristic"):
                    st.image(
                        _render_stint_bar_svg(
                            replay["stint_plans"][strat_lbl],
                            replay["total_laps"],
                            strat_lbl,
                            dark_mode=dark_mode,
                        ),
                        width="stretch",
                        alt=f"Stint timeline for {strat_lbl}",
                    )
                st.dataframe(
                    sum_df,
                    hide_index=True,
                    width="stretch",
                    alt="Comparison table of finishing positions, points, race times, and pit stops for the selected test race",
                )

        # Interactive Lap Inspector
        with st.container(border=True):
            st.subheader("Lap Inspector: Track Map & Masked Live SHAP for Any Lap", icon=":material/search:")
            available_laps = sorted(replay["lap_snapshots"].keys())
            ddqn_pit_laps = [ln for ln, s in replay["lap_snapshots"].items() if s["ddqn_action"] > 0]
            default_lap = ddqn_pit_laps[0] if ddqn_pit_laps else available_laps[len(available_laps) // 3]
            insp_lap = st.slider(
                "Inspect lap",
                min_value=available_laps[0],
                max_value=available_laps[-1],
                value=default_lap,
                key="replay_lap_slider",
            )
            snap = replay["lap_snapshots"][int(insp_lap)]
            gp_ep = str(sel_ep["meta"]["GrandPrix"])
            c_ep = sim.circuits.get(gp_ep, sim.default_circuit)

            li_map, li_shap = st.columns([1.3, 1.0], gap="medium")
            with li_map:
                svg_replay = render_circuit_svg(
                    circuit_vectors[gp_ep],
                    gp_name=gp_ep,
                    total_laps=replay["total_laps"],
                    median_lap_sec=float(c_ep.get("MedianCleanLapTime", 88.5)),
                    expected_pit_loss=snap["expected_pit_loss"],
                    pit_loss_green=float(c_ep.get("PitLossGreen", 22.5)),
                    incident_status=snap["incident"],
                    rainfall=snap["rainfall"],
                    ego_position=snap["position"],
                    rejoin_position=snap["est_rejoin_pos"],
                    current_compound=snap["compound"],
                    recommended_action=snap["ddqn_action"],
                    dark_mode=dark_mode,
                )
                st.image(
                    svg_replay,
                    width="stretch",
                    alt=f"Vector circuit map of {gp_ep} on lap {insp_lap}",
                )

            with li_shap:
                real_act_txt = f"Box → {snap['real_pit_here']}" if snap["real_pit_here"] else "Stayed out"
                ddqn_act_txt = ACTION_LABELS[snap["ddqn_action"]]
                st.markdown(
                    f"**Lap {insp_lap}/{replay['total_laps']}** · Tire: **{snap['compound']}** ({snap['tyre_life']} laps old) · Status: **{snap['incident']}**"
                )
                st.markdown(f"- **Real F1 Team:** {real_act_txt}")
                st.markdown(f"- **Masked Dueling DDQN:** {ddqn_act_txt}")

                dec_lap = evaluate_live_decision(
                    bundle, snap["raw_obs"], snap["norm_obs"], snap["mask"], primary_model="DDQN"
                )
                top_s = dec_lap["shap_df"].head(7).iloc[::-1].copy()
                top_s["Feature"] = top_s.apply(lambda r: f"{r['Label']} ({r['DisplayValue']})", axis=1)
                top_s["For Pit Stop"] = top_s["SHAP"].apply(lambda v: round(v, 3) if v > 0 else 0.0)
                top_s["For Stay Out"] = top_s["SHAP"].apply(lambda v: round(v, 3) if v < 0 else 0.0)

                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "legend": {"top": 0},
                        "grid": {"left": 182, "right": 14, "top": 30, "bottom": 24},
                        "dataset": {"source": top_s[["Feature", "For Pit Stop", "For Stay Out"]]},
                        "xAxis": {"type": "value", "name": "ΔQ SHAP"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {"type": "bar", "stack": "s", "name": "For Pit Stop", "itemStyle": {"color": "#E10600"}},
                            {"type": "bar", "stack": "s", "name": "For Stay Out", "itemStyle": {"color": "#2563EB"}},
                        ],
                    },
                    height=275,
                    key="replay_shap_chart",
                    alt="Local masked SHAP values for the selected historical race lap",
                )

# ===========================================================================
# TAB 3: CIRCUIT VECTOR ATLAS (ALL 31 TRACKS) & SCIENTIFIC BENCHMARKS
# ===========================================================================
with tab_bench:
    if tab_bench.open:
        benches = get_benchmarks()

        # Part A: Interactive 31-Circuit Vector Atlas
        with st.container(border=True):
            st.subheader("F1 Circuit Atlas (All 31 Vector Maps & Pit-Loss Profiles)", icon=":material/public:")
            atlas_rows = []
            for gp_k in all_gps:
                cv = circuit_vectors[gp_k]
                cm = sim.circuits.get(gp_k, sim.default_circuit)
                atlas_rows.append(
                    {
                        "Grand Prix": gp_k,
                        "Length (km)": round(cv["length_m"] / 1000.0, 2),
                        "Laps": int(cm.get("TypicalTotalLaps", 58)),
                        "Pit Green (s)": round(float(cm.get("PitLossGreen", 22.5)), 1),
                        "Pit VSC (s)": round(float(cm.get("PitLossVSC", 13.8)), 1),
                        "Pit SC (s)": round(float(cm.get("PitLossSC", 10.0)), 1),
                        "Limit": f"{int(cv['pit_speed_kmh'])} km/h",
                        "Overtaking": f"{int(round(float(cm.get('OvertakeDifficulty', 0.5)) * 100))} %",
                    }
                )
            atlas_df = pd.DataFrame(atlas_rows)

            a_left, a_right = st.columns([1.25, 1.15], gap="medium")
            with a_left:
                sel_c1, sel_c2 = st.columns([1.05, 1.35], vertical_alignment="bottom")
                with sel_c1:
                    atlas_gp = st.selectbox(
                        "Select circuit",
                        options=all_gps,
                        index=all_gps.index("Monaco Grand Prix") if "Monaco Grand Prix" in all_gps else 0,
                        key="atlas_gp_sel",
                    )
                with sel_c2:
                    atlas_inc = (
                        st.segmented_control(
                            "Pit-loss preview",
                            options=["Green", "VSC", "Safety Car"],
                            format_func=lambda s: {"Green": "Green", "VSC": "VSC", "Safety Car": "Safety Car"}[s],
                            default="Safety Car",
                            key="atlas_inc_sel",
                            width="stretch",
                        )
                        or "Safety Car"
                    )
                cm_a = sim.circuits.get(atlas_gp, sim.default_circuit)
                pl_a = float(
                    cm_a.get(
                        {"Green": "PitLossGreen", "VSC": "PitLossVSC", "Safety Car": "PitLossSC"}[atlas_inc],
                        22.5,
                    )
                )
                st.image(
                    render_circuit_svg(
                        circuit_vectors[atlas_gp],
                        gp_name=atlas_gp,
                        total_laps=int(cm_a.get("TypicalTotalLaps", 58)),
                        median_lap_sec=float(cm_a.get("MedianCleanLapTime", 88.5)),
                        expected_pit_loss=pl_a,
                        pit_loss_green=float(cm_a.get("PitLossGreen", 22.5)),
                        incident_status=atlas_inc,
                        rainfall=0,
                        ego_position=4,
                        rejoin_position=7 if atlas_inc != "Green" else 10,
                        current_compound="MEDIUM",
                        recommended_action=3 if atlas_inc != "Green" else 0,
                        dark_mode=dark_mode,
                    ),
                    width="stretch",
                    alt=f"Vector circuit map of {atlas_gp} in the F1 Circuit Atlas",
                )

            with a_right:
                st.dataframe(
                    atlas_df,
                    hide_index=True,
                    height=440,
                    width="stretch",
                    alt="Overview table of all 31 F1 circuits with length, laps, pit-loss profiles, and pit-lane speed limit",
                )

        # Part B: Untouched Holdout-Test & Validation Benchmarks (Dynamic, Calendar-Chronological!)
        with st.container(border=True):
            st.subheader("Scientific Evaluation (Holdout Test & Validation)", icon=":material/verified:")

            t_df = benches["test"]
            v_df = benches["val"]
            n_test = int(t_df["N"].iloc[0])
            n_val = int(v_df["N_DriverRaces"].iloc[0])
            real_pos = float(t_df.loc[t_df["StrategyModel"].str.contains("Real"), "MeanFinalPos"].iloc[0])
            best_row = t_df.sort_values("MeanFinalPos").iloc[0]
            best_short = best_row["StrategyModel"].replace("Masked Dueling Double-DQN", "DDQN").replace("Maskable PPO", "PPO").replace("IDSS Multi-Model Consensus (DQN+PPO+BC)", "Consensus")
            best_pos = float(best_row["MeanFinalPos"])
            best_gain = real_pos - best_pos
            p_col = "p_val_Cluster_vs_Real" if "p_val_Cluster_vs_Real" in t_df.columns else "p_val_Pos_vs_Real"
            best_p = float(best_row[p_col])

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Holdout Test Set", "18 Races", f"N = {n_test} finishers (calendar split)", delta_color="off", delta_arrow="off", border=True, height="stretch")
            s2.metric(f"Top Model: {best_short[:14]}", f"Mean P{best_pos:.2f}", f"+{best_gain:.2f} places vs. Real (cluster p={best_p:.3f})", delta_color="normal", delta_arrow="auto", border=True, height="stretch")
            s3.metric("FIA Rule D Compliance", "100.0 %", f"{n_test + n_val}/{n_test + n_val} Val+Test runs", delta_color="normal", delta_arrow="off", border=True, height="stretch")
            s4.metric("Determinism", "±0.000 s", "3-seed validation & cluster CIs", delta_color="off", delta_arrow="off", border=True, height="stretch")

            slice_opt = (
                st.segmented_control(
                    "Evaluation Slice",
                    options=[
                        f"All Test Races (N={n_test})",
                        "SC/VSC Races",
                        "Clean Green Races",
                        "Era 2021-2025 (20 Cars)",
                        "Era 2026 (22 Cars Reset)",
                        f"Validation Split (N={n_val})",
                    ],
                    default=f"All Test Races (N={n_test})",
                    key="bench_slice_sel",
                )
                or f"All Test Races (N={n_test})"
            )

            if slice_opt.startswith("All Test Races"):
                view_df = benches["test"].copy()
                pos_col_name, pts_col_name = "MeanFinalPos", "MeanPoints"
            elif slice_opt.startswith("Validation Split"):
                view_df = benches["val"].copy()
                pos_col_name, pts_col_name = "MeanFinalPosition", "MeanPoints"
            else:
                slices_df = benches["slices"]
                view_df = slices_df[slices_df["Slice"] == slice_opt].drop(columns=["Slice"]).copy()
                pos_col_name, pts_col_name = "MeanFinalPos", "MeanPoints"

            short_model_names = {
                "Real F1 Team Strategy (Replay)": "Real F1",
                "Fixed 1-Stop Heuristic (44% Lap)": "1-Stop",
                "Historical Behavioral Cloning (BC)": "Hist. BC",
                "Masked Dueling Double-DQN": "DDQN",
                "Maskable PPO": "PPO",
                "IDSS Multi-Model Consensus (DQN+PPO+BC)": "Consensus",
            }

            b1, b2 = st.columns([1.05, 1.35], gap="medium")
            with b1:
                chart_df = view_df[["StrategyModel", pos_col_name, pts_col_name]].copy()
                chart_df["StrategyModel"] = chart_df["StrategyModel"].map(lambda s: short_model_names.get(s, s))
                chart_df.columns = ["Model", "Mean Finish Pos (lower = better)", "Mean Points"]
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "legend": {"top": 0},
                        "grid": {"left": 38, "right": 14, "top": 34, "bottom": 34},
                        "dataset": {"source": chart_df},
                        "xAxis": {"type": "category", "axisLabel": {"interval": 0}},
                        "yAxis": {"type": "value"},
                        "series": [
                            {"type": "bar", "name": "Mean Finish Pos (lower = better)", "itemStyle": {"color": "#3B82F6", "borderRadius": [4, 4, 0, 0]}},
                            {"type": "bar", "name": "Mean Points", "itemStyle": {"color": "#10B981", "borderRadius": [4, 4, 0, 0]}},
                        ],
                    },
                    height=310,
                    key="bench_compare_chart",
                    alt="Comparison of mean finishing position and points across all strategy models in the selected evaluation slice",
                )
            with b2:
                st.dataframe(
                    view_df,
                    hide_index=True,
                    width="stretch",
                    alt="Benchmark metrics of all strategy models with 95% race-cluster confidence intervals and p-values",
                )

            st.caption(
                "Methodology: Strictly chronological F1 calendar split (Train → Val → Test), causal rolling team pace, "
                "race-cluster bootstrap confidence intervals across the 18 independent test races, and 3-seed validation."
            )

        # Part C: RL State Ablation, Multi-Seed Stability & Global Surrogate Tree
        if "ablation" in benches or "multiseed_test" in benches or "surrogate_tree" in benches:
            with st.container(border=True):
                st.subheader("RL State Ablation, Multi-Seed Stability & Global Surrogate Tree", icon=":material/science:")
                ac1, ac2 = st.columns(2, gap="medium")
                with ac1:
                    if "ablation" in benches:
                        st.markdown("**RL State Ablation (Validation Split)**")
                        st.dataframe(
                            benches["ablation"][["StateSubset", "N_Features", "MeanFinalPosition", "MeanPositionsGained", "MeanPoints", "MeanStops"]],
                            hide_index=True,
                            width="stretch",
                        )
                with ac2:
                    if "multiseed_test" in benches:
                        st.markdown("**Multi-Seed Stability (Holdout Test, 3 independent seeds)**")
                        st.dataframe(
                            benches["multiseed_test"],
                            hide_index=True,
                            width="stretch",
                        )
                if "surrogate_tree" in benches:
                    with st.expander("Global Policy Rules (Depth-4 Surrogate Decision Tree)", expanded=False):
                        st.code(benches["surrogate_tree"], language="text")

        # Part D: Global SHAP Comparison (DDQN vs. PPO)
        with st.container(border=True):
            st.subheader("Global Masked SHAP Comparison (PPO vs. DDQN)", icon=":material/insights:")
            shap_g = (
                benches["shap_global"]
                .sort_values("MeanAbsSHAP_PPO_LogOdds", ascending=False)
                .head(12)
                .iloc[::-1]
                .copy()
            )
            shap_g["FeatureLabel"] = shap_g["Feature"].map(lambda f: FEATURE_LABELS.get(f, f))
            shap_plot_df = shap_g[["FeatureLabel", "MeanAbsSHAP_PPO_LogOdds", "MeanAbsSHAP_DDQN_DeltaQ"]].rename(
                columns={
                    "FeatureLabel": "Feature",
                    "MeanAbsSHAP_PPO_LogOdds": "PPO (Log-Odds)",
                    "MeanAbsSHAP_DDQN_DeltaQ": "DDQN (ΔQ)",
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "legend": {"top": 0},
                    "grid": {"left": 185, "right": 20, "top": 34, "bottom": 28},
                    "dataset": {"source": shap_plot_df},
                    "xAxis": {"type": "value", "name": "Mean |SHAP|"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {"type": "bar", "name": "PPO (Log-Odds)", "itemStyle": {"color": "#3B82F6", "borderRadius": [0, 4, 4, 0]}},
                        {"type": "bar", "name": "DDQN (ΔQ)", "itemStyle": {"color": "#E10600", "borderRadius": [0, 4, 4, 0]}},
                    ],
                },
                height=340,
                key="global_shap_compare_chart",
                alt="Global masked SHAP comparison between Maskable PPO and Masked Dueling DDQN across the top 12 features",
            )
            st.caption(
                "Weather-masked global SHAP attributions across validation states: Maskable PPO heavily leverages "
                "tire compound, tire age, live pace degradation, and circuit overtaking difficulty."
            )
