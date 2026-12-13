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
from utils.xai_cbr import build_cbr_trajectory_chart, explain_cbr  # noqa: E402
from utils.xai_dqn import explain_dqn, load_dqn_models  # noqa: E402
from utils.xai_rollout import build_what_if_chart  # noqa: E402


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


@st.cache_resource(show_spinner="Loading strategy models...")
def get_models():
    return load_dqn_models()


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


# Slim top header: page title, active race settings, and settings button
max_laps = MAX_LAPS_BY_GP[cfg["circuit"]]
ref_txt = "Auto ref" if cfg["reference_year"] == "Auto" else f"Ref {cfg['reference_year']}"
head_l, head_r = st.columns([12, 1], vertical_alignment="center")
with head_l:
    st.subheader("Strategy Overview & Explainability", anchor=False)
    st.caption(
        f"**{cfg['circuit']}** ({max_laps} laps) · Grid P{cfg['start_pos']} · "
        f"Top-{cfg['k_cases']} CBR · Pit delta {cfg['team_pit_delta']:+.1f} s · {ref_txt}"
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
st.session_state["xai_lap"] = max(2, min(int(st.session_state["xai_lap"]), max_laps))


def _advance_laps(delta: int) -> None:
    # Step lap and tire age together to simulate race progression
    cur_lap = int(st.session_state["xai_lap"])
    new_lap = min(max_laps, cur_lap + delta)
    st.session_state["xai_lap"] = new_lap
    st.session_state["xai_tyre_age"] = min(65, int(st.session_state["xai_tyre_age"]) + (new_lap - cur_lap))


def _shift_tyre_age(delta: int) -> None:
    # Adjust tire age independently in +/-5 lap steps within valid bounds
    st.session_state["xai_tyre_age"] = max(1, min(65, int(st.session_state["xai_tyre_age"]) + delta))


TIRE_LABELS = {"SOFT": "🔴 Soft", "MEDIUM": "🟡 Med", "HARD": "⚪ Hard", "INTERMEDIATE": "🟢 Inter", "WET": "🔵 Wet"}
STATUS_LABELS = {"Green": "🟢 Green", "Yellow flag": "🟡 Yel", "VSC": "🟠 VSC", "Safety car": "⚠️ SC", "Red flag": "🔴 Red"}
WEATHER_LABELS = {"Dry": ":material/wb_sunny: Dry", "Rain": ":material/rainy: Rain"}

# Compact 3-row live race cockpit
with st.container(border=True):
    r1 = st.columns([1.8, 2.0, 0.9, 1.0, 1.0], vertical_alignment="bottom")
    with r1[0]:
        lap_in, btn5 = st.columns([1.4, 0.7], vertical_alignment="bottom")
        with lap_in:
            lap = st.number_input(f"Lap (max {max_laps})", 2, max_laps, step=1, key="xai_lap")
        with btn5:
            st.button("+5", on_click=_advance_laps, args=(5,), help="Advance lap & tire age by +5", width="stretch")
    with r1[1]:
        age_in, btn_am5, btn_ap5 = st.columns([1.2, 0.65, 0.65], vertical_alignment="bottom")
        with age_in:
            tyre_age = st.number_input("Tire age", 1, 65, step=1, key="xai_tyre_age")
        with btn_am5:
            st.button("-5", on_click=_shift_tyre_age, args=(-5,), help="Decrease tire age by 5", key="age_m5", width="stretch")
        with btn_ap5:
            st.button("+5", on_click=_shift_tyre_age, args=(5,), help="Increase tire age by 5", key="age_p5", width="stretch")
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
        # Other tires can only exist once at least one stop has been completed
        used_compounds = st.multiselect(
            "Other tires already used (FIA Rule D)", list(TIRE_LABELS),
            format_func=TIRE_LABELS.get, key="xai_used_compounds", disabled=(stops_done == 0),
        )
    if tyre_age > lap:
        st.caption("Tire age exceeds current lap (used qualifying set assumed).")

# Evaluate all 3 active strategy systems (DQN NN, DQN RF, CBR)
res = get_models()
is_rain = weather == "Rain"
ref_tuple = None if cfg["reference_year"] == "Auto" else (int(cfg["reference_year"]), cfg["circuit"])

sc = dqn_live.Scenario(
    circuit=cfg["circuit"], lap=int(lap), compound=compound, tyre_age=int(tyre_age),
    position=int(position), gap_ahead=float(gap_ahead), gap_behind=float(gap_behind),
    incident=incident, rain=is_rain, track_temp=float(track_temp), start_pos=int(cfg["start_pos"]),
    compounds_used=tuple(used_compounds) if stops_done > 0 else (), stops_done=int(stops_done),
    follow_reference_events=bool(cfg["follow_reference_events"]),
    team_pit_delta=float(cfg["team_pit_delta"]), reference=ref_tuple,
)

env_nn, info_nn = dqn_live.build_env(sc, res["races"], res["pace_nn"])
r_nn = explain_dqn("nn", res, env_nn, info_nn, (float(gap_ahead), float(gap_behind)), rain=is_rain)

env_rf, info_rf = dqn_live.build_env(sc, res["races"], res["pace_rf"])
r_rf = explain_dqn("rf", res, env_rf, info_rf, (float(gap_ahead), float(gap_behind)), rain=is_rain)

q_cbr = {
    "GrandPrix": cfg["circuit"], "IncidentStatus": incident, "Rainfall": 1 if is_rain else 0,
    "Compound": compound, "RaceProgress": float(lap) / max(1, max_laps), "TyreLife": int(tyre_age),
    "TrackTemp": float(track_temp), "Position": int(position), "GapToCarAhead": float(gap_ahead),
}
r_cbr = explain_cbr(CBR_DF, q_cbr, DEFAULT_WEIGHTS, CBR_BOUNDS, k=int(cfg["k_cases"]))

# Row 1: 3 Verdict & Score Summary Cards (Green = Stay out, Orange = Pit next lap, Red = Box now)
dqn_help = "Official tau-calibrated probability that another independently trained seed takes the same decision (stay vs. pit)."
cbr_best_txt = (
    f"Best match: {r_cbr['cases_df'].iloc[0]['Case']} (Lap {r_cbr['cases_df'].iloc[0]['Lap']})"
    if not r_cbr.get("empty") else "No historical match"
)
cards = [
    ("DQN (NN)", r_nn["action"], r_nn["is_pit"], r_nn["pit_next_lap"], f"Pit next lap → {r_nn['next_compound']}" if r_nn["next_compound"] else "Pit next lap", r_nn["plan_text"], "Model Confidence", r_nn["confidence_pct"], dqn_help, r_nn["seed_text"], r_nn["source"]),
    ("DQN (RF)", r_rf["action"], r_rf["is_pit"], r_rf["pit_next_lap"], f"Pit next lap → {r_rf['next_compound']}" if r_rf["next_compound"] else "Pit next lap", r_rf["plan_text"], "Model Confidence", r_rf["confidence_pct"], dqn_help, r_rf["seed_text"], r_rf["source"]),
    ("CBR (Top-k)", r_cbr["action"], r_cbr["is_pit"], r_cbr.get("pit_next_lap", False), f"Pit soon (1–2 laps) → {r_cbr['next_compound']}" if r_cbr.get("next_compound") else "Pit soon (1–2 laps)", r_cbr.get("plan_text", ""), "Top-1 Similarity", r_cbr.get("top1_sim", 0.0), "Official CBR similarity (%) of the closest historical F1 race state.", cbr_best_txt, "Case-Based"),
]
n_pit = sum(1 for c in cards if c[2])
n_next = sum(1 for c in cards if c[3])
next_txt = f" · {n_next}/3 Pit soon" if n_next else ""
st.caption(f"**Strategy Consensus:** {n_pit}/3 Box now{next_txt} · {3 - n_pit - n_next}/3 Stay out")

cols = st.columns(3)
for col, (title, action, is_pit, pit_next, soon_lbl, plan, metric_lbl, score, help_txt, sub, badge) in zip(cols, cards):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            if is_pit:
                st.error(f"**{action}**", icon=":material/tire_repair:")
            elif pit_next:
                st.warning(f"**{soon_lbl}**", icon=":material/schedule:")
            else:
                st.success(f"**{action}**", icon=":material/directions_car:")
            st.caption(f"**{plan}**")
            st.metric(metric_lbl, f"{score:.1f} %", help=help_txt)
            if badge == "Rule Override":
                st.badge(badge, color="orange")
            st.caption(sub)

# Row 2: Detail Explainability Tabs (DQN Simulation vs. CBR Historical Cases)
tab_dqn, tab_cbr = st.tabs(["DQN Explainability (NN & RF)", "CBR Explainability (Historical Cases)"])

with tab_dqn:
    info_l, info_r = st.columns([4.5, 1.2], vertical_alignment="center")
    with info_l:
        if r_nn["gap_adjustment"]:
            st.caption(f":orange[{r_nn['gap_adjustment']}]")
        else:
            st.caption(f"DQN simulator reference field: **{r_nn['ref_race']}** (entered gaps match rival spacing).")
    with info_r:
        with st.popover("Simulator info", icon=":material/info:", type="tertiary", width="stretch"):
            st.markdown(
                f"**Reference field (`{r_nn['ref_race']}`)**\n"
                "The DQN simulator replays the 19 rival cars from a real historical race at this circuit and inserts your car at the chosen lap and position.\n\n"
                "**Why gaps can be adjusted**\n"
                "Rival cars keep their real historical spacing, so the total gap between the car ahead and the car behind is fixed. "
                "Your car is placed using your requested *Gap ahead*, which fixes the remaining *Gap behind* (if too tight, you are placed in the middle).\n\n"
                "**Pit loss & Estimated rejoin**\n"
                "*Pit loss* is the circuit's historical median time lost for a stop under the current track status (0 s under Red Flag). "
                "*Estimated rejoin* adds this time loss to your race time and checks where you exit in the reference field."
            )

    q_col_cfg = {
        "Q-Value": st.column_config.NumberColumn(format="%.3f"),
        "Gap to #1": st.column_config.NumberColumn(format="%.3f"),
    }
    top_l, top_r = st.columns(2)
    for col, title, r in ((top_l, "DQN (NN) · Decision Drivers & Q-Values", r_nn), (top_r, "DQN (RF) · Decision Drivers & Q-Values", r_rf)):
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                if r["override_reason"]:
                    st.warning(r["override_reason"])
                    st.caption("Raw Q-network preference before rule override:")
                for line in r["why_lines"]:
                    st.markdown(f"- {line}")
                st.caption(f"Pit loss: **{r['pit_loss_s']} s** · Estimated rejoin: **P{r['rejoin_pos']}**")
                for note in r["notes"]:
                    st.caption(f":orange[{note}]")

                if r["driver_effects"] and r["driver_pair"]:
                    chosen_lbl, alt_lbl = r["driver_pair"]
                    st.caption(f"**Decision drivers ({chosen_lbl} vs. {alt_lbl})** — positive supports choice, negative favors alternative")
                    d_df = pd.DataFrame({"Factor": list(r["driver_effects"]), "Impact on Q-gap": list(r["driver_effects"].values())})
                    st.bar_chart(d_df, x="Factor", y="Impact on Q-gap", horizontal=True, sort=False, height=220)
                else:
                    st.caption("Only Stay out is legal on this lap — no alternative comparison available.")

                q_note = " — in rain all pit actions fit Intermediate (best Q shown)" if r["env_rain"] else ""
                st.caption(f"**Action ranking & Q-values** — higher Q-value = better option{q_note}")
                st.dataframe(pd.DataFrame(r["q_table"]), hide_index=True, width="stretch", column_config=q_col_cfg)
                q_df = pd.DataFrame({"Action": list(r["q_values"]), "Q-Value": list(r["q_values"].values())})
                st.bar_chart(q_df, x="Action", y="Q-Value", horizontal=True, sort=False, height=150)

    # Always-visible counterfactual race trajectory (Chosen vs. Alternative)
    with st.container(border=True):
        st.markdown("**What-if Race Trajectory · Chosen vs. Alternative**")
        ctrl_l, ctrl_r = st.columns(2)
        with ctrl_l:
            sim_pick = st.segmented_control(
                "Simulator model", ["nn", "rf"],
                format_func={"nn": "DQN (NN)", "rf": "DQN (RF)"}.get,
                default="nn", key="xai_rollout_sim",
            ) or "nn"
        with ctrl_r:
            view_pick = st.segmented_control(
                "View", ["position", "time"],
                format_func={"position": "Race Position", "time": "Time Delta (s)"}.get,
                default="position", key="xai_rollout_view",
            ) or "position"
        fig, header, caveat = build_what_if_chart(
            env_nn if sim_pick == "nn" else env_rf, res, sim_pick, r_nn["ref_race"], metric=view_pick,
        )
        if header:
            st.caption(header)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")
        st.caption(caveat)

with tab_cbr:
    if not r_cbr.get("empty"):
        cbr_l, cbr_r = st.columns([1.0, 1.35])
        with cbr_l:
            with st.container(border=True):
                st.markdown("**Case #1 Match Breakdown**")
                st.caption(f"Total similarity: **{r_cbr['top1_sim']:.1f} %** (= sum of bars; `w` = active weight)")
                if r_cbr["boost_active"]:
                    st.caption(":orange[3x Track status weight boost active for non-green flag.]")
                c_df = pd.DataFrame({"Feature": list(r_cbr["contributions"]), "Contribution (+pp)": list(r_cbr["contributions"].values())})
                st.bar_chart(c_df, x="Feature", y="Contribution (+pp)", horizontal=True, sort=False, height=270)
        with cbr_r:
            with st.container(border=True):
                n_all = len(r_cbr["cases_df"])
                n_shown = len(r_cbr["trajectories"])
                st.markdown(f"**Historical Race Trajectories (Top-{n_shown})**")
                cap_extra = f"Showing top-{n_shown} of {n_all} cases · " if n_all > n_shown else ""
                st.caption(f"{cap_extra}Real historical positions after matched lap (diamonds = actual pit stops).")
                cbr_fig = build_cbr_trajectory_chart(r_cbr["trajectories"])
                if cbr_fig is not None:
                    st.plotly_chart(cbr_fig, width="stretch")

        # Full-width historical cases table underneath for crisp readability across all 6 columns
        with st.container(border=True):
            st.markdown(f"**Top-{len(r_cbr['cases_df'])} Most Similar Historical F1 Race States**")
            st.dataframe(r_cbr["cases_df"], hide_index=True, width="stretch")
