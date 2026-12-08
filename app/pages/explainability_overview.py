import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from stable_baselines3 import DQN

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dqn_sim import live as dqn_live  # noqa: E402
from dqn_sim import loader as dqn_loader  # noqa: E402
from utils.cbr import load_and_prepare_data  # noqa: E402
from utils.xai import build_victor_obs, explain_dqn_decision  # noqa: E402


@st.cache_data
def get_circuit_info() -> tuple[list[str], dict[str, list[int]], dict[str, int]]:
    # Intersect CBR and DQN circuits so every choice works for all models
    cbr_df, _, _ = load_and_prepare_data("data/f1_race_states_combined_2021_2026.csv")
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
    return circuits, years_by_gp, max_laps_by_gp


CIRCUITS, YEARS_BY_GP, MAX_LAPS_BY_GP = get_circuit_info()

# Initialize per-race settings once per session
if "xai_cfg" not in st.session_state:
    default_gp = "Spanish Grand Prix" if "Spanish Grand Prix" in CIRCUITS else CIRCUITS[0]
    st.session_state["xai_cfg"] = {
        "circuit": default_gp,
        "start_pos": 5,
        "air_temp": 25.0,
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
    air_temp = st.slider("Air temp (°C, Victor RF+RL)", 10.0, 45.0, float(cfg["air_temp"]), 0.5)
    k_cases = st.slider("Top-k similar cases (CBR)", 1, 20, int(cfg["k_cases"]))

    with st.expander("Advanced DQN Settings", expanded=False):
        team_pit_delta = st.slider("Team pit-stop delta (s)", -1.5, 2.0, float(cfg["team_pit_delta"]), 0.1)
        follow_ref = st.checkbox(
            "Follow reference race future events (SC/VSC)",
            value=bool(cfg["follow_reference_events"]),
        )
        year_opts = ["Auto"] + [str(y) for y in YEARS_BY_GP[circuit]]
        cur_ref = cfg["reference_year"] if cfg["reference_year"] in year_opts else "Auto"
        ref_year = st.selectbox("Reference race year", year_opts, index=year_opts.index(cur_ref))

    if st.button("Save settings", type="primary", width="stretch"):
        st.session_state["xai_cfg"] = {
            "circuit": circuit,
            "start_pos": int(start_pos),
            "air_temp": float(air_temp),
            "k_cases": int(k_cases),
            "team_pit_delta": float(team_pit_delta),
            "follow_reference_events": bool(follow_ref),
            "reference_year": ref_year,
        }
        st.rerun()


# Slim top bar: active per-race settings on the left, settings gear button on the right
max_laps = MAX_LAPS_BY_GP[cfg["circuit"]]
ref_txt = "Auto ref" if cfg["reference_year"] == "Auto" else f"Ref {cfg['reference_year']}"
head_l, head_r = st.columns([12, 1], vertical_alignment="center")
with head_l:
    st.caption(
        f"**{cfg['circuit']}** ({max_laps} laps) · Grid P{cfg['start_pos']} · Air {cfg['air_temp']:.1f} °C · "
        f"Top-{cfg['k_cases']} CBR · Pit delta {cfg['team_pit_delta']:+.1f} s · {ref_txt}"
    )
with head_r:
    if st.button("", icon=":material/settings:", help="Open race settings", width="content"):
        open_race_settings()

# Initialize live race state defaults once
LIVE_DEFAULTS = {
    "xai_lap": min(20, max_laps),
    "xai_tyre_age": 12,
    "xai_pos": 5,
    "xai_gap_ahead": 1.4,
    "xai_gap_behind": 1.8,
    "xai_compound": "MEDIUM",
    "xai_incident": "Green",
    "xai_weather": "Dry",
    "xai_track_temp": 34.0,
    "xai_stops_done": 0,
    "xai_used_compounds": [],
}
for k, v in LIVE_DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state["xai_lap"] = min(int(st.session_state["xai_lap"]), max_laps)


def _advance_laps(delta: int) -> None:
    # Step lap and tire age together to simulate race progression
    cur_lap = int(st.session_state["xai_lap"])
    new_lap = min(max_laps, cur_lap + delta)
    actual_step = new_lap - cur_lap
    st.session_state["xai_lap"] = new_lap
    st.session_state["xai_tyre_age"] = min(65, int(st.session_state["xai_tyre_age"]) + actual_step)


TIRE_LABELS = {
    "SOFT": "🔴 Soft",
    "MEDIUM": "🟡 Med",
    "HARD": "⚪ Hard",
    "INTERMEDIATE": "🟢 Inter",
    "WET": "🔵 Wet",
}
STATUS_LABELS = {
    "Green": "🟢 Green",
    "Yellow flag": "🟡 Yel",
    "VSC": "🟠 VSC",
    "Safety car": "⚠️ SC",
    "Red flag": "🔴 Red",
}
WEATHER_LABELS = {
    "Dry": ":material/wb_sunny: Dry",
    "Rain": ":material/rainy: Rain",
}

# Compact live-race cockpit keeping vertical space free for outputs below
with st.container(border=True):
    # Row 1: Lap (+1 / +5 quick step) and fast-changing per-lap telemetry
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

    # Row 2: One-click visual selectors for tire, track status, and weather
    r2 = st.columns([1.7, 1.9, 0.9], vertical_alignment="bottom")
    with r2[0]:
        compound = (
            st.segmented_control(
                "Current tire",
                options=list(TIRE_LABELS),
                format_func=TIRE_LABELS.get,
                key="xai_compound",
                width="stretch",
            )
            or "MEDIUM"
        )
    with r2[1]:
        incident = (
            st.segmented_control(
                "Track status",
                options=list(STATUS_LABELS),
                format_func=STATUS_LABELS.get,
                key="xai_incident",
                width="stretch",
            )
            or "Green"
        )
    with r2[2]:
        weather = (
            st.segmented_control(
                "Weather",
                options=list(WEATHER_LABELS),
                format_func=WEATHER_LABELS.get,
                key="xai_weather",
                width="stretch",
            )
            or "Dry"
        )

    # Row 3: Slower-changing stint & track temperature context
    r3 = st.columns([1.0, 1.0, 2.5], vertical_alignment="bottom")
    with r3[0]:
        track_temp = st.number_input("Track temp (°C)", 10.0, 60.0, step=0.5, key="xai_track_temp")
    with r3[1]:
        stops_done = st.number_input("Stops done", 0, 5, step=1, key="xai_stops_done")
    with r3[2]:
        used_compounds = st.multiselect(
            "Other tires already used (FIA Rule D)",
            options=list(TIRE_LABELS),
            format_func=TIRE_LABELS.get,
            key="xai_used_compounds",
        )


@st.cache_resource(show_spinner="Loading RL models (Benjamin NN/RF & Victor RF+RL)...")
def get_rl_models() -> dict:
    # Load all pretrained RL models once per session
    return {
        "races": dqn_loader.load_races(),
        "pace_nn": dqn_loader.load_pace("nn"),
        "pace_rf": dqn_loader.load_pace("rf"),
        "dqn_nn": dqn_loader.load_dqn("nn"),
        "dqn_rf": dqn_loader.load_dqn("rf"),
        "victor": DQN.load(ROOT_DIR / "app" / "models" / "dqn_f1_rf.zip", device="cpu"),
    }


models = get_rl_models()
is_rain = weather == "Rain"
ref_tuple = None if cfg["reference_year"] == "Auto" else (int(cfg["reference_year"]), cfg["circuit"])

# Build shared Scenario for Benjamin's NN and RF environments (starts from lap 2)
sc = dqn_live.Scenario(
    circuit=cfg["circuit"],
    lap=max(2, int(lap)),
    compound=compound,
    tyre_age=int(tyre_age),
    position=int(position),
    gap_ahead=float(gap_ahead),
    gap_behind=float(gap_behind),
    incident=incident,
    rain=is_rain,
    track_temp=float(track_temp),
    start_pos=int(cfg["start_pos"]),
    compounds_used=tuple(used_compounds),
    stops_done=int(stops_done),
    follow_reference_events=bool(cfg["follow_reference_events"]),
    team_pit_delta=float(cfg["team_pit_delta"]),
    reference=ref_tuple,
)

# Evaluate Benjamin (NN & RF) and Victor (RF+RL) with Step-1 XAI metrics
env_nn, _ = dqn_live.build_env(sc, models["races"], models["pace_nn"])
res_nn = explain_dqn_decision(models["dqn_nn"], env_nn._obs(), rain=is_rain, env=env_nn)

env_rf, _ = dqn_live.build_env(sc, models["races"], models["pace_rf"])
res_rf = explain_dqn_decision(models["dqn_rf"], env_rf._obs(), rain=is_rain, env=env_rf)

v_obs, v_warn = build_victor_obs(
    lap=int(lap),
    tyre_age=int(tyre_age),
    air_temp=float(cfg["air_temp"]),
    track_temp=float(track_temp),
    rain=is_rain,
    gap_ahead=float(gap_ahead),
    gap_behind=float(gap_behind),
    position=int(position),
    compound=compound,
    incident=incident,
    used_compounds=used_compounds,
)
res_vic = explain_dqn_decision(models["victor"], v_obs, rain=False, warning=v_warn)

cards = [
    ("Benjamin · DQN (NN)", res_nn),
    ("Benjamin · DQN (RF)", res_rf),
    ("Victor · RF+RL", res_vic),
]

# Quick agreement summary across all 3 RL models
n_pit = sum(1 for _, r in cards if r["final_action_idx"] > 0)
st.caption(f"**RL Model Agreement:** {n_pit}/3 recommend Pit Stop · {3 - n_pit}/3 recommend Stay Out")

# Render 3 side-by-side verdict + Q-value explanation cards
cols = st.columns(3)
for col, (title, res) in zip(cols, cards):
    with col:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            if res["final_action_idx"] > 0:
                st.error(f"**{res['final_action']}**", icon=":material/tire_repair:")
            else:
                st.success(f"**{res['final_action']}**", icon=":material/directions_car:")

            badge_col = "orange" if res["decision_source"] == "Rule Override" else "blue"
            st.badge(res["decision_source"], color=badge_col)
            if res["override_reason"]:
                st.caption(f"Override (raw `{res['raw_action']}`): {res['override_reason']}")
            if res["warning"]:
                st.warning(res["warning"])

            m1, m2 = st.columns(2)
            m1.metric("Confidence", f"{res['confidence_pct']:.1f} %")
            m2.metric("2nd Best", res["second_action"], f"Margin {res['margin']:+.2f}", delta_color="off")

            q_df = pd.DataFrame(
                {"Action": list(res["q_values"].keys()), "Q-Value": list(res["q_values"].values())}
            )
            st.bar_chart(q_df, x="Action", y="Q-Value", horizontal=True, height=160)
            st.caption(f"Pit advantage (max Pit − Stay out): `{res['pit_advantage']:+.3f}`")


