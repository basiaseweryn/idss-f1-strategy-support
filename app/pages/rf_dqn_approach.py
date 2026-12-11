import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from stable_baselines3 import DQN

# Configure paths inside app/
APP_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = APP_DIR / "models"
LOGS_DIR = APP_DIR / "logs_dqn_rf"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from f1_env import F1PitStopEnv  # noqa: E402

COMPOUNDS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
INCIDENTS = ["NONE", "SC", "VSC", "YELLOW", "RED"]
COMPOUND_COLORS = {
    "SOFT": "#E10600",
    "MEDIUM": "#F59E0B",
    "HARD": "#94A3B8",
    "INTERMEDIATE": "#10B981",
    "WET": "#2563EB",
}

st.title("RF Simulator + DQN Strategy Advisor")
st.caption(
    "Deep Q-Network agent (6 actions: dry & wet compounds) trained on a Random Forest simulator "
    "(lap-by-lap transitions) to recommend pit stops and tyre compounds."
)


@st.cache_resource(show_spinner="Loading Random Forest simulator and DQN agent...")
def load_rf_dqn_assets():
    sim_path = MODELS_DIR / "sim_rf.pkl"
    cols_path = MODELS_DIR / "rf_feature_columns.pkl"
    dqn_path = MODELS_DIR / "dqn_f1_rf.zip"

    for p in (sim_path, cols_path, dqn_path):
        if not p.exists():
            raise FileNotFoundError(f"Required file not found: {p}")

    env = F1PitStopEnv(sim_path=str(sim_path), cols_path=str(cols_path), total_laps=55)
    model = DQN.load(str(dqn_path))
    return env, model


try:
    env, model = load_rf_dqn_assets()
except FileNotFoundError as e:
    st.error(str(e))
    st.info("Make sure 'sim_rf.pkl', 'rf_feature_columns.pkl', and 'dqn_f1_rf.zip' are placed inside 'app/models/'.")
    st.stop()

tab_sim, tab_live, tab_logs = st.tabs([
    "🏁 Full Race Simulation",
    "📡 Live Lap Advisor (1 Lap)",
    "📈 Training Metrics",
])

# ==============================================================================
# TAB 1: FULL RACE SIMULATION
# ==============================================================================
with tab_sim:
    with st.form("rf_dqn_sim_form", border=True):
        st.subheader("1. Configure starting conditions")
        c1, c2, c3 = st.columns(3)

        with c1:
            start_pos = st.slider("Starting position", 1, 20, 8)
            start_compound = st.selectbox("Starting compound", COMPOUNDS, index=0)
            total_laps = st.slider("Total laps", 30, 75, 55)

        with c2:
            air_temp = st.slider("Air temperature (°C)", 10.0, 45.0, 25.0, 0.5)
            track_temp = st.slider("Track temperature (°C)", 15.0, 60.0, 38.0, 0.5)
            rainfall = st.radio("Weather", ["Dry", "Rain"], horizontal=True)

        with c3:
            inject_sc = st.selectbox(
                "What-If scenario (Inject incident)",
                [
                    "Automatic (stochastic)",
                    "Force Safety Car",
                    "Force VSC",
                    "Force Yellow Flag",
                    "Force Red Flag",
                ],
            )
            sc_lap = st.slider("Incident lap (if forced)", 5, 50, 20)
            seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42)

        run_sim = st.form_submit_button("Simulate DQN strategy", type="primary")

    if "rf_dqn_sim_result" not in st.session_state or run_sim:
        env.total_laps = int(total_laps)
        obs, _ = env.reset(
            seed=int(seed),
            options={
                "start_position": int(start_pos),
                "start_compound_idx": COMPOUNDS.index(start_compound),
                "air_temp": float(air_temp),
                "track_temp": float(track_temp),
                "rainfall": 1.0 if rainfall == "Rain" else 0.0,
            },
        )

        incident_override = {
            "Force Safety Car": 1,
            "Force VSC": 2,
            "Force Yellow Flag": 3,
            "Force Red Flag": 4,
        }

        history = []
        pit_events = []
        total_reward = 0.0
        done = False

        while not done:
            # What-If injection of track status on the selected lap (lasts 3 laps)
            if inject_sc in incident_override and sc_lap <= env.lap < sc_lap + 3:
                env.incident_idx = incident_override[inject_sc]
                obs = env._get_obs()

            current_lap = env.lap
            pos_before = int(env.position)
            comp_before = COMPOUNDS[env.compound_idx]
            tyre_before = env.tyre_life
            inc_before = INCIDENTS[env.incident_idx]
            weather_before = "Rain" if env.rainfall > 0.5 else "Dry"

            action, _ = model.predict(obs, deterministic=True)
            action = int(action)

            if action > 0:
                pit_events.append({
                    "Lap": current_lap,
                    "Weather": weather_before,
                    "Previous Tyre": comp_before,
                    "New Tyre": COMPOUNDS[action - 1],
                    "Tyre Life": tyre_before,
                    "Track Status": inc_before,
                    "Position Before": f"P{pos_before}",
                })

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated

            history.append({
                "Lap": current_lap,
                "Position": int(info["position"]),
                "TyreLife": env.tyre_life,
                "Compound": COMPOUNDS[env.compound_idx],
                "Incident": inc_before,
                "Rainfall": env.rainfall,
                "Pitted": action > 0,
            })

        st.session_state["rf_dqn_sim_result"] = {
            "start_pos": int(start_pos),
            "final_pos": int(info["position"]),
            "pit_stops": int(info["pit_stops"]),
            "compounds_used": int(info["compounds_used"]),
            "rule_satisfied": bool(env._is_rule_satisfied()),
            "total_reward": float(total_reward),
            "history": pd.DataFrame(history),
            "pit_events": pd.DataFrame(pit_events),
        }

    res = st.session_state["rf_dqn_sim_result"]

    # Main KPIs
    k1, k2, k3, k4 = st.columns(4)
    delta_pos = res["start_pos"] - res["final_pos"]
    k1.metric("Projected final position", f"P{res['final_pos']}", delta=f"{delta_pos:+d} places")
    k2.metric("Total pit stops", res["pit_stops"])
    k3.metric(
        "FIA Rule (2 compounds)",
        "Met" if res["rule_satisfied"] else "Not met",
        delta=f"{res['compounds_used']} used",
        delta_color="off",
    )
    k4.metric("Cumulative reward", f"{res['total_reward']:.1f}")

    # Side-by-side charts
    g1, g2 = st.columns(2)
    hist_df = res["history"]
    pit_laps = hist_df[hist_df["Pitted"]]

    with g1:
        fig_pos = go.Figure()
        fig_pos.add_trace(go.Scatter(
            x=hist_df["Lap"],
            y=hist_df["Position"],
            mode="lines+markers",
            name="Position",
            line=dict(color="#2563EB", width=2.5),
            marker=dict(size=4),
        ))
        if not pit_laps.empty:
            fig_pos.add_trace(go.Scatter(
                x=pit_laps["Lap"],
                y=pit_laps["Position"],
                mode="markers",
                name="Pit Stop",
                marker=dict(color="#E10600", size=12, symbol="diamond"),
            ))
        fig_pos.update_layout(
            title="Position evolution per lap",
            xaxis_title="Lap",
            yaxis_title="Position",
            yaxis=dict(autorange="reversed", dtick=2, range=[20.5, 0.5]),
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_pos, use_container_width=True)

    with g2:
        fig_tyre = go.Figure()
        fig_tyre.add_trace(go.Bar(
            x=hist_df["Lap"],
            y=hist_df["TyreLife"],
            marker_color=[COMPOUND_COLORS.get(c, "#64748B") for c in hist_df["Compound"]],
            name="Tyre age",
        ))
        fig_tyre.update_layout(
            title="Tyre wear (TyreLife) and compound",
            xaxis_title="Lap",
            yaxis_title="Laps on current tyre",
            height=360,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_tyre, use_container_width=True)

    # Pit stops table
    st.subheader("Recommended pit stop plan")
    if not res["pit_events"].empty:
        st.dataframe(res["pit_events"], hide_index=True, use_container_width=True)
    else:
        st.warning("The agent did not recommend any pit stops in this simulation.")


# ==============================================================================
# TAB 2: LIVE LAP ADVISOR (INSTANT 1-LAP QUERY)
# ==============================================================================
with tab_live:
    with st.form("rf_dqn_live_form", border=True):
        st.subheader("Query current live race state")
        l1, l2, l3 = st.columns(3)

        with l1:
            live_lap = st.slider("Current lap", 1, 55, 18)
            live_comp = st.selectbox("Current tyre", COMPOUNDS, index=0)
            live_life = st.number_input("Tyre age (laps)", 1, 55, 17)
            live_rule = st.checkbox("Already used 2 different compounds?", value=False)

        with l2:
            live_pos = st.number_input("Current position", 1, 20, 6)
            live_gap_ahead = st.number_input("Gap ahead (s)", 0.0, 99.0, 1.5, 0.1)
            live_gap_behind = st.number_input("Gap behind (s)", 0.0, 99.0, 2.0, 0.1)

        with l3:
            live_inc = st.selectbox("Track status", INCIDENTS, index=0)
            live_air = st.slider("Air temp (°C)", 10.0, 45.0, 25.0, 0.5)
            live_track = st.slider("Track temp (°C)", 15.0, 60.0, 38.0, 0.5)
            live_rain = st.radio("Rainfall", ["Dry", "Rain"], horizontal=True)

        ask_live = st.form_submit_button("Get instant recommendation", type="primary")

    if ask_live:
        is_rain = live_rain == "Rain"
        rule_satisfied_live = bool(live_rule) or is_rain or (live_comp in ("INTERMEDIATE", "WET"))

        obs_live = np.array([
            float(live_lap),
            float(live_life),
            float(live_air),
            float(live_track),
            1.0 if is_rain else 0.0,
            float(live_gap_ahead),
            float(live_gap_behind),
            float(live_pos),
            float(COMPOUNDS.index(live_comp)),
            float(INCIDENTS.index(live_inc)),
            1.0 if rule_satisfied_live else 0.0,
        ], dtype=np.float32)

        action_live, _ = model.predict(obs_live, deterministic=True)
        action_live = int(action_live)

        if action_live == 0:
            st.info(f"**DQN Decision (Lap {live_lap}):** STAY OUT (keep {live_comp}).")
        else:
            st.success(f"**DQN Decision (Lap {live_lap}):** BOX NOW! Pit and switch to **{COMPOUNDS[action_live - 1]}**.")


# ==============================================================================
# TAB 3: TRAINING METRICS (FROM app/logs_dqn_rf/progress.csv)
# ==============================================================================
with tab_logs:
    progress_csv = LOGS_DIR / "progress.csv"
    if progress_csv.exists():
        df_prog = pd.read_csv(progress_csv)
        max_steps = int(df_prog["time/total_timesteps"].max()) if "time/total_timesteps" in df_prog.columns else 100000
        st.subheader(f"DQN Agent Learning Curve ({max_steps:,} timesteps)")

        m1, m2 = st.columns(2)
        with m1:
            if "rollout/ep_rew_mean" in df_prog.columns:
                fig_rew = go.Figure()
                fig_rew.add_trace(go.Scatter(
                    x=df_prog["time/total_timesteps"],
                    y=df_prog["rollout/ep_rew_mean"],
                    mode="lines",
                    name="Mean reward",
                    line=dict(color="#10B981", width=2.5),
                ))
                fig_rew.update_layout(
                    title="Mean episode reward (ep_rew_mean)",
                    xaxis_title="Timesteps",
                    yaxis_title="Mean reward",
                    height=340,
                )
                st.plotly_chart(fig_rew, use_container_width=True)

        with m2:
            if "train/loss" in df_prog.columns:
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(
                    x=df_prog["time/total_timesteps"],
                    y=df_prog["train/loss"],
                    mode="lines",
                    name="Loss",
                    line=dict(color="#F59E0B", width=2),
                ))
                fig_loss.update_layout(
                    title="Training loss (DQN Loss)",
                    xaxis_title="Timesteps",
                    yaxis_title="Loss",
                    height=340,
                )
                st.plotly_chart(fig_loss, use_container_width=True)

        with st.expander("View full training logs table (progress.csv)"):
            st.dataframe(df_prog, use_container_width=True)
    else:
        st.info(f"File `{progress_csv}` not found. Copy your `logs_dqn_rf_wet` contents inside `app/logs_dqn_rf/`.")