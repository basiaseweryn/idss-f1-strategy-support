import pandas as pd
import streamlit as st
from utils.cbr import load_and_prepare_data, render_strategy_bar, retrieve_similar_cases

st.title("Case-Based Formula 1 Strategy Advisor")
st.caption("Retrieve and compare historical F1 race strategies similar to the current live situation.")


@st.cache_data
def get_data(csv_path: str, version: int = 7):
    return load_and_prepare_data(csv_path)


df, stint_timelines, bounds = get_data("notebooks/f1_race_states_combined_2021_2026.csv")

gp_options = [
    "Abu Dhabi Grand Prix",
    "Austrian Grand Prix",
    "Azerbaijan Grand Prix",
    "Bahrain Grand Prix",
    "Belgian Grand Prix",
    "British Grand Prix",
    "Dutch Grand Prix",
    "Emilia Romagna Grand Prix",
    "French Grand Prix",
    "Hungarian Grand Prix",
    "Italian Grand Prix",
    "Mexico City Grand Prix",
    "Monaco Grand Prix",
    "Portuguese Grand Prix",
    "Qatar Grand Prix",
    "Russian Grand Prix",
    "Saudi Arabian Grand Prix",
    "Spanish Grand Prix",
    "Styrian Grand Prix",
    "São Paulo Grand Prix",
    "Turkish Grand Prix",
    "United States Grand Prix",
    "Australian Grand Prix",
    "Canadian Grand Prix",
    "Japanese Grand Prix",
    "Miami Grand Prix",
    "Singapore Grand Prix",
    "Las Vegas Grand Prix",
    "Chinese Grand Prix",
    "Malaysian Grand Prix",
    "Spanish Grand Prix (Madrid)",
]

with st.form("cbr_query_form", border=True):
    st.subheader("1. Input Live Race State")

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_gp = st.selectbox("Circuit", gp_options)
        current_lap = st.slider("Current lap", 1, 80, 20)
        compound = st.selectbox("Current tire", ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"])
        tyre_life = st.number_input("Tire age (laps)", 0, 60, 12)

    with col2:
        position = st.number_input("Position", 1, 22, 3)
        gap_ahead = st.number_input("Gap ahead (sec)", 0.0, 60.0, 1.4, 0.1)
        gap_behind = st.number_input("Gap behind (sec)", 0.0, 60.0, 1.8, 0.1)

    with col3:
        incident = st.selectbox(
            "Track status", ["Green", "Yellow flag", "VSC", "Safety car", "Red flag"]
        )
        rainfall = st.radio("Weather", ["Dry", "Rain"], horizontal=True)
        track_temp = st.slider("Track temp (°C)", 10.0, 60.0, 34.0, 0.5)

    k_cases = st.slider("Number of similar cases to retrieve (k)", 1, 10, 3)

    only_matching_incident = st.checkbox(
        "Only show cases where this exact track status occurred at the matched lap",
        value=False,
    )

    submitted = st.form_submit_button("Find Similar Cases", type="primary")

if "cbr_results" not in st.session_state or submitted:
    gp_laps_series = df.loc[df["GrandPrix"] == selected_gp, "TotalLaps"]
    gp_total_laps = int(gp_laps_series.median()) if not gp_laps_series.empty else 70

    query = {
        "GrandPrix": selected_gp,
        "RaceProgress": current_lap / gp_total_laps,
        "Compound": compound,
        "TyreLife": tyre_life,
        "Position": position,
        "GapToCarAhead": gap_ahead,
        "IncidentStatus": incident,
        "Rainfall": 1 if rainfall == "Rain" else 0,
        "TrackTemp": track_temp,
    }

    weights = {
        "GrandPrix": 1.0,
        "RaceProgress": 2.5,
        "Compound": 2.0,
        "TyreLife": 2.0,
        "IncidentStatus": 3.0,
        "Rainfall": 3.0,
        "Position": 0.5,
        "GapToCarAhead": 1.0,
        "TrackTemp": 1.5,
    }

    st.session_state["cbr_results"] = retrieve_similar_cases(df, query, weights, bounds, k=k_cases)
    st.session_state["cbr_active_query"] = (
        f"{selected_gp} · Lap {current_lap} · P{position} "
        f"(+{gap_ahead}s / -{gap_behind}s) · {compound} ({tyre_life} laps) · "
        f"{incident} · {rainfall} ({track_temp}°C)"
    )

top_cases = st.session_state["cbr_results"]


def _format_delta(delta_val: int | None) -> str | None:
    if delta_val is None:
        return None
    if delta_val > 0:
        return f"+{delta_val} places"
    if delta_val < 0:
        return f"{delta_val} places"
    return "0 places"


for rank, (_, row) in enumerate(top_cases.iterrows(), start=1):
    yr = int(row["Year"])
    gp = row["GrandPrix"]
    drv = row["Driver"]
    matched_lap = int(row["LapNumber"])
    matched_pos_raw = pd.to_numeric(row["Position"], errors="coerce")
    matched_pos = int(matched_pos_raw) if pd.notna(matched_pos_raw) else None

    timeline = stint_timelines.get((yr, gp, drv)) or {}

    with st.container(border=True):
        c1, c2 = st.columns([1.15, 2.55])
        with c1:
            st.markdown(f"### #{rank} · {yr}, {gp}, **{drv}**")

            fin_pos = timeline.get("final_position")
            if timeline and matched_pos is not None and fin_pos is not None:
                pos_delta = matched_pos - fin_pos
                delta_scope = "since matched lap"
            else:
                pos_delta = timeline.get("pos_delta_race")
                delta_scope = "overall race"

            m_col1, m_col2 = st.columns(2)
            with m_col1:
                st.metric(
                    "Similarity",
                    f"{row['Similarity']:.1f}%",
                )
            with m_col2:
                fin_str = f"P{fin_pos}" if fin_pos else "N/A"
                if pos_delta is None:
                    st.metric("Finish Pos", fin_str)
                elif pos_delta == 0:
                    st.metric("Finish Pos", fin_str)
                    st.markdown(
                        f"<span style='background-color: rgba(128,128,128,0.15); "
                        f"color: #6b7280; padding: 2px 8px; border-radius: 999px; "
                        f"font-size: 0.85rem;'>0 places</span>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.metric(
                        "Finish Pos",
                        fin_str,
                        delta=f"{_format_delta(pos_delta)}",
                        delta_color="normal",
                    )

            #rain_txt = "Rain" if timeline.get("rained") else "Dry"
            #inc_list = timeline.get("incidents") or []
            #inc_txt = ", ".join(inc_list) if inc_list else "None"

            tyre_life_str = (
                f"{int(row['TyreLife'])} laps"
                if pd.notna(row["TyreLife"])
                else "unknown age"
            )

            #st.caption(
            #    f"Matched Lap {matched_lap} (P{matched_pos if matched_pos else '?'})"
            #)

            def _fmt_gap(val) -> str:
                num = pd.to_numeric(val, errors="coerce")
                return f"{num:.1f}s" if pd.notna(num) else "N/A"

            ahead_col = next((c for c in ["GapToCarAhead", "GapAhead", "IntervalToPositionAhead"] if c in row.index), None)
            behind_col = next((c for c in ["GapToCarBehind", "GapBehind", "IntervalToPositionBehind"] if c in row.index), None)

            gap_ahead_str = _fmt_gap(row[ahead_col]) if ahead_col else "N/A"
            gap_behind_str = _fmt_gap(row[behind_col]) if behind_col else "N/A"

            st.caption(
                f"Gaps: +{gap_ahead_str} ahead / -{gap_behind_str} behind"
            )

        with c2:
            if timeline.get("blocks"):
                chart_payload = {
                    "blocks": timeline["blocks"],
                    "matched_lap": matched_lap,
                    "total_laps": timeline["total_laps"],
                    "incident_spans": timeline.get("incident_spans", []),
                }
                st.plotly_chart(
                    render_strategy_bar(chart_payload),
                    use_container_width=True,
                    key=f"cbr_chart_{rank}_{yr}_{gp}_{drv}",
                )
            else:
                st.warning("No stint timeline found for this case.")