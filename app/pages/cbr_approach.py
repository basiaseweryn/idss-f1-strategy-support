import pandas as pd
import streamlit as st
from utils.cbr import load_and_prepare_data, render_strategy_bar, retrieve_similar_cases
from utils.cbr_settings import DEFAULT_WEIGHTS, effective_weights, validate_cbr_inputs

st.title("Case-Based Formula 1 Strategy Advisor")
st.caption("Retrieve and compare historical F1 race strategies similar to the current live situation.")


@st.cache_data
def get_data(csv_path: str, version: int = 7):
    return load_and_prepare_data(csv_path)


df, stint_timelines, bounds = get_data("data/f1_race_states_combined_2021_2026.csv")

SORT_OPTIONS = {
    "similarity": "Similarity score (highest first)",
    "best_gain": "Best strategy outcome (most places gained)",
    "worst_loss": "Worst strategy outcome (most places lost)",
}

# Only features used by the existing CBR scoring function have weights.
default_weights = DEFAULT_WEIGHTS

# Dynamic choice of available circuits and the observed maximum race lap. These
# are historical dataset bounds, not official distances for future races.
gp_lap_limits = df.groupby("GrandPrix")["TotalLaps"].max().astype(int).to_dict()
gp_options = sorted(gp_lap_limits)


def _reset_advanced_settings():
    st.session_state["sort_by_select"] = "similarity"
    for feat, default_w in default_weights.items():
        st.session_state[f"w_{feat}"] = float(default_w)
    st.session_state["_force_refresh"] = True

# Outside the form so the per-circuit lap bounds update on circuit selection.
st.subheader("1. Input Live Race State")
selected_gp = st.selectbox("Circuit", gp_options, key="cbr_gp")
gp_max_laps = gp_lap_limits[selected_gp]
st.caption(f"Historical maximum at this circuit in the dataset: {gp_max_laps} laps.")

with st.form("cbr_query_form", border=True):

    col1, col2, col3 = st.columns(3)

    with col1:
        current_lap = st.slider("Current lap", 1, gp_max_laps, min(20, gp_max_laps))
        compound = st.selectbox("Current tire", ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"], index=1)
        rainfall = st.radio("Weather", ["Dry", "Rain"], horizontal=True)

    with col2:
        position = st.number_input("Position", 1, 22, 3)
        tyre_life = st.number_input("Tire age (laps)", min_value=0, max_value=gp_max_laps + 10, value=12, step=1)
        #gap_behind = st.number_input("Gap behind (sec)", 0.0, 180.0, 1.8, 0.1)
        #st.caption("Gap behind is currently for context only; it is not included in CBR scoring.")
        track_temp = st.slider("Track temp (°C)", 10.0, 60.0, 34.0, 0.5)
    with col3:
        gap_ahead = st.number_input("Gap ahead (sec)", 0.0, 180.0, 1.4, 0.1)
        incident = st.selectbox(
                            "Track status", ["Green", "Yellow flag", "VSC", "Safety car", "Red flag"]
                        )
        
        

    k_cases = st.slider("Number of similar cases to retrieve (k)", 1, 20, 5)


    submitted = st.form_submit_button("Find similar cases", type="primary")

    with st.expander("Advanced Settings", expanded=False):
        sort_by = st.selectbox(
            "Order retrieved cases by",
            options=list(SORT_OPTIONS.keys()),
            format_func=lambda key: SORT_OPTIONS[key],
            index=0,
            key="sort_by_select",
        )

        st.caption("Customize similarity feature weights (set to 0.0 to ignore a feature)")
        custom_weights = {}
        col_a, col_b = st.columns(2)
        for idx, (feat, default_w) in enumerate(default_weights.items()):
            target_col = col_a if idx % 2 == 0 else col_b
            with target_col:
                custom_weights[feat] = st.slider(
                    label=feat,
                    min_value=0.0,
                    max_value=10.0,
                    value=float(default_w),
                    step=0.5,
                    key=f"w_{feat}",
                )
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            reset_defaults = st.form_submit_button(
                "Reset to Defaults",
                on_click=_reset_advanced_settings,
            )
        with btn_col2:
            applied = st.form_submit_button("Apply settings", type="secondary")

force_refresh = st.session_state.pop("_force_refresh", False)
active_sort = st.session_state.get("sort_by_select", "similarity")
gp_changed = st.session_state.get("cbr_last_gp") != selected_gp

if "cbr_results" not in st.session_state or submitted or applied or reset_defaults or force_refresh or gp_changed:
    st.session_state["cbr_last_gp"] = selected_gp
    active_weights = {
        feat: float(st.session_state.get(f"w_{feat}", default_w))
        for feat, default_w in default_weights.items()
    }
    query = {
        "GrandPrix": selected_gp,
        "RaceProgress": current_lap / gp_max_laps,
        "CurrentLap": current_lap,
        "k": k_cases,
        "Compound": compound,
        "TyreLife": tyre_life,
        "Position": position,
        "GapToCarAhead": gap_ahead,
        #"GapToCarBehind": gap_behind,  # Validated, but not scored by the existing CBR implementation.
        "IncidentStatus": incident,
        "Rainfall": 1 if rainfall == "Rain" else 0,
        "TrackTemp": track_temp,
    }
    errors, warnings = validate_cbr_inputs(query, active_weights, gp_lap_limits)
    st.session_state["cbr_validation_errors"] = errors
    st.session_state["cbr_validation_warnings"] = warnings
    if errors:
        # Do not keep showing results for an earlier (valid) submission.
        st.session_state["cbr_results"] = pd.DataFrame()
    else:
        st.session_state["cbr_results"] = retrieve_similar_cases(
            df, query, effective_weights(query, active_weights), bounds, k=k_cases
        )

for message in st.session_state.get("cbr_validation_errors", []):
    st.error(message)
for message in st.session_state.get("cbr_validation_warnings", []):
    st.warning(message)

top_cases = st.session_state["cbr_results"].copy()

if not top_cases.empty:
    def _row_delta(r):
        tl = stint_timelines.get((int(r["Year"]), r["GrandPrix"], r["Driver"])) or {}
        fin = tl.get("final_position")
        m_pos = pd.to_numeric(r["Position"], errors="coerce")
        if fin is not None and pd.notna(m_pos):
            return int(m_pos) - int(fin)
        return tl.get("pos_delta_race")

    top_cases["_pos_delta"] = top_cases.apply(_row_delta, axis=1)

    if active_sort == "best_gain":
        top_cases = top_cases.sort_values(
            ["_pos_delta", "Similarity"], ascending=[False, False], na_position="last"
        )
    elif active_sort == "worst_loss":
        top_cases = top_cases.sort_values(["_pos_delta", "Similarity"], ascending=[True, False], na_position="last")
    else:
        top_cases = top_cases.sort_values("Similarity", ascending=False)


def _format_delta(delta_val: int | None) -> str | None:
    if delta_val is None:
        return None
    if delta_val > 0:
        return f"+{delta_val} places"
    if delta_val < 0:
        return f"{delta_val} places"
    return "0 places"

if top_cases.empty and not st.session_state.get("cbr_validation_errors"):
    st.info("No historical cases matched those exact filters.")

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