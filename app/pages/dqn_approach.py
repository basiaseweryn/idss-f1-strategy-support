"""
Streamlit page "DQN approach": same input form as the CBR page, answered by the DQN.

Two learned simulators (neural network / Random Forest), one DQN trained in each. Files loaded from
app/models/ (see dqn_sim/README.md). Simulation code: dqn_sim/.
"""
import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))                 # for `utils.cbr`, as in app.py
sys.path.insert(0, str(ROOT_DIR / "dqn_sim"))

import live  # noqa: E402
import loader  # noqa: E402
from utils.cbr import INCIDENT_STYLE, render_strategy_bar  # noqa: E402

st.title("DQN Formula 1 Strategy Advisor")
st.caption("Deep Q-Network trained inside a simulator whose pace model is either a neural network or a random forest. "
           "Enter the live race state and get: box now or in N laps, and the remaining stops.")


@st.cache_resource(show_spinner="Loading races and models...")
def get_assets():
    races = loader.load_races()
    return dict(races=races,
                pace={s: loader.load_pace(s) for s in loader.SIM_LABELS},
                dqn={s: loader.load_dqn(s) for s in loader.SIM_LABELS},
                seeds={s: loader.load_seeds(s) for s in loader.SIM_LABELS},
                conf=loader.load_confidence_card(),
                card=loader.load_card())


try:
    A = get_assets()
except FileNotFoundError as e:
    st.error(f"Model file missing: {e}")
    st.stop()

CIRCUITS = live.circuits(A["races"])
# ======================================================================================= live state
with st.form("dqn_query_form", border=True):
    st.subheader("1. Input Live Race State")
    col1, col2, col3 = st.columns(3)
    with col1:
        circuit = st.selectbox("Circuit", CIRCUITS, index=CIRCUITS.index("Spanish Grand Prix") if "Spanish Grand Prix" in CIRCUITS else 0)
        current_lap = st.slider("Current lap", 2, 80, 20)
        compound = st.selectbox("Current tire", ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"], index=1)
        tyre_life = st.number_input("Tire age (laps)", 0, 60, 12)
    with col2:
        position = st.number_input("Position", 1, 22, 3)
        gap_ahead = st.number_input("Gap ahead (sec)", 0.0, 60.0, 1.4, 0.1)
        gap_behind = st.number_input("Gap behind (sec)", 0.0, 60.0, 1.8, 0.1)
    with col3:
        incident = st.selectbox("Track status", ["Green", "Yellow flag", "VSC", "Safety car", "Red flag"])
        rainfall = st.radio("Weather", ["Dry", "Rain"], horizontal=True)
        track_temp = st.slider("Track temp (°C)", 10.0, 60.0, 34.0, 0.5)

    st.markdown("**Extra inputs the DQN needs** (not in the CBR form)")
    e1, e2, e3 = st.columns(3)
    with e1:
        start_pos = st.number_input("Starting grid position", 1, 22, 5)
    with e2:
        stops_done = st.number_input("Pit stops already made", 0, 5, 1)
    with e3:
        used = st.multiselect("Other tires already used in this race", ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"],
                              default=["SOFT"],
                              help="Needed for the two-compound rule, which only applies in a dry race.")
    
    
    #sims = st.multiselect("Simulators / models to show", list(loader.SIM_LABELS), default=list(loader.SIM_LABELS),
    #                      format_func=lambda s: loader.SIM_LABELS[s])
    sim_options = ["auto", "both"] + list(loader.SIM_LABELS.keys())
    sim_labels = {
        "auto": "Auto (Recommended — highest confidence)",
        "both": "Compare both (Neural network & Random forest)",
        **loader.SIM_LABELS,
    }
    sim_mode = st.selectbox("Simulator / model selection", sim_options, index=0, format_func=lambda s: sim_labels[s])
    
    
    
    submitted = st.form_submit_button("Get DQN recommendation", type="primary")

    with st.expander("Advanced Settings", expanded=False):
        future_events = st.selectbox(
            "Track events after the current lap",
            ["Assume green (only the status entered above)", "Follow the reference race"],
            help="The other cars replay a real race of this circuit; its future safety cars either apply or not.")
        team_delta = st.slider("Team pit-stop delta (s, + = slower crew)", -1.5, 2.0, 0.0, 0.1)
        years = sorted({r["year"] for r in A["races"] if r["gp"] == circuit})
        ref_choice = st.selectbox("Reference race (rivals replay it)", ["Auto"] + [str(y) for y in years])

# if "dqn_live" not in st.session_state or submitted:
#     sc = live.Scenario(
#         circuit=circuit, lap=int(current_lap), compound=compound, tyre_age=int(tyre_life), position=int(position),
#         gap_ahead=float(gap_ahead), gap_behind=float(gap_behind), incident=incident, rain=(rainfall == "Rain"),
#         track_temp=float(track_temp), start_pos=int(start_pos), compounds_used=tuple(used), stops_done=int(stops_done),
#         follow_reference_events=future_events.startswith("Follow"), team_pit_delta=float(team_delta),
#         reference=None if ref_choice == "Auto" else (int(ref_choice), circuit))
#     out = {}
#     for sim in sims:
#         out[sim] = live.recommend_live(sc, A["races"], A["pace"][sim], A["dqn"][sim], seeds=A["seeds"][sim],
#                                        conf_card=A["conf"].get(sim), primary=A["card"].get(sim, {}).get("primary_seed", 0))
#     st.session_state["dqn_live"] = dict(sc=sc, out=out)
# 
# res = st.session_state["dqn_live"]
# sc, out = res["sc"], res["out"]
def pick_best_simulator(all_out):
    keys = list(all_out.keys())
    if len(keys) <= 1:
        return keys[0], None

    def score(k):
        conf = all_out[k].get("confidence") or {}
        prob = conf.get("probability") or 0.0
        margin = conf.get("q_margin") if conf.get("q_margin") is not None else -1.0
        return (prob, margin)

    best_key = max(keys, key=score)
    actions = {
        (all_out[k]["rec"]["prochain_arret_dans_N_tours"], all_out[k]["rec"]["gomme_conseillee"])
        for k in keys
    }
    if len(actions) == 1:
        note = f"Auto-selection: both simulators agree on the strategy (showing {loader.SIM_LABELS[best_key]} with highest confidence/Q-margin)."
    else:
        note = f"Auto-selection: chose {loader.SIM_LABELS[best_key]} based on higher model confidence and Q-value margin."
    return best_key, note


if "dqn_live" not in st.session_state or submitted:
    sc = live.Scenario(
        circuit=circuit, lap=int(current_lap), compound=compound, tyre_age=int(tyre_life), position=int(position),
        gap_ahead=float(gap_ahead), gap_behind=float(gap_behind), incident=incident, rain=(rainfall == "Rain"),
        track_temp=float(track_temp), start_pos=int(start_pos), compounds_used=tuple(used), stops_done=int(stops_done),
        follow_reference_events=future_events.startswith("Follow"), team_pit_delta=float(team_delta),
        reference=None if ref_choice == "Auto" else (int(ref_choice), circuit))

    sims_to_run = list(loader.SIM_LABELS.keys()) if sim_mode in ("auto", "both") else [sim_mode]
    all_out = {}
    for sim in sims_to_run:
        all_out[sim] = live.recommend_live(sc, A["races"], A["pace"][sim], A["dqn"][sim], seeds=A["seeds"][sim],
                                           conf_card=A["conf"].get(sim), primary=A["card"].get(sim, {}).get("primary_seed", 0))

    auto_note = None
    if sim_mode == "auto":
        best_sim, auto_note = pick_best_simulator(all_out)
        out = {best_sim: all_out[best_sim]}
    else:
        out = all_out

    st.session_state["dqn_live"] = dict(sc=sc, out=out, auto_note=auto_note)

res = st.session_state["dqn_live"]
sc, out = res["sc"], res["out"]
if res.get("auto_note"):
    st.caption(res["auto_note"])



for sim, o in out.items():
    rec, info = o["rec"], o["info"]
    with st.container(border=True):
        c1, c2 = st.columns([1.15, 2.55])
        with c1:
            st.markdown(f"### {loader.SIM_LABELS[sim]} simulator")
            n = rec["prochain_arret_dans_N_tours"]
            if n == 0:
                st.success(f"BOX NOW -> {rec['gomme_conseillee']}")
            elif n is None:
                st.info("Stay out: no further stop recommended")
            else:
                st.info(f"Stay out. Next stop in {n} laps (lap {o['lap'] + n}) -> {o['stops'][0][1]}")
            m1, m2 = st.columns(2)
            with m1:
                st.metric("Projected finish", f"P{rec['position_finale_projetee']}",
                          delta=f"{sc.position - rec['position_finale_projetee']:+d} places")
            with m2:
                st.metric("Stops left", len(o["stops"]))
            conf = o.get("confidence")
            if conf:
                pct = min(int(round(conf["probability"] * 100)), 99)
                st.markdown(f"**Model confidence: {pct} %**")
                st.progress(pct / 100)
                st.caption(f"{conf['votes']}/{conf['n_models']} independently trained DQNs take the same decision"
                           + (f" · Q-value margin {conf['q_margin']:.2f}" if conf["q_margin"] is not None else ""),
                           help="Probability that another DQN trained with a different seed takes the same decision "
                                "(softmax of the Q-values, temperature fitted on validation states), and number of seeds "
                                "that agree. It measures the stability of the model, not the chance of gaining places.")
        with c2:
            spans = []
            if sc.incident != "Green":
                key = live.INCIDENT_KEY[live.INCIDENT_CODE[sc.incident]]
                dur = 4 if key in ("sc", "vsc") else 1
                spans = [dict(start_lap=o["lap"], end_lap=o["lap"] + dur - 1, **INCIDENT_STYLE[key])]
            st.plotly_chart(render_strategy_bar(dict(blocks=o["blocks"], matched_lap=o["lap"], total_laps=o["total_laps"],
                                                      incident_spans=spans)),
                            width="stretch", key=f"dqn_bar_{sim}")
        expl = o.get("explanation")
        if expl:
            st.markdown("**Why this decision?**")
            for line in expl["lines"]:
                st.markdown(f"- {line}")
