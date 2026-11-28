"""
Outil de VERIFICATION (pas une page de l'application) : rejoue une vraie course et compare le DQN a la vraie strategie.
Sert a verifier le travail et a illustrer la replanification apres un evenement ; hors menu.
    streamlit run dqn_sim/replay_check_app.py      (depuis la racine du depot)
"""
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "dqn_sim"))

import advisor  # noqa: E402
import env_v2 as ev  # noqa: E402
import loader  # noqa: E402

st.set_page_config(page_title="DQN replay check", layout="wide")
st.title("DQN replay check (verification tool)")


@st.cache_resource(show_spinner="Loading races and models...")
def get_assets():
    races = loader.load_races()
    return dict(races=races, pace={s: loader.load_pace(s) for s in loader.SIM_LABELS},
                dqn={s: loader.load_dqn(s) for s in loader.SIM_LABELS}, card=loader.load_card())


A = get_assets()


def new_env(sim: str, split: str) -> ev.F1StrategyEnvV2:
    return ev.F1StrategyEnvV2(A["races"], A["pace"][sim], split=split, seed=0)


def replay_tab():
    """Replay a real race: compare the agent with the real strategy of the same driver (check against reality)."""
    SPLIT_HELP = {
        "val": "validation: races never used to train, used to choose the models",
        "test": "test: races never used to train or choose; reserved for the final evaluation",
        "train": "train: races the models were trained on (optimistic)",
    }

    with st.container(border=True):
        st.subheader("Situation")
        split = st.selectbox("Race set", list(SPLIT_HELP), format_func=lambda k: SPLIT_HELP[k], index=0)
        base_env = new_env("nn", split)
        race_labels = [f"{r['year']} {r['gp']}" for r in base_env.races]
        ri = st.selectbox("Race", range(len(race_labels)), format_func=lambda i: race_labels[i])
        race = base_env.races[ri]
        drivers = [e["driver"] for e in race["egos"]]
        di = st.selectbox("Driver", range(len(drivers)), format_func=lambda i: drivers[i])
        ego = race["egos"][di]
        t_now = st.slider("Current lap (decision at the start of this lap)", 2, race["T"] - 2, min(20, race["T"] // 3))
        sims = st.multiselect("Simulators / models to compare", list(loader.SIM_LABELS), default=list(loader.SIM_LABELS),
                              format_func=lambda s: loader.SIM_LABELS[s])
        st.subheader("Event")
        event = st.radio("Inject an event on the next lap (re-planning)",
                         ["None", "Safety car (4 laps)", "Virtual safety car (4 laps)"])
        incident = {"None": None, "Safety car (4 laps)": (t_now + 1, 3), "Virtual safety car (4 laps)": (t_now + 1, 2)}[event]

    episode = (ri, di)
    real_stops = [f"lap {l} -> {c}" for l, c in zip(ego["real_pit_laps"], ego["real_pit_compounds"])] or ["none"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Race", f"{race['year']} {race['gp']}")
    c2.metric("Driver", f"{ego['driver']} ({ego['team']})")
    c3.metric("Start -> real finish", f"P{ego['start_pos']} -> P{ego['final_pos']}")
    c4.metric("Real stops", ", ".join(real_stops))

    if not sims:
        st.info("Select at least one simulator.")
        return

    results, traces = {}, {}
    for sim in sims:
        env = new_env(sim, split)
        if advisor.replay_until(env, episode, t_now):
            st.warning("The race is already over at that lap.")
            return
        model = A["dqn"][sim]
        rec = advisor.recommend(env if incident is None else env.clone(inject_incident=incident), model)
        results[sim] = rec
        traces[f"Agent ({loader.SIM_LABELS[sim]})"] = advisor.trace(new_env(sim, split), model, episode, t_now, "agent", incident)

    ref_sim = sims[0]
    ref_env = new_env(ref_sim, split)
    traces["Real strategy (replayed in simulator)"] = advisor.trace(ref_env, None, episode, t_now, "real")
    traces["Fixed 1-stop at 44 % of the race"] = advisor.trace(new_env(ref_sim, split), None, episode, t_now, "one_stop")

    st.subheader(f"Recommendation at lap {t_now}" + (f" — with {event.lower()} on lap {t_now + 1}" if incident else ""))
    cols = st.columns(len(sims))
    for col, sim in zip(cols, sims):
        r = results[sim]
        with col:
            st.markdown(f"**{loader.SIM_LABELS[sim]}**")
            if r["prochain_arret_dans_N_tours"] == 0:
                st.success(f"BOX NOW -> {r['gomme_conseillee']}")
            elif r["prochain_arret_dans_N_tours"] is None:
                st.info("Stay out: no further stop recommended")
            else:
                st.info(f"Stay out; next stop in {r['prochain_arret_dans_N_tours']} laps "
                        f"(lap {t_now + r['prochain_arret_dans_N_tours']})")
            st.write("Projected stops:", ", ".join(x.replace("tour", "lap") for x in r["feuille_de_route"]) or "none")
            st.write(f"Projected finish: P{r['position_finale_projetee']}")
            q = pd.DataFrame({"action": list(r["q_values"]), "Q value": list(r["q_values"].values())})
            fig = go.Figure(go.Bar(x=q["action"], y=q["Q value"]))
            fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Q value")
            st.plotly_chart(fig, width="stretch", key=f"q_{sim}")

    st.subheader("Position over the race")
    fig = go.Figure()
    for name, tr in traces.items():
        laps = sorted(tr["positions"])
        fig.add_trace(go.Scatter(x=laps, y=[tr["positions"][l] for l in laps], mode="lines", name=f"{name} — P{tr['final']}"))
    fig.add_vline(x=t_now, line_dash="dot", annotation_text="now")
    fig.update_yaxes(autorange="reversed", title="Position")
    fig.update_xaxes(title="Lap")
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, width="stretch")

    rows = [{"Strategy": n, "Stops": ", ".join(f"lap {l} -> {c}" for l, c in tr["stops"]) or "none",
             "Final position (simulated)": tr["final"]} for n, tr in traces.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    with st.expander("Which models are loaded?"):
        card = A["card"]
        if not card:
            st.write("No model_card.json found.")
        for sim in loader.SIM_LABELS:
            if sim in card:
                c = card[sim]
                b = c["meilleur_point_validation"]
                st.markdown(f"**{loader.SIM_LABELS[sim]}** — training run `{c['run']}` ({b['step']:,} steps, "
                            f"seed {c['args']['seed']}). Validation at the selected checkpoint: mean finish "
                            f"P{b['final_pos']:.2f}, {b['stops']:.2f} stops, {b['d_violations']} rule violations "
                            f"(selected on this same validation set, so slightly optimistic).")
        st.caption("Files: app/models/dqn_nn.zip, dqn_rf.zip, pace_nn.npz, pace_rf.pkl, races.pkl, model_card.json.")

    with st.expander("Limits to keep in mind"):
        st.markdown(
            "- The pace model learned from the data gives tyre wear a small weight (about 0.015 s/lap per lap of tyre age), "
            "so the simulator favours a single stop; the DQN mostly rediscovers that plateau.\n"
            "- Rivals replay their real race: they do not react to an undercut by this driver.\n"
            "- Rain and wet tyres are poorly modelled (very few examples).\n"
            "- The injected safety car only changes the simulated driver's lap times and overtaking; rivals keep their "
            "real times.\n"
            "- Circuits of the validation and test sets are mostly absent from training: circuit constants fall back to "
            "the training median.")


replay_tab()
