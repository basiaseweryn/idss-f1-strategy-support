"""
Recommendation from a hand-entered state (same inputs as the CBR page), without replaying a specific race.

The driver is inserted into a REFERENCE race of the same circuit: the other cars replay that race
(pace, stops), and the track status/weather/temperature entered apply to the rest of the race. The DQN then answers:
pit now? in N laps? what roadmap of stops?
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import advisor
import env_v2 as ev

INCIDENT_CODE = {"Green": 0, "Yellow flag": 1, "VSC": 2, "Safety car": 3, "Red flag": 4}
INCIDENT_KEY = {1: "yellow", 2: "vsc", 3: "sc", 4: "red"}
NEUTRAL = {2, 3, 4}


@dataclass
class Scenario:
    circuit: str
    lap: int
    compound: str
    tyre_age: int
    position: int
    gap_ahead: float
    gap_behind: float
    incident: str = "Green"
    rain: bool = False
    track_temp: float = 34.0
    start_pos: int = 10
    compounds_used: tuple = ()          # compounds already used in the race (besides the current one)
    stops_done: int = 0
    follow_reference_events: bool = False
    team_pit_delta: float = 0.0
    reference: tuple | None = None      # (year, circuit) forced; otherwise chosen automatically


def circuits(races: list[dict]) -> list[str]:
    return sorted({r["gp"] for r in races})


def reference_race(races: list[dict], sc: Scenario) -> dict:
    """Race at the circuit with the fewest neutralised laps (SC/VSC/red) after the current lap, then the most recent."""
    cands = [r for r in races if r["gp"] == sc.circuit]
    if sc.reference:
        forced = [r for r in cands if (r["year"], r["gp"]) == tuple(sc.reference)]
        cands = forced or cands
    if not cands:
        raise ValueError(f"no reference race for {sc.circuit}")

    def key(r):
        inc = r["inc"][min(sc.lap, r["T"]):r["T"] + 1]
        n_neutral = 0 if not sc.follow_reference_events and not sc.reference else int(np.isin(inc, list(NEUTRAL)).sum())
        return (n_neutral, -r["year"])

    return sorted(cands, key=key)[0]


def build_env(sc: Scenario, races: list[dict], pace_model) -> tuple[ev.F1StrategyEnvV2, dict]:
    ref = reference_race(races, sc)
    one = dict(ref)
    env = ev.F1StrategyEnvV2([one], pace_model, split=ref["split"], seed=0)
    comp = sc.compound
    used = {c for c in sc.compounds_used if c in ("SOFT", "MEDIUM", "HARD")}
    if comp in ("SOFT", "MEDIUM", "HARD"):
        used.add(comp)
    wet_used = comp in ("INTERMEDIATE", "WET") or any(c in ("INTERMEDIATE", "WET") for c in sc.compounds_used)
    _, info = env.reset_live(
        (0, 0), sc.lap, comp, sc.tyre_age, sc.position, sc.gap_ahead, sc.gap_behind, sc.start_pos, used, wet_used,
        sc.stops_done, incident=INCIDENT_CODE[sc.incident], rain=1.0 if sc.rain else 0.0, track_temp=sc.track_temp,
        follow_reference_events=sc.follow_reference_events, team_pit_delta=sc.team_pit_delta)
    info.update(reference=f"{ref['year']} {ref['gp']}", total_laps=ref["T"])
    return env, info


def recommend_live(sc: Scenario, races: list[dict], pace_model, model, seeds: list | None = None,
                   conf_card: dict | None = None, primary: int = 0) -> dict:
    """seeds: all the DQNs of this simulator (vote), primary: index of `model` among them, conf_card: tau and
    reference state fitted by explain.py. Without them the confidence and the explanation are left out."""
    env, info = build_env(sc, races, pace_model)
    rec = advisor.recommend(env, model)
    confidence = explanation = None
    if seeds and conf_card:
        import numpy as np

        import explain
        confidence = explain.assess(env, seeds, primary, conf_card["tau"])
        explanation = explain.explain(env, seeds, primary, np.array(conf_card["reference_obs"], dtype=np.float32))
    T, lap = info["total_laps"], env.t
    # blocks for the strategy bar (same format as the CBR page)
    stops = []
    for txt in rec["feuille_de_route"]:
        l, c = txt.replace("tour ", "").split(" -> ")
        stops.append((int(l), c))
    blocks, start = [], max(1, lap - sc.tyre_age + 1)
    if start > 1:
        blocks.append(dict(compound="UNKNOWN", start_lap=1, end_lap=start - 1, laps=start - 1, rained=False, incidents=[]))
    cur_comp, seg_start = sc.compound, start
    for l, c in stops:
        blocks.append(dict(compound=cur_comp, start_lap=seg_start, end_lap=l, laps=l - seg_start + 1, rained=False, incidents=[]))
        cur_comp, seg_start = c, l + 1
    blocks.append(dict(compound=cur_comp, start_lap=seg_start, end_lap=T, laps=T - seg_start + 1, rained=False, incidents=[]))
    return dict(rec=rec, blocks=blocks, info=info, stops=stops, total_laps=T, lap=lap,
                confidence=confidence, explanation=explanation)
