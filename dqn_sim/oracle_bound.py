"""
Borne avec connaissance du futur ("oracle") : pour chaque pilote-course, on essaie TOUTES les strategies a 1 arret
(chaque tour, chaque gomme) et une grille de strategies a 2 arrets dans le simulateur (deterministe), et on garde la
meilleure. Ce n'est pas une politique realisable (elle connait la course) : c'est la marge maximale que le simulateur
laisse a une strategie fixe. Si la marge est petite, un DQN ne peut pas faire beaucoup mieux que le rejeu.
    python oracle_bound.py --split val --sim nn
"""
import argparse, itertools, json, pickle
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import env_v2 as ev, pace_models as pm

from paths import RACES, RESULTS
_G = {}

def _init(split, sim, deg):
    races = pickle.load(open(RACES, "rb"))
    _G["env"] = ev.F1StrategyEnvV2(races, pm.load_models()[sim], split=split, seed=0, deg_scale=deg)

def run_sched(env, ep, sched):
    env.reset(options={"episode": ep}); done = False; info = {}
    while not done:
        c = sched.get(env.t)
        _, _, done, _, info = env.step(0, forced_compound=c) if c else env.step(0)
    return info

def best_for_episode(ep):
    env = _G["env"]
    env.reset(options={"episode": ep}); T = env.T; start = env.compound
    rain = bool(env.R["rain"][2:T + 1].max() > 0)
    comps = ["SOFT", "MEDIUM", "HARD"]
    results = {"1": [], "2": []}
    for l in range(5, T - 4):
        for c in comps:
            i = run_sched(env, ep, {l: c}); results["1"].append((i["final_position"], i["race_time"], i["rule_d_violation"]))
    for l1 in range(5, T - 12, 3):
        for l2 in range(l1 + 8, T - 3, 3):
            for c1, c2 in itertools.product(comps, comps):
                i = run_sched(env, ep, {l1: c1, l2: c2}); results["2"].append((i["final_position"], i["race_time"], i["rule_d_violation"]))
    rep = ev.run_scripted(env, ep, "replay")
    out = dict(replay=(rep["final_position"], rep["race_time"]), rain=rain, race=env.R["gp"] + str(env.R["year"]))
    for k, v in results.items():
        ok = [x for x in v if x[2] == 0] or v
        out[f"best{k}_pos"] = min(x[0] for x in ok)
        out[f"best{k}_time"] = min(x[1] for x in ok)
        out[f"mean{k}_pos"] = float(np.mean([x[0] for x in ok]))
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="val"); ap.add_argument("--sim", default="nn")
    ap.add_argument("--deg_scale", type=float, default=1.0); ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    races = pickle.load(open(RACES, "rb"))
    eps = [(ri, ei) for ri, r in enumerate([r for r in races if r["split"] == a.split]) for ei in range(len(r["egos"]))]
    with Pool(a.procs, initializer=_init, initargs=(a.split, a.sim, a.deg_scale)) as p:
        res = p.map(best_for_episode, eps, chunksize=4)
    rp = np.array([r["replay"][0] for r in res], float)
    summ = dict(n=len(res), split=a.split, deg_scale=a.deg_scale,
                replay_pos=float(rp.mean()),
                oracle_1stop_pos=float(np.mean([r["best1_pos"] for r in res])),
                oracle_le2stop_pos=float(np.mean([min(r["best1_pos"], r["best2_pos"]) for r in res])),
                moyenne_toutes_strategies_1arret=float(np.mean([r["mean1_pos"] for r in res])),
                moyenne_toutes_strategies_2arrets=float(np.mean([r["mean2_pos"] for r in res])),
                gain_temps_oracle_1stop_vs_replay_s=float(np.mean([r["replay"][1] - r["best1_time"] for r in res])),
                gain_temps_oracle_le2_vs_replay_s=float(np.mean([r["replay"][1] - min(r["best1_time"], r["best2_time"]) for r in res])),
                n_pluie=int(sum(r["rain"] for r in res)))
    (RESULTS / f"oracle_{a.split}_deg{a.deg_scale:g}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
