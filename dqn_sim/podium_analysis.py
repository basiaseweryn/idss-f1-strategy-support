"""
Where does the agent gain places? Change in final position against the real strategy replayed, grouped by
starting position and by position of the replayed real strategy (near-podium drivers vs the rest).

    python podium_analysis.py --split val --nn dqn_nn_rj_s0_s0 --rf dqn_rf_rj_s0_s0 --out podium_val
"""
import argparse
import json
import pickle

import numpy as np
from stable_baselines3 import DQN

import env_v2 as ev
import pace_models as pm
from evaluate_v2 import boot_ci, run_dqn
from paths import RACES, RESULTS, RUNS

BINS = [("P1-P3", 1, 3), ("P4-P6", 4, 6), ("P7-P10", 7, 10), ("P11+", 11, 99)]


def summarize(delta, key, groups):
    rows = {}
    for name, lo, hi in BINS:
        m = (key >= lo) & (key <= hi)
        if m.sum() < 5:
            continue
        mean, a, b = boot_ci(delta[m], np.asarray(groups)[m])
        rows[name] = dict(n=int(m.sum()), mean=mean, ci95=[a, b], gain_pct=100 * float(np.mean(delta[m] < 0)),
                          loss_pct=100 * float(np.mean(delta[m] > 0)),
                          best_possible_gain=float(np.mean(key[m] - 1)))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--nn", required=True)
    ap.add_argument("--rf", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    races = pickle.load(open(RACES, "rb"))
    paces = pm.load_models()
    out = {}
    for sim in ("nn", "rf"):
        env = ev.F1StrategyEnvV2(races, paces[sim], split=a.split, seed=1)
        eps = env.episodes
        groups = [ri for ri, _ in eps]
        rep = [ev.run_scripted(env, ep, "replay") for ep in eps]
        rep_pos = np.array([i["final_position"] for i in rep], float)
        start = np.array([i["start_position"] for i in rep], float)
        pols = {"one_stop": [ev.run_scripted(env, ep, "one_stop") for ep in eps]}
        for label, run in (("dqn_nn", a.nn), ("dqn_rf", a.rf)):
            m = DQN.load(RUNS / run / "best_model.zip", device="cpu")
            pols[label] = [run_dqn(m, env, ep) for ep in eps]
        out[sim] = {}
        for name, infos in pols.items():
            d = np.array([i["final_position"] for i in infos], float) - rep_pos
            out[sim][name] = dict(by_start=summarize(d, start, groups), by_replay_position=summarize(d, rep_pos, groups))
    (RESULTS / f"{a.out}.json").write_text(json.dumps(out, indent=1))
    for sim, t in out.items():
        print(f"\n== evaluated in the {sim.upper()} simulator: change in final position vs real strategy replayed (negative = better)")
        for pol, v in t.items():
            for grp in ("by_start", "by_replay_position"):
                print(f"{pol:9s} {grp:19s}", " | ".join(f"{k} n={r['n']} {r['mean']:+.2f} [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}] gain {r['gain_pct']:.0f}%/loss {r['loss_pct']:.0f}%" for k, r in v[grp].items()))
