"""Sondes : politiques FIXES deroulees dans l'env pour chaque simulateur (sans DQN), et sensibilite
au statut de piste. Ecrit probe_sims.txt. Montre ce que chaque simulateur 'enseigne' a l'agent.
"""
import os
import numpy as np
import common
common.ensure_local_import()
from f1_env_fixed import F1PitStopEnv

HERE = common.HERE
OPT = {"start_position": 8, "start_compound_idx": 0, "air_temp": 25.0, "track_temp": 38.0, "rainfall": 0.0}
SIMS = {"NN": "sim_nn.pkl", "NN-resid": "sim_nn_resid.pkl", "RF": "sim_rf_local.pkl"}


def rollout(env, pit_laps, comp_action=3, seed=0):
    env.reset(seed=seed, options=OPT)
    tot, traj = 0.0, []
    done = False
    while not done:
        a = comp_action if env.lap in pit_laps else 0
        _, r, term, trunc, info = env.step(a)
        tot += r; traj.append(info["position"]); done = term or trunc
    return tot, traj


out = []
for name, path in SIMS.items():
    env = F1PitStopEnv(sim_path=os.path.join(HERE, path), cols_path=os.path.join(HERE, "rf_feature_columns.pkl"))
    out.append(f"## {name}")
    for label, laps, act in [("aucun arret (DSQ -80)", set(), 3), ("1 arret tour 15 HARD", {15}, 3),
                             ("1 arret tour 25 HARD", {25}, 3), ("1 arret tour 35 HARD", {35}, 3),
                             ("2 arrets 18+36", {18, 36}, 3)]:
        res = [rollout(env, laps, act, seed=s) for s in range(10)]
        rew = np.mean([r[0] for r in res]); fin = np.mean([r[1][-1] for r in res])
        mid = np.mean([r[1][min(30, len(r[1]) - 1)] for r in res])
        out.append(f"  {label:<24} recompense {rew:7.1f} | pos tour 31 {mid:5.2f} | pos finale {fin:5.2f}")
    # sensibilite statut de piste : meme etat, Green vs Safety Car vs VSC vs Red Flag
    x = np.zeros((1, 23), np.float32)
    ci = env.col_to_idx
    for k, v in dict(LapNumber=20, TyreLife=15, AirTemp=25, TrackTemp=38, GapToCarAhead=1.5,
                     GapToCarBehind=1.5, Position=8, Compound_MEDIUM=1).items():
        x[0, ci[k]] = v
    resp = []
    for inc in ["IncidentStatus_Green", "IncidentStatus_Safety Car", "IncidentStatus_VSC"]:
        for pit in (0, 1):
            y = x.copy(); y[0, ci[inc]] = 1; y[0, ci["PittedThisLap"]] = pit
            p = [float(env.sim_models[k].predict(y)[0]) for k in ("pos", "ahead", "behind")]
            resp.append(f"{inc.split('_')[1]}/pit={pit}: pos {p[0]:.2f} ahead {p[1]:.2f} behind {p[2]:.2f}")
    out.append("  sensibilite (P8, gaps 1.5, MEDIUM, tour 20): " + " | ".join(resp))
    out.append("")
txt = "\n".join(out); print(txt)
open(os.path.join(HERE, "probe_sims.txt"), "w").write(txt + "\n")
