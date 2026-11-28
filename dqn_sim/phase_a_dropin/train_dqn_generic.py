"""Meme script DQN que train_dqn_rf_en.py (memes hyperparametres), mais sim_path / cols_path /
log_dir / nombre de pas passes en ligne de commande, et l'env corrige f1_env_fixed.

Usage (depuis dqn_sim/phase_a_dropin/) :
  python train_dqn_generic.py --sim sim_nn.pkl --cols rf_feature_columns.pkl --log-dir logs_dqn_nn --steps 30000
"""
import argparse
import csv
import os
import time
from datetime import datetime

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.logger import configure

import common

common.ensure_local_import()  # pour que joblib.load retrouve sim_nn_lib
from f1_env_fixed import F1PitStopEnv  # noqa: E402

COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
INCIDENTS = ["NONE", "SC", "VSC"]
START_OPTS = {"start_position": 8, "start_compound_idx": 0, "air_temp": 25.0, "track_temp": 38.0,
              "rainfall": 0.0}


def run_report(model, env, label, seed=None):
    obs, _ = env.reset(seed=seed, options=START_OPTS)
    lines = [f"=== REPORTE DE SIMULACION DQN ({label}) - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===",
             f"Salida -> Posicion: P{int(env.position)} | Compuesto inicial: {COMPOUNDS[env.compound_idx]}"]
    done, total = False, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        if action > 0:
            lines.append(f"  [Vuelta {env.lap}] PIT STOP -> Monta {COMPOUNDS[action - 1]} "
                         f"(Incidente: {INCIDENTS[env.incident_idx]}, Posicion antes de parar: P{int(env.position)})")
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
    lines.append(f"Meta -> Posicion final: P{int(info['position'])} | Total paradas: {info['pit_stops']} "
                 f"| Recompensa total: {total:.2f}")
    return lines, total, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, help="chemin du dict de 3 modeles (.pkl)")
    ap.add_argument("--cols", default="rf_feature_columns.pkl")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-laps", type=int, default=55)
    ap.add_argument("--eval-episodes", type=int, default=20,
                    help="episodes supplementaires (depart P8 SOFT) pour une moyenne ; 0 = aucun")
    a = ap.parse_args()

    torch.set_num_threads(1)
    os.makedirs(a.log_dir, exist_ok=True)
    logger = configure(a.log_dir, ["stdout", "log", "csv"])
    env = F1PitStopEnv(sim_path=a.sim, cols_path=a.cols, total_laps=a.total_laps)
    model = DQN(policy="MlpPolicy", env=env, learning_rate=1e-3, buffer_size=50_000,
                learning_starts=1_000, batch_size=64, gamma=0.99, exploration_fraction=0.3,
                exploration_final_eps=0.05, verbose=1, seed=a.seed)
    model.set_logger(logger)

    t0 = time.time()
    model.learn(total_timesteps=a.steps)
    dt = time.time() - t0
    model.save(os.path.join(a.log_dir, "dqn_model"))
    sps = a.steps / dt
    print(f"Entrenamiento: {dt:.0f}s ({sps:.1f} pasos/s)")

    lines, total, info = run_report(model, env, os.path.basename(os.path.normpath(a.sim)), seed=a.seed)
    lines.append(f"[config] sim={a.sim} steps={a.steps} seed={a.seed} | entrenamiento {dt:.0f}s = {sps:.1f} pasos/s")

    if a.eval_episodes > 0:
        rews, finals, stops = [], [], []
        for k in range(a.eval_episodes):
            _, tr, inf = run_report(model, env, "eval", seed=1000 + k)
            rews.append(tr); finals.append(inf["position"]); stops.append(inf["pit_stops"])
        lines.append(f"[eval {a.eval_episodes} episodios P8/SOFT, politica determinista] recompensa "
                     f"{np.mean(rews):.1f} +/- {np.std(rews):.1f} | posicion final {np.mean(finals):.2f} "
                     f"+/- {np.std(finals):.2f} | paradas {np.mean(stops):.2f}")
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(a.log_dir, "resultado_simulacion.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")

    # evolution de ep_rew_mean (progress.csv ecrit par le logger SB3)
    pc = os.path.join(a.log_dir, "progress.csv")
    evo = []
    with open(pc, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("rollout/ep_rew_mean") not in (None, ""):
                evo.append((int(float(r["time/total_timesteps"])), float(r["rollout/ep_rew_mean"])))
    with open(os.path.join(a.log_dir, "ep_rew_mean.txt"), "w") as f:
        f.write("timesteps\tep_rew_mean\n")
        for t, v in evo:
            f.write(f"{t}\t{v:.2f}\n")
    print(f"Logs dans {a.log_dir}")


if __name__ == "__main__":
    main()
