"""Generic DQN training script for the F1 pit stop environment (f1_env_fixed.py).
Accepts sim_path / cols_path / log_dir / total timesteps via CLI arguments and outputs
all console logs and reports in English.

Usage:
  python train_dqn_generic.py --sim sim_rf_local.pkl --cols rf_feature_columns.pkl --log-dir logs_dqn_rf_wet --steps 100000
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

common.ensure_local_import()  # so that joblib.load finds sim_nn_lib if needed
from f1_env_fixed import F1PitStopEnv  # noqa: E402

COMPOUNDS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
INCIDENTS = ["NONE", "SC", "VSC", "YELLOW", "RED"]
START_OPTS = {
    "start_position": 8,
    "start_compound_idx": 0,
    "air_temp": 25.0,
    "track_temp": 38.0,
    "rainfall": 0.0,
}


def run_report(model, env, label, seed=None):
    obs, _ = env.reset(seed=seed, options=START_OPTS)
    lines = [
        f"=== DQN SIMULATION REPORT ({label}) - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ===",
        f"Start -> Position: P{int(env.position)} | Starting compound: {COMPOUNDS[env.compound_idx]}",
    ]
    done, total = False, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        action = int(action)
        if action > 0:
            lines.append(
                f"  [Lap {env.lap}] PIT STOP -> Fitted {COMPOUNDS[action - 1]} "
                f"(Incident: {INCIDENTS[env.incident_idx]}, Position before pit: P{int(env.position)})"
            )
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
    lines.append(
        f"Finish -> Final position: P{int(info['position'])} | Total pit stops: {info['pit_stops']} "
        f"| Total reward: {total:.2f}"
    )
    return lines, total, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, help="path to the dict of 3 simulator models (.pkl)")
    ap.add_argument("--cols", default="rf_feature_columns.pkl")
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-laps", type=int, default=55)
    ap.add_argument(
        "--eval-episodes",
        type=int,
        default=20,
        help="extra episodes (start P8 SOFT) to average over; 0 = none",
    )
    a = ap.parse_args()

    torch.set_num_threads(1)
    os.makedirs(a.log_dir, exist_ok=True)
    logger = configure(a.log_dir, ["stdout", "log", "csv"])
    env = F1PitStopEnv(sim_path=a.sim, cols_path=a.cols, total_laps=a.total_laps)
    model = DQN(
        policy="MlpPolicy",
        env=env,
        learning_rate=1e-3,
        buffer_size=50_000,
        learning_starts=1_000,
        batch_size=64,
        gamma=0.99,
        exploration_fraction=0.3,
        exploration_final_eps=0.05,
        verbose=1,
        seed=a.seed,
    )
    model.set_logger(logger)

    t0 = time.time()
    model.learn(total_timesteps=a.steps)
    dt = time.time() - t0
    model.save(os.path.join(a.log_dir, "dqn_model"))
    sps = a.steps / dt
    print(f"Training: {dt:.0f}s ({sps:.1f} steps/s)")

    lines, total, info = run_report(model, env, os.path.basename(os.path.normpath(a.sim)), seed=a.seed)
    lines.append(f"[config] sim={a.sim} steps={a.steps} seed={a.seed} | training {dt:.0f}s = {sps:.1f} steps/s")

    if a.eval_episodes > 0:
        rews, finals, stops = [], [], []
        for k in range(a.eval_episodes):
            _, tr, inf = run_report(model, env, "eval", seed=1000 + k)
            rews.append(tr)
            finals.append(inf["position"])
            stops.append(inf["pit_stops"])
        lines.append(
            f"[eval {a.eval_episodes} episodes P8/SOFT, deterministic policy] reward "
            f"{np.mean(rews):.1f} +/- {np.std(rews):.1f} | final position {np.mean(finals):.2f} "
            f"+/- {np.std(finals):.2f} | pit stops {np.mean(stops):.2f}"
        )
    txt = "\n".join(lines)
    print("\n" + txt)
    with open(os.path.join(a.log_dir, "simulation_report.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")

    # ep_rew_mean evolution (progress.csv written by the SB3 logger)
    pc = os.path.join(a.log_dir, "progress.csv")
    evo = []
    with open(pc, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("rollout/ep_rew_mean") not in (None, ""):
                evo.append((int(float(r["time/total_timesteps"])), float(r["rollout/ep_rew_mean"])))
    with open(os.path.join(a.log_dir, "ep_rew_mean.txt"), "w", encoding="utf-8") as f:
        f.write("timesteps\tep_rew_mean\n")
        for t, v in evo:
            f.write(f"{t}\t{v:.2f}\n")
    print(f"Logs in {a.log_dir}")


if __name__ == "__main__":
    main()