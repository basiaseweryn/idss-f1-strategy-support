"""
Entrainement du DQN (stable-baselines3, comme le DQN de Victor) sur l'environnement v2.

    python train_dqn_v2.py --sim nn --steps 400000 --seed 0
    python train_dqn_v2.py --sim rf --steps 400000 --seed 0

Le simulateur (--sim nn|rf) est le seul changement entre les deux entrainements : meme env, meme DQN,
memes hyperparametres. Le meilleur modele sur la validation (courses jamais vues) est conserve.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

import env_v2 as ev
import pace_models as pm

from paths import RACES, RUNS
EXPLORE_PROBS = np.array([0.94, 0.02, 0.02, 0.02])      # l'exploration aleatoire ne doit pas rentrer a tous les tours


class BiasedDQN(DQN):
    """DQN dont l'exploration epsilon tire 'rester en piste' la plupart du temps (un arret est rare)."""

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        """Meme exploration biaisee pendant les `learning_starts` premiers pas (SB3 tire sinon uniformement)."""
        if self.num_timesteps < learning_starts:
            a = np.random.choice(4, size=n_envs, p=EXPLORE_PROBS)
            return a, a
        return super()._sample_action(learning_starts, action_noise, n_envs)

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        if not deterministic and np.random.rand() < self.exploration_rate:
            if self.policy.is_vectorized_observation(observation):
                action = np.random.choice(4, size=observation.shape[0], p=EXPLORE_PROBS)
            else:
                action = np.array(np.random.choice(4, p=EXPLORE_PROBS))
            return action, state
        return self.policy.predict(observation, state, episode_start, deterministic)


def evaluate_greedy(model, env: ev.F1StrategyEnvV2, episodes: list[tuple[int, int]]) -> dict:
    fin, gain, pts, stops, viol = [], [], [], [], 0
    for ep in episodes:
        obs, _ = env.reset(options={"episode": ep})
        done, info = False, {}
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(int(a))
        fin.append(info["final_position"])
        gain.append(info["start_position"] - info["final_position"])
        pts.append(info["points"])
        stops.append(info["stops"])
        viol += info["rule_d_violation"]
    return dict(final_pos=float(np.mean(fin)), gain=float(np.mean(gain)), points=float(np.mean(pts)),
                stops=float(np.mean(stops)), d_violations=int(viol), n=len(episodes))


class ValCallback(BaseCallback):
    def __init__(self, val_env, every: int, out: Path, n_eval: int = 120, seed: int = 0):
        super().__init__()
        self.val_env, self.every, self.out = val_env, every, out
        rng = np.random.default_rng(123)
        eps = val_env.episodes
        self.eval_eps = [eps[i] for i in rng.permutation(len(eps))[:n_eval]]
        self.best = -1e9
        self.history: list[dict] = []
        self.t0 = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every == 0:
            m = evaluate_greedy(self.model, self.val_env, self.eval_eps)
            m.update(step=self.num_timesteps, elapsed_s=round(time.time() - self.t0))
            ep_rew = np.mean([e["r"] for e in self.model.ep_info_buffer]) if len(self.model.ep_info_buffer) else float("nan")
            m["train_ep_reward"] = float(ep_rew)
            self.history.append(m)
            score = -m["final_pos"] - 50.0 * m["d_violations"] / m["n"]
            tag = ""
            if score > self.best:
                self.best = score
                self.model.save(self.out / "best_model")
                tag = "  <- meilleur"
            print(f"[val] pas {m['step']:7d} pos finale {m['final_pos']:.2f} gain {m['gain']:+.2f} pts {m['points']:.2f} "
                  f"arrets {m['stops']:.2f} violD {m['d_violations']} ep_rew_train {ep_rew:.1f} ({m['elapsed_s']}s){tag}", flush=True)
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", choices=["nn", "rf"], required=True)
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--time_w", type=float, default=0.0)
    ap.add_argument("--deg_scale", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--target_update", type=int, default=1000)
    ap.add_argument("--explore_frac", type=float, default=0.5)
    ap.add_argument("--val_full", action="store_true")
    ap.add_argument("--bunching", action="store_true", help="essai : resserrement du peloton sous SC (double compte la perte SC deja nette, fidelite degradee)")
    args = ap.parse_args()

    races = pickle.load(open(RACES, "rb"))
    pace = pm.load_models()[args.sim]
    out = RUNS / f"dqn_{args.sim}{args.tag}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    train_env = ev.F1StrategyEnvV2(races, pace, split="train", seed=args.seed, time_w=args.time_w, deg_scale=args.deg_scale, bunching=args.bunching)
    val_env = ev.F1StrategyEnvV2(races, pace, split="val", seed=999, deg_scale=args.deg_scale, bunching=args.bunching)

    model = BiasedDQN(
        "MlpPolicy", train_env, learning_rate=args.lr, buffer_size=300_000, learning_starts=5_000, batch_size=args.batch,
        gamma=0.995, train_freq=4, gradient_steps=1, target_update_interval=args.target_update,
        exploration_fraction=args.explore_frac, exploration_final_eps=0.05, policy_kwargs=dict(net_arch=[128, 128]),
        verbose=0, seed=args.seed, device="cpu",
    )
    cb = ValCallback(val_env, every=40_000, out=out, n_eval=(10_000 if args.val_full else 120))
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb, progress_bar=False)
    model.save(out / "final_model")
    (out / "history.json").write_text(json.dumps({"args": vars(args), "elapsed_s": round(time.time() - t0),
                                                  "history": cb.history}, indent=1))
    print(f"termine en {time.time() - t0:.0f}s, modeles dans {out}")


if __name__ == "__main__":
    main()
