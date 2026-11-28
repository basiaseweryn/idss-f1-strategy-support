"""Consensus de plusieurs DQN (moyenne des Q-valeurs) : reduit la variance entre graines. Evalue sur val (ou test)."""
import argparse, pickle, numpy as np, torch
from stable_baselines3 import DQN
import env_v2 as ev, pace_models as pm
from evaluate_v2 import boot_ci
from pathlib import Path
from paths import RACES, RUNS

class Ensemble:
    def __init__(self, names):
        self.models = [DQN.load(RUNS / n / "best_model.zip", device="cpu") for n in names]
    def predict(self, obs, deterministic=True):
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q = torch.stack([m.q_net(x)[0] for m in self.models]).mean(0)
        return int(q.argmax()), None

def run(policy, env):
    out = []
    for ep in env.episodes:
        obs, _ = env.reset(options={"episode": ep}); done = False
        while not done:
            a, _ = policy.predict(obs); obs, _, done, _, info = env.step(int(a))
        out.append(info)
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val"); ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--deg_scale", type=float, default=1.0); ap.add_argument("--sim", default="nn")
    a = ap.parse_args()
    races = pickle.load(open(RACES, "rb"))
    env = ev.F1StrategyEnvV2(races, pm.load_models()[a.sim], split=a.split, seed=1, deg_scale=a.deg_scale)
    rep = np.array([i["final_position"] for i in [ev.run_scripted(env, e, "replay") for e in env.episodes]], float)
    one = np.array([i["final_position"] for i in [ev.run_scripted(env, e, "one_stop") for e in env.episodes]], float)
    infos = run(Ensemble(a.runs), env)
    fp = np.array([i["final_position"] for i in infos], float)
    g = [ri for ri, _ in env.episodes]; m, lo, hi = boot_ci(fp - rep, g); m1, lo1, hi1 = boot_ci(fp - one, g)
    nst = sum(i["stops"] for i in infos); neu = sum(i.get("pit_neutral_count", 0) for i in infos)
    print(f"consensus de {len(a.runs)} modeles ({a.split}, deg x{a.deg_scale}, sim {a.sim}): pos {fp.mean():.2f} | rejeu {rep.mean():.2f} | 1 arret {one.mean():.2f} | "
          f"delta vs rejeu {m:+.2f} [{lo:+.2f},{hi:+.2f}] | delta vs 1 arret {m1:+.2f} [{lo1:+.2f},{hi1:+.2f}] | "
          f"arrets {nst/len(infos):.2f} | sous SC/VSC {100*neu/max(nst,1):.0f}% | viol D {sum(i['rule_d_violation'] for i in infos)}")
