"""
Evaluation finale (val ou test, UNE fois) des politiques, dans chacun des deux simulateurs (evaluation croisee).

Politiques : vraie strategie rejouee, 1 arret a 44 % de la course, DQN entraine avec le simulateur NN, DQN entraine
avec le simulateur RF. Chaque politique est evaluee dans le simulateur NN ET dans le simulateur RF : un DQN qui ne
gagne que dans le simulateur sur lequel il s'est entraine exploite ses erreurs.

    python evaluate_v2.py --split test --seeds 0
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN

import env_v2 as ev
import pace_models as pm

from paths import RACES, RESULTS, RUNS


def run_dqn(model, env, ep):
    obs, _ = env.reset(options={"episode": ep})
    done, info = False, {}
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(int(a))
    return info


def boot_ci(x, groups=None, n=3000, seed=0):
    """Moyenne et IC95 bootstrap. Avec `groups` (identifiant de course), on reechantillonne les COURSES
    (les pilotes d'une meme course partagent circuit, SC et erreurs du simulateur : ils ne sont pas independants)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    if groups is None:
        m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    else:
        g = np.asarray(groups)
        ids = np.unique(g)
        sums = {i: (x[g == i].sum(), int((g == i).sum())) for i in ids}
        m = []
        for _ in range(n):
            pick = rng.choice(ids, len(ids))
            m.append(sum(sums[i][0] for i in pick) / sum(sums[i][1] for i in pick))
        m = np.array(m)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--runs", nargs="+", required=True, help="noms de dossiers sous runs/ (ex. dqn_nn_s0)")
    ap.add_argument("--eval_sims", nargs="+", default=["nn", "rf"], choices=["nn", "rf"])
    ap.add_argument("--deg_scale", type=float, default=1.0, help="evaluer aussi dans un monde a degradation x k")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    races = pickle.load(open(RACES, "rb"))
    paces = pm.load_models()
    envs = {s: ev.F1StrategyEnvV2(races, paces[s], split=args.split, seed=1, deg_scale=args.deg_scale) for s in args.eval_sims}
    episodes = next(iter(envs.values())).episodes
    results: dict = {}

    for eval_sim, env in envs.items():
        base = {k: [ev.run_scripted(env, ep, k) for ep in episodes] for k in ("replay", "one_stop", "one_stop_sc")}
        policies = dict(base)
        for run in args.runs:
            path = RUNS / run / "best_model.zip"
            if path.exists():
                policies[run] = [run_dqn(DQN.load(path, device="cpu"), env, ep) for ep in episodes]
        rep = np.array([i["final_position"] for i in policies["replay"]], dtype=float)
        one = np.array([i["final_position"] for i in policies["one_stop"]], dtype=float)
        groups = [ri for ri, _ in episodes]
        table = {}
        for name, infos in policies.items():
            fp = np.array([i["final_position"] for i in infos], dtype=float)
            start = np.array([i["start_position"] for i in infos], dtype=float)
            d_pos = fp - rep
            m, lo, hi = boot_ci(d_pos, groups)
            m1, lo1, hi1 = boot_ci(fp - one, groups)
            nstops = float(np.sum([i["stops"] - 0 for i in infos]))
            neutral = float(np.sum([i.get("pit_neutral_count", 0) for i in infos]))
            table[name] = dict(
                n=len(infos), final_pos=float(fp.mean()), gain_vs_grid=float((start - fp).mean()),
                points=float(np.mean([i["points"] for i in infos])), stops=float(np.mean([i["stops"] for i in infos])),
                d_violation_pct=100.0 * float(np.mean([i["rule_d_violation"] for i in infos])),
                delta_pos_vs_replay=m, ci95=[lo, hi], delta_pos_vs_one_stop=m1, ci95_one_stop=[lo1, hi1], better_pct=100.0 * float(np.mean(d_pos < 0)),
                worse_pct=100.0 * float(np.mean(d_pos > 0)),
                pit_under_sc_vsc_pct=(100.0 * neutral / nstops) if nstops else 0.0,
            )
        real = np.array([i["real_final_position"] for i in policies["replay"]], dtype=float)
        table["_fidelity"] = dict(mae_pos_replay_vs_real=float(np.abs(rep - real).mean()),
                                  bias_pos_replay_minus_real=float((rep - real).mean()),
                                  corr=float(np.corrcoef(rep, real)[0, 1]))
        results[eval_sim] = table

    tag = args.out or args.split
    (RESULTS / f"results_{tag}.json").write_text(json.dumps(results, indent=1))
    lines = [f"# Resultats {args.split} (N = {len(episodes)} pilotes-courses), degradation x{args.deg_scale}\n"]
    for eval_sim, table in results.items():
        f = table.pop("_fidelity")
        lines.append(f"\n## Evalue dans le simulateur {eval_sim.upper()}  "
                     f"(rejeu de la vraie strategie : position moyenne {f['bias_pos_replay_minus_real']:+.2f} vs reelle, "
                     f"MAE {f['mae_pos_replay_vs_real']:.2f}, corr {f['corr']:.2f})\n")
        lines.append("| politique | pos finale | gain/grille | points | arrets | arrets sous SC/VSC % | viol. D % | delta pos vs rejeu [IC95 par course] | delta pos vs 1 arret [IC95 par course] |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for name, r in table.items():
            lines.append(f"| {name} | {r['final_pos']:.2f} | {r['gain_vs_grid']:+.2f} | {r['points']:.2f} | {r['stops']:.2f} | "
                         f"{r['pit_under_sc_vsc_pct']:.0f} | {r['d_violation_pct']:.1f} | "
                         f"{r['delta_pos_vs_replay']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | "
                         f"{r['delta_pos_vs_one_stop']:+.2f} [{r['ci95_one_stop'][0]:+.2f}, {r['ci95_one_stop'][1]:+.2f}] |")
    (RESULTS / f"results_{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
