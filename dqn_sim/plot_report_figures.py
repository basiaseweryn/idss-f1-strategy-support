"""Report figures: learned tyre wear of the two pace models, and the test gains of each policy.

    python plot_report_figures.py --nn_run dqn_nn_rj_s0_s0 --rf_run dqn_rf_rj_s0_s0 --results test_70_15_15
Learning curves: plot_val_curves.py.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import pace_models as pm
from paths import REPO, RESULTS

OUT = REPO / "documentation" / "plots" / "dqn"


def degradation():
    models = pm.load_models()
    ages = np.arange(1, 46)
    roles = {"SOFT": (5, 0, "#d62728"), "MEDIUM": (4, 1, "#daa520"), "HARD": (3, 2, "#666666")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, (key, title) in zip(axes, (("nn", "Neural network"), ("rf", "Random forest"))):
        for name, (c, role, col) in roles.items():
            ax.plot(ages, pm.curve(models[key], c, role, ages), color=col, label=name, lw=1.6)
        ax.set_title(title)
        ax.set_xlabel("Tyre age (laps)")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Pace delta vs field median (s/lap)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "learned_tyre_degradation.png", dpi=160)


def test_gains(nn_run, rf_run, results):
    res = json.loads((RESULTS / f"results_{results}.json").read_text())
    pols = [("1 stop (44%)", "one_stop", "#4daf4a"), ("1 stop, SC-reactive", "one_stop_sc", "#d9484a"),
            ("DQN (NN simulator)", nn_run, "#428bca"), ("DQN (RF simulator)", rf_run, "#ff9033")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    for ax, sim in zip(axes, ("nn", "rf")):
        for k, (label, key, col) in enumerate(pols):
            r = res[sim][key]
            m, lo, hi = r["delta_pos_vs_replay"], *r["ci95"]
            ax.barh(k, m, color=col)
            ax.errorbar(m, k, xerr=[[m - lo], [hi - m]], color="k", capsize=3, lw=1.5)
        ax.set_yticks(range(len(pols)))
        ax.set_yticklabels([p[0] for p in pols] if sim == "nn" else [])
        ax.axvline(0, color="k", lw=.8)
        ax.set_title(f"Evaluated in the {sim.upper()} simulator")
        ax.set_xlabel("Change in final position vs real strategy replayed\n(negative = better, 95% CI by race)")
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / "test_delta_position.png", dpi=160)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn_run", required=True)
    ap.add_argument("--rf_run", required=True)
    ap.add_argument("--results", default="test_70_15_15")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    degradation()
    test_gains(a.nn_run, a.rf_run, a.results)
    print("wrote figures in", OUT)
