"""Report figure: mean final position on validation during training (one curve per run)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from paths import RUNS, REPO

OUT = REPO / "documentation" / "plots" / "dqn" / "val_training_curves.png"
FAMILIES = [("NN simulator", "dqn_nn_rj_s", 9.82, 8.44), ("RF simulator", "dqn_rf_rj_s", 9.89, 8.56)]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (title, prefix, replay, one_stop) in zip(axes, FAMILIES):
    runs = sorted(Path(RUNS).glob(prefix + "*"))
    for d in runs:
        h = json.load(open(d / "history.json"))["history"]
        ax.plot([e["step"] / 1e3 for e in h], [e["final_pos"] for e in h], lw=1.4, label=d.name.split("_")[-1])
    ax.axhline(replay, color="k", ls="--", lw=1, label="real strategy replayed")
    ax.axhline(one_stop, color="gray", ls=":", lw=1.2, label="one stop at 44 %")
    ax.set_ylim(8.2, 9.95)
    ax.set_title(f"DQN, {title} ({len(runs)} seeds)")
    ax.set_xlabel("training steps (thousands)")
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
axes[0].set_ylabel("mean final position (validation)")
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, dpi=160)
print("wrote", OUT)
