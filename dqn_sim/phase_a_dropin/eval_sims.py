"""MAE (pos, ahead, behind) of the NN, the RF and the naive baseline (t+1 = t), on train/val/test,
distinguishing the IsPitInLap=1 rows. Writes eval_sims.txt.
"""
import os
import time

import joblib
import numpy as np

import common

common.ensure_local_import()
HERE = common.HERE

IDX = {"pos": common.FEATURE_COLS.index("Position"),
       "ahead": common.FEATURE_COLS.index("GapToCarAhead"),
       "behind": common.FEATURE_COLS.index("GapToCarBehind")}


def predict_all(models, X):
    return np.stack([models[n].predict(X) for n in common.TARGET_NAMES], axis=1)


def report(lines, title, X, Y, pit, preds):
    lines.append(f"--- {title} (n={len(X)}, dont pit-in={int(pit.sum())}) ---")
    lines.append(f"{'model':<12}{'subset':<10}{'MAE pos':>9}{'MAE pos(rnd.)':>15}{'MAE ahead':>11}{'MAE behind':>12}")
    for mname, P in preds.items():
        for lab, m in [("all", np.ones(len(X), bool)), ("pit=1", pit), ("pit=0", ~pit)]:
            if m.sum() == 0:
                continue
            e = [common.mae(Y[m, j], P[m, j]) for j in range(3)]
            er = common.mae(Y[m, 0], np.clip(np.round(P[m, 0]), 1, 22))
            lines.append(f"{mname:<12}{lab:<10}{e[0]:>9.3f}{er:>15.3f}{e[1]:>11.3f}{e[2]:>12.3f}")
    # signed bias on pit laps (mean predicted vs real effect)
    real = (Y[pit] - X[pit][:, [IDX['pos'], IDX['ahead'], IDX['behind']]]).mean(0)
    lines.append(f"Real mean effect of a stop (t+1 - t) [pos, ahead, behind]: "
                 + ", ".join(f"{v:+.2f}" for v in real))
    for mname, P in preds.items():
        eff = (P[pit] - X[pit][:, [IDX['pos'], IDX['ahead'], IDX['behind']]]).mean(0)
        lines.append(f"  predicted mean effect {mname:<8}: " + ", ".join(f"{v:+.2f}" for v in eff))
    lines.append("")


def main():
    data = common.load_transitions()
    nn = joblib.load(os.path.join(HERE, "sim_nn.pkl"))
    rf = joblib.load(os.path.join(HERE, "sim_rf_local.pkl"))
    rp = os.path.join(HERE, "sim_nn_resid.pkl")
    nnr = joblib.load(rp) if os.path.exists(rp) else None
    for m in rf.values():
        m.n_jobs = 1
    lines = ["Simulator evaluation (transition t -> t+1), split by race.",
             "MAE pos(rnd.) = position rounded and clipped as in Victor's env.", ""]
    for split in ["val", "test", "train"]:
        X, Y, pit, _ = data[split]
        naive = np.stack([X[:, IDX[n]] for n in common.TARGET_NAMES], axis=1)
        preds = {"NN": predict_all(nn, X)}
        if nnr is not None:
            preds["NN-resid"] = predict_all(nnr, X)
        preds.update({"RF": predict_all(rf, X), "naive": naive})
        report(lines, split.upper(), X, Y, pit, preds)

    # single-sample prediction speed (as in the env)
    x1 = data["test"][0][:1]
    for name, mod in [("NN", nn), ("RF(n_jobs=1)", rf)] + ([("NN-resid", nnr)] if nnr else []):
        n = 300
        t0 = time.perf_counter()
        for _ in range(n):
            for k in common.TARGET_NAMES:
                mod[k].predict(x1)
        dt = (time.perf_counter() - t0) / n
        lines.append(f"Latency {name}: {dt*1e3:.3f} ms for the 3 predictions of one step")
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(HERE, "eval_sims.txt"), "w", encoding="utf-8") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
