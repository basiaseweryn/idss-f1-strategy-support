"""Entraine 3 MLP (2x128) pour Next_Position / Next_GapAhead / Next_GapBehind -> sim_nn.pkl.

Memes transitions, memes 23 colonnes et meme split par course que train_rf_sim_baseline.py.
"""
import argparse
import copy
import os
import time

import joblib
import numpy as np
import torch
from torch import nn

import common
from sim_nn_lib import NumpyMLPRegressor

HERE = common.HERE
RES = {'pos': common.FEATURE_COLS.index('Position'),
       'ahead': common.FEATURE_COLS.index('GapToCarAhead'),
       'behind': common.FEATURE_COLS.index('GapToCarBehind')}


def train_one(Xtr, ytr, Xva, yva, seed, max_epochs, patience, lr, batch, hidden, residual_idx=None):
    if residual_idx is not None:  # le reseau apprend le delta (t+1 - t)
        ytr = ytr - Xtr[:, residual_idx]
        yva = yva - Xva[:, residual_idx]
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_mean = Xtr.mean(0)
    x_std = Xtr.std(0)
    x_std[x_std < 1e-6] = 1.0  # colonnes constantes (ex: Compound_UNKNOWN) -> pas de division par 0
    y_mean, y_std = float(ytr.mean()), float(ytr.std())
    f = lambda X: torch.tensor((X - x_mean) / x_std, dtype=torch.float32)
    g = lambda y: torch.tensor(((y - y_mean) / y_std)[:, None], dtype=torch.float32)
    xt, yt, xv, yv = f(Xtr), g(ytr), f(Xva), g(yva)

    net = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.ReLU(),
                        nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    loss_fn = nn.HuberLoss(delta=1.0)
    best, best_state, bad, hist = np.inf, None, 0, []
    n = len(xt)
    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(net(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = loss_fn(net(xv), yv).item()
        sched.step(vl)
        hist.append(vl)
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    lins = [m for m in net if isinstance(m, nn.Linear)]
    weights = [l.weight.detach().numpy().T.copy() for l in lins]
    biases = [l.bias.detach().numpy().copy() for l in lins]
    return NumpyMLPRegressor(weights, biases, x_mean, x_std, y_mean, y_std, residual_idx), len(hist), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--residual", action="store_true",
                    help="variante : predire le delta (t+1 - t) au lieu de la valeur absolue")
    ap.add_argument("--out", default=os.path.join(HERE, "sim_nn.pkl"))
    a = ap.parse_args()

    torch.set_num_threads(4)
    data = common.load_transitions()
    Xtr, Ytr = data["train"][0], data["train"][1]
    Xva, Yva = data["val"][0], data["val"][1]
    print(f"train={len(Xtr)} val={len(Xva)} test={len(data['test'][0])}")

    models = {}
    for j, name in enumerate(common.TARGET_NAMES):
        t0 = time.time()
        m, ep, best = train_one(Xtr, Ytr[:, j], Xva, Yva[:, j], a.seed + j, a.epochs, a.patience,
                                a.lr, a.batch, a.hidden, RES[name] if a.residual else None)
        models[name] = m
        print(f"[{name}] {ep} epochs, meilleure perte val (Huber std) {best:.4f}, "
              f"val MAE {common.mae(Yva[:, j], m.predict(Xva)):.3f}, {time.time() - t0:.0f}s")

    joblib.dump(models, a.out)
    joblib.dump(list(common.FEATURE_COLS), os.path.join(HERE, "rf_feature_columns.pkl"))
    print("Sauvegarde:", a.out)


if __name__ == "__main__":
    main()
