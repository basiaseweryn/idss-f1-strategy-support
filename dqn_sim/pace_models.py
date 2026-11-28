"""
Modeles de simulation de rythme : reseau de neurones (torch) et Random Forest (sklearn).

Ils ont EXACTEMENT la meme interface (`predict(X) -> (n,)`) pour pouvoir se brancher au meme environnement
et a la meme politique DQN. Cible : ecart de rythme du pilote par rapport a la mediane du peloton
(secondes/tour, > 0 = plus lent). Entrainement sur les courses `train`, arret precoce sur `val`,
mesure finale sur `test`, tout par COURSE (pas de fuite entre tours voisins).

Usage : python pace_models.py   (entraine, evalue, sauvegarde pace_nn.npz et pace_rf.pkl)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

import simdata as sd

from paths import MODELS

NN_PATH = MODELS / "pace_nn.npz"
RF_PATH = MODELS / "pace_rf.pkl"


class NumpyMLP:
    """MLP evalue en numpy pur (un echantillon par pas d'environnement : bien plus rapide que torch)."""

    def __init__(self, params: dict):
        self.mu, self.sd = params["mu"], params["sd"]
        self.ymu, self.ysd = float(params["ymu"]), float(params["ysd"])
        self.layers = [(params[f"W{i}"], params[f"b{i}"]) for i in range(params["n_layers"])]

    @staticmethod
    def _act(x):                                   # SiLU
        return x / (1.0 + np.exp(-x))

    def predict(self, X: np.ndarray) -> np.ndarray:
        h = (np.asarray(X, dtype=np.float32) - self.mu) / self.sd
        for k, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if k < len(self.layers) - 1:
                h = self._act(h)
        return (h[:, 0] * self.ysd + self.ymu).astype(np.float32)

    @classmethod
    def load(cls, path: Path = NN_PATH) -> "NumpyMLP":
        z = np.load(path)
        return cls({k: z[k] for k in z.files} | {"n_layers": int(z["n_layers"])})


def train_nn(Xtr, ytr, Xva, yva, hidden=128, epochs=60, seed=0, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sdv = Xtr.mean(0), Xtr.std(0) + 1e-6
    ymu, ysd = float(ytr.mean()), float(ytr.std())
    f = lambda X: torch.as_tensor((X - mu) / sdv, dtype=torch.float32)
    g = lambda y: torch.as_tensor((y - ymu) / ysd, dtype=torch.float32)
    xt, yt, xv, yv = f(Xtr), g(ytr), f(Xva), g(yva)
    net = nn.Sequential(nn.Linear(xt.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                        nn.Linear(hidden, hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.HuberLoss(delta=1.0)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for s in range(0, len(xt), 1024):
            idx = perm[s:s + 1024]
            loss = loss_fn(net(xt[idx]).squeeze(-1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_fn(net(xv).squeeze(-1), yv))
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
        if ep % 10 == 0 or bad == 0 and ep % 5 == 0:
            log(f"  NN epoch {ep:2d} val huber={v:.4f}")
        if bad >= 12:
            log(f"  arret precoce epoch {ep}")
            break
    net.load_state_dict(best_state)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    params = {"mu": mu.astype(np.float32), "sd": sdv.astype(np.float32), "ymu": ymu, "ysd": ysd, "n_layers": len(lin)}
    for i, m in enumerate(lin):
        params[f"W{i}"] = m.weight.detach().numpy().T.astype(np.float32)
        params[f"b{i}"] = m.bias.detach().numpy().astype(np.float32)
    np.savez(NN_PATH, **params)
    return NumpyMLP.load()


def train_rf(Xtr, ytr, n_estimators=60):
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=n_estimators, max_depth=14, min_samples_leaf=30, n_jobs=-1, random_state=0)
    rf.fit(Xtr, ytr)
    joblib.dump(rf, RF_PATH, compress=3)
    rf.n_jobs = 1                                   # un seul echantillon par pas : pas de surcout de threads
    return rf


def load_models():
    rf = joblib.load(RF_PATH)
    rf.n_jobs = 1
    return {"nn": NumpyMLP.load(), "rf": rf}


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def curve(model, comp_c, role, ages, track=35.0, lap_time=90.0, pit=22.0, total_laps=57):
    """Pace en fonction de l'age du pneu, sur des couples (tour, age) realistes : le relais commence au tour 3."""
    laps = ages + 2
    X = sd.pace_features(np.full(len(ages), comp_c), role, ages, 0.0, track, 25.0, laps / total_laps, laps, 0.0,
                         lap_time, pit)
    return model.predict(X)


if __name__ == "__main__":
    t0 = time.time()
    x = sd.pace_frame()
    parts = {s: sd.pace_xy(x[x["Split"] == s]) for s in ("train", "val", "test")}
    (Xtr, ytr), (Xva, yva), (Xte, yte) = parts["train"], parts["val"], parts["test"]
    print("lignes:", {k: len(v[1]) for k, v in parts.items()})
    report: dict = {"n": {k: len(v[1]) for k, v in parts.items()}}

    print("entrainement NN ...")
    m_nn = train_nn(Xtr, ytr, Xva, yva)
    print("entrainement RF ...")
    m_rf = train_rf(Xtr, ytr)

    # references triviales
    zero_va, zero_te = mae(yva, 0 * yva), mae(yte, 0 * yte)
    comp_mean = {c: float(ytr[Xtr[:, 0] == c].mean()) for c in np.unique(Xtr[:, 0])}
    base = lambda X: np.array([comp_mean.get(c, 0.0) for c in X[:, 0]], dtype=np.float32)
    from sklearn.linear_model import LinearRegression
    lin_team = LinearRegression().fit(Xtr[:, [sd.PACE_COLS.index("TeamRollingPaceDelta")]], ytr)
    ia, it = sd.PACE_COLS.index("TyreLife"), sd.PACE_COLS.index("TeamRollingPaceDelta")
    lin_ta = LinearRegression().fit(Xtr[:, [it, ia]], ytr)
    rows = {"zero (= mediane du peloton)": (zero_va, zero_te),
            "lineaire (equipe)": (mae(yva, lin_team.predict(Xva[:, [it]])), mae(yte, lin_team.predict(Xte[:, [it]]))),
            "lineaire (equipe + age pneu)": (mae(yva, lin_ta.predict(Xva[:, [it, ia]])), mae(yte, lin_ta.predict(Xte[:, [it, ia]]))),
            "moyenne par gomme": (mae(yva, base(Xva)), mae(yte, base(Xte))),
            "NN": (mae(yva, m_nn.predict(Xva)), mae(yte, m_nn.predict(Xte))),
            "RF": (mae(yva, m_rf.predict(Xva)), mae(yte, m_rf.predict(Xte)))}
    print(f"{'modele':32s} MAE val   MAE test  (secondes/tour)")
    for k, (a, b) in rows.items():
        print(f"{k:32s} {a:6.3f}   {b:6.3f}")
    report["mae"] = {k: {"val": a, "test": b} for k, (a, b) in rows.items()}

    # tests de plausibilite physique, sur des (tour, age) realistes
    ages = np.arange(1, 46)
    ia_col = sd.PACE_COLS.index("CompoundHardnessC")
    cap = {int(c): int(np.percentile(Xtr[Xtr[:, ia_col] == c, sd.PACE_COLS.index("TyreLife")], 99))
           for c in np.unique(Xtr[:, ia_col]) if c <= 5}
    report["age_cap_p99"] = cap
    print("age max (p99) vu a l'entrainement par gomme:", cap)
    report["curve"], report["ordre_gommes_pneu_neuf_age5"] = {}, {}
    roles = {"SOFT": (5, 0), "MEDIUM": (4, 1), "HARD": (3, 2)}           # (numero C typique, role)
    for name, m in (("NN", m_nn), ("RF", m_rf)):
        for rname, (c, role) in roles.items():
            y = curve(m, c, role, ages)
            inside = ages <= cap.get(c, 45)
            slope = float(np.polyfit(ages[inside], y[inside], 1)[0])
            report["curve"][f"{name}_{rname}"] = {"pente_s_par_tour": round(slope, 4), "age5": round(float(y[4]), 3),
                                                   "age20": round(float(y[19]), 3), "monotone_croissante": bool(np.all(np.diff(y[inside]) > -0.02))}
            print(f"{name} {rname}: pente {slope:+.4f} s/tour/tour, delta age 5 {y[4]:+.2f} -> age 20 {y[19]:+.2f}")
        a5 = {r: float(curve(m, c, role, np.array([5]))[0]) for r, (c, role) in roles.items()}
        ok = a5["SOFT"] < a5["MEDIUM"] < a5["HARD"]
        report["ordre_gommes_pneu_neuf_age5"][name] = {**{k: round(v, 3) for k, v in a5.items()}, "ordre_S<M<H": ok}
        print(f"{name} ordre a age 5 (attendu SOFT < MEDIUM < HARD) : {a5} -> {'OK' if ok else 'VIOLE'}")
    # vitesse
    X1 = Xte[:1]
    for name, m in (("NN", m_nn), ("RF", m_rf)):
        t = time.perf_counter()
        for _ in range(300):
            m.predict(X1)
        report[f"ms_par_prediction_{name}"] = round((time.perf_counter() - t) / 300 * 1000, 3)
    print("ms/prediction:", report["ms_par_prediction_NN"], "(NN)", report["ms_par_prediction_RF"], "(RF)")
    (MODELS / "pace_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"fini en {time.time() - t0:.0f}s")
