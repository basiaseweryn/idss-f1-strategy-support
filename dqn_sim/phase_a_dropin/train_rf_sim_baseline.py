"""Baseline RandomForest (100 arbres, max_depth 15, comme Victor) sur les memes transitions/split.
Sortie : sim_rf_local.pkl (dict {'pos','ahead','behind'}, joblib compress=3).
"""
import os

import joblib
from sklearn.ensemble import RandomForestRegressor

import common

HERE = common.HERE


def main():
    data = common.load_transitions()
    Xtr, Ytr = data["train"][0], data["train"][1]
    print(f"train={len(Xtr)}")
    models = {}
    for j, name in enumerate(common.TARGET_NAMES):
        rf = RandomForestRegressor(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
        rf.fit(Xtr, Ytr[:, j])
        models[name] = rf
        print("entraine", name)
    out = os.path.join(HERE, "sim_rf_local.pkl")
    joblib.dump(models, out, compress=3)
    joblib.dump(list(common.FEATURE_COLS), os.path.join(HERE, "rf_feature_columns.pkl"))
    print("Sauvegarde:", out)


if __name__ == "__main__":
    main()
