"""Reproduce CBR input-feature importance for observed near-term pit behaviour.

Usage (from repository root):
    python scripts/evaluate_cbr_feature_importance.py

Training: 2021-24, validation/permutation importance: 2025, untouched test: 2026.
Outcome: whether a driver pitted in the next 1-3 laps (not optimality).
All drivers from a race stay in the same chronological split.
The report should not interpret this as an optimal-strategy causal analysis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FEATURES = [
    "GrandPrix", "RaceProgress", "Compound", "TyreLife", "IncidentStatus",
    "Rainfall", "Position", "GapToCarAhead", "GapToCarBehind", "TrackTemp",
]
CATEGORICAL = ["GrandPrix", "Compound", "IncidentStatus"]


def prepare(source: Path):
    df = pd.read_csv(source).sort_values(
        ["Year", "GrandPrix", "Driver", "LapNumber"]
    ).reset_index(drop=True)
    race_laps = df.groupby(["Year", "GrandPrix"])["LapNumber"].transform("max")
    df["RaceProgress"] = df["LapNumber"] / race_laps
    grp = df.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    y = np.zeros(len(df), dtype=bool)
    for distance in (1, 2, 3):
        pitted = grp["PittedThisLap"].shift(-distance).eq(True).to_numpy()
        future_lap = grp["LapNumber"].shift(-distance).to_numpy()
        delta = future_lap - df["LapNumber"].to_numpy()
        y |= pitted & (delta >= 1) & (delta <= 3)
    df["PitNext3"] = y.astype(int)
    # Mirror the CBR retrieval filter and avoid end-of-race censored windows.
    drv_last_lap = grp["LapNumber"].transform("max")
    keep = (drv_last_lap >= race_laps - 2) & (df["LapNumber"] <= race_laps - 3)
    df = df.loc[keep].copy()
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c]).codes.astype(float)
    for c in (set(FEATURES) - set(CATEGORICAL)):
        X[c] = pd.to_numeric(X[c], errors="coerce")
    return df, X, df["PitNext3"].to_numpy()


def analyze(source: Path, output: Path, sample: int = 9000, n_repeats: int = 2):
    df, X, y = prepare(source)
    splits = {"train_2021_2024": df["Year"] <= 2024,
              "validation_2025": df["Year"] == 2025,
              "test_2026": df["Year"] == 2026}
    model = HistGradientBoostingClassifier(
        max_iter=90, learning_rate=0.07, max_depth=5, min_samples_leaf=75,
        random_state=42, categorical_features=CATEGORICAL,
        early_stopping=False, l2_regularization=1.0,
    )
    model.fit(X.loc[splits["train_2021_2024"]], y[splits["train_2021_2024"]])
    metrics = {}
    for split_name, mask in splits.items():
        probs = model.predict_proba(X.loc[mask])[:, 1]
        metrics[split_name] = {
            "rows": int(mask.sum()), "positive_fraction": float(y[mask].mean()),
            "average_precision": float(average_precision_score(y[mask], probs)),
            "roc_auc": float(roc_auc_score(y[mask], probs)),
            "brier_score": float(brier_score_loss(y[mask], probs)),
        }

    rng = np.random.default_rng(20261130)
    val_ids = np.flatnonzero(splits["validation_2025"])
    val_ids = rng.choice(val_ids, min(sample, len(val_ids)), replace=False)
    Xv, yv = X.iloc[val_ids].copy(), y[val_ids]
    baseline_ap = average_precision_score(yv, model.predict_proba(Xv)[:, 1])
    importance = {}
    for col in FEATURES:
        drops = []
        for _ in range(n_repeats):
            shuffled = Xv.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            shuffled_ap = average_precision_score(yv, model.predict_proba(shuffled)[:, 1])
            drops.append(float(baseline_ap - shuffled_ap))
        importance[col] = {"mean_ap_drop": float(np.mean(drops)), "repeats": drops}

    summary = {
        "purpose": "Predict observed pit stop within next 3 laps; not optimal strategy quality",
        "dataset": str(source.relative_to(ROOT)),
        "method": "HistGradientBoostingClassifier; chronological race-separated split; 2025 held-out permutation importance, AP metric",
        "features": FEATURES,
        "sample_size_2025_for_permutation": len(val_ids),
        "baseline_average_precision_on_importance_sample": float(baseline_ap),
        "metrics": metrics,
        "importance": importance,
        "important_limitations": [
            "Rain and safety car are rare: their global AP importance underrepresents large scenario-specific effects.",
            "Feature importance is associative: it does not measure causal benefits or optimal decisions.",
            "Future pit events are constructed only within each driver/race and do not enter input features.",
            "This is a pit-timing proxy; tyre choice and finishing position were not directly evaluated.",
        ],
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {output}")
    for c, stats in sorted(importance.items(), key=lambda kv: -kv[1]["mean_ap_drop"]):
        print(f'{c:18s}: AP decrease {stats["mean_ap_drop"]:.4f}')
    for s, m in metrics.items():
        print(f'{s}: n={m["rows"]}, AP={m["average_precision"]:.4f}, AUC={m["roc_auc"]:.4f}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/f1_race_states_combined_2021_2026.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "documentation/cbr_feature_importance.json")
    args = parser.parse_args()
    analyze(args.data, args.out)
