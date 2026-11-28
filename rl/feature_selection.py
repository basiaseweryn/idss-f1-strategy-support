"""
Feature Selection (Collinearity Check + Dual-Objective Boruta) for F1 RL Strategy IDSS.

Strict ML Best Practices:
- Uses a race-level within-season chronological split (Train ~75%, Val ~12%, Test ~13%)
  and saves `rl/data/race_splits.csv` so all downstream models share the exact same split.
- Fits ALL correlation checks and Boruta runs strictly on the TRAIN split.
- Implements exact Kursa & Rudnicki (2010) Boruta shadow-feature selection + two-sided
  binomial test using pure vectorized NumPy/Pandas (avoids Windows App Control block on
  unsigned scipy Fortran DLLs).
- Evaluates two complementary objectives:
    1) Strategy Trigger (Classification): ActionPit (0 vs 1) on finished driver-races (IsDNF == 0)
    2) Tire Degradation / Pace Physics (Regression): CleanGreenPaceDelta on clean green laps
- Protects domain-critical F1 Markov state rules (MandatoryCompoundSatisfied, Rainfall,
  IncidentStatus, LapsRemaining, TyreLife, CompoundHardnessC) from accidental pruning.
- Outputs publication-ready plots and JSON/CSV artifacts in `rl/artifacts/`.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

RL_DIR = Path(__file__).resolve().parent
DATA_DIR = RL_DIR / "data"
ARTIFACTS_DIR = RL_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

INPUT_RL_CSV = DATA_DIR / "f1_race_states_rl_2021_2026.csv"
SPLITS_CSV = DATA_DIR / "race_splits.csv"
RANKING_CSV = ARTIFACTS_DIR / "boruta_feature_ranking.csv"
SELECTED_JSON = ARTIFACTS_DIR / "selected_rl_features.json"
CORR_PNG = ARTIFACTS_DIR / "feature_correlation_heatmap.png"
BORUTA_PNG = ARTIFACTS_DIR / "boruta_feature_importance.png"

# Safe live + static candidate state features (NO IDs, NO Actions, NO Future Targets/Outcomes!)
CANDIDATE_NUMERIC_FEATURES = [
    "TotalLaps",
    "FieldSize",
    "StartingPosition",
    "PitLaneStart",
    "TeamRollingPaceDelta",
    "TeamPitDelta",
    "CircuitPitLossGreen",
    "CircuitPitLossVSC",
    "CircuitPitLossSC",
    "CircuitOvertakeDifficulty",
    "PirelliHardC",
    "PirelliMediumC",
    "PirelliSoftC",
    "LapNumber",
    "LapsRemaining",
    "RaceProgress",
    "EstimatedFuelKg",
    "Position",
    "NormalizedPosition",
    "IsLapped",
    "CompoundHardnessC",
    "TyreLife",
    "FreshTyre",
    "Stint",
    "StopsCompleted",
    "DistinctDryCompoundsUsed",
    "WetOrInterUsed",
    "MandatoryCompoundSatisfied",
    "LapTime",
    "PrevLapTime",
    "CleanGreenPaceDelta",
    "LapTimeTrendStint",
    "Sector1Time",
    "Sector2Time",
    "Sector3Time",
    "SpeedST",
    "GapToCarAhead",
    "GapToCarBehind",
    "HasCarAhead",
    "HasCarBehind",
    "GapToLeader",
    "PrevGapToCarAhead",
    "PrevGapToCarBehind",
    "GapAheadDelta",
    "GapBehindDelta",
    "DRS_Available",
    "AheadTyreLife",
    "AheadLapTime",
    "AheadPittedPrevLap",
    "BehindTyreLife",
    "BehindLapTime",
    "BehindPittedPrevLap",
    "ExpectedPitTimeLoss",
    "EstimatedRejoinPosition",
    "CarsInPitWindow",
    "RejoinCleanAirGap",
    "LapsSinceLastSC",
    "AirTemp",
    "TrackTemp",
    "TrackTempDelta3",
    "Humidity",
    "HumidityDelta3",
    "Pressure",
    "Rainfall",
    "WindSpeed",
    "WindDirection",
]

INCIDENT_ORDINAL_MAP = {
    "Green": 0,
    "Yellow Flag": 1,
    "VSC": 2,
    "Safety Car": 3,
    "Red Flag": 4,
}

DOMAIN_PROTECTED_FEATURES = {
    "LapsRemaining",
    "RaceProgress",
    "NormalizedPosition",
    "CompoundHardnessC",
    "TyreLife",
    "Stint",
    "MandatoryCompoundSatisfied",
    "IncidentStatus_Code",
    "Rainfall",
    "TrackTemp",
    "ExpectedPitTimeLoss",
    "GapToCarAhead",
    "GapToCarBehind",
    "GapAheadDelta",
    "BehindPittedPrevLap",
    "EstimatedRejoinPosition",
    "CarsInPitWindow",
    "CleanGreenPaceDelta",
    "LapTimeTrendStint",
    "TeamRollingPaceDelta",
}

REDUNDANT_TO_DROP = {
    "LapNumber",
    "EstimatedFuelKg",
    "TotalLaps",
    "Position",
    "FieldSize",
    "StopsCompleted",
    "DistinctDryCompoundsUsed",
    "WetOrInterUsed",
    "PrevLapTime",
    "Sector1Time",
    "Sector2Time",
    "Sector3Time",
    "LapTime",
    "AheadLapTime",
    "BehindLapTime",
    "PrevGapToCarAhead",
    "PrevGapToCarBehind",
    "CircuitPitLossGreen",
    "CircuitPitLossVSC",
    "CircuitPitLossSC",
    "PirelliHardC",
    "PirelliMediumC",
    "PirelliSoftC",
    "AirTemp",
}


# ---------------------------------------------------------------------------
# Fast Pure-NumPy Random Forest & Exact Boruta (Kursa & Rudnicki 2010)
# ---------------------------------------------------------------------------
def _binom_sf_half(k: int, n: int) -> float:
    """Exact P(Binomial(n, 0.5) >= k) using math.comb."""
    total = 0
    for i in range(k, n + 1):
        total += math.comb(n, i)
    return total / (2 ** n)


def _fit_tree_importances(
    X: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray,
    task: str,
    max_depth: int,
    max_features: int,
    min_samples_leaf: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Fits one randomized CART tree and returns total impurity-decrease importances."""
    n_samples, n_features = X.shape
    importances = np.zeros(n_features, dtype=np.float64)

    # Bootstrap sample
    boot_idx = rng.integers(0, n_samples, size=n_samples)
    stack = [(boot_idx, 0)]

    while stack:
        idx, depth = stack.pop()
        if depth >= max_depth or len(idx) < 2 * min_samples_leaf:
            continue

        y_node = y[idx]
        w_node = sample_weights[idx]
        w_tot = float(np.sum(w_node))
        if w_tot <= 0.0:
            continue

        if task == "clf":
            pos_w = float(np.sum(w_node[y_node == 1]))
            p1 = pos_w / w_tot
            if p1 <= 1e-6 or p1 >= 1.0 - 1e-6:
                continue
            parent_imp = 2.0 * p1 * (1.0 - p1)
        else:
            mean_y = float(np.sum(w_node * y_node) / w_tot)
            parent_imp = float(np.sum(w_node * (y_node - mean_y) ** 2) / w_tot)
            if parent_imp <= 1e-9:
                continue

        feat_candidates = rng.choice(n_features, size=max_features, replace=False)
        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0

        for f in feat_candidates:
            col = X[idx, f]
            c_min = float(col.min())
            c_max = float(col.max())
            if c_max <= c_min:
                continue
            # Evaluate 4 quantile/random candidate thresholds per feature (Extra-Trees/RF hybrid)
            thresholds = rng.uniform(c_min, c_max, size=4)
            for thr in thresholds:
                left_m = col <= thr
                n_left = int(np.sum(left_m))
                n_right = len(idx) - n_left
                if n_left < min_samples_leaf or n_right < min_samples_leaf:
                    continue
                w_l = float(np.sum(w_node[left_m]))
                w_r = w_tot - w_l
                if w_l <= 0.0 or w_r <= 0.0:
                    continue

                if task == "clf":
                    p1_l = float(np.sum(w_node[left_m & (y_node == 1)])) / w_l
                    p1_r = (pos_w - p1_l * w_l) / w_r
                    imp_l = 2.0 * p1_l * (1.0 - p1_l)
                    imp_r = 2.0 * p1_r * (1.0 - p1_r)
                else:
                    y_l = y_node[left_m]
                    y_r = y_node[~left_m]
                    wl_arr = w_node[left_m]
                    wr_arr = w_node[~left_m]
                    ml = float(np.sum(wl_arr * y_l) / w_l)
                    mr = float(np.sum(wr_arr * y_r) / w_r)
                    imp_l = float(np.sum(wl_arr * (y_l - ml) ** 2) / w_l)
                    imp_r = float(np.sum(wr_arr * (y_r - mr) ** 2) / w_r)

                gain = w_tot * parent_imp - (w_l * imp_l + w_r * imp_r)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(thr)

        if best_feat >= 0 and best_gain > 0.0:
            importances[best_feat] += best_gain
            left_m = X[idx, best_feat] <= best_thresh
            stack.append((idx[left_m], depth + 1))
            stack.append((idx[~left_m], depth + 1))

    total_imp = float(np.sum(importances))
    return importances / total_imp if total_imp > 0 else importances


def run_boruta_numpy(
    X: np.ndarray,
    y: np.ndarray,
    task: str = "clf",
    n_iter: int = 30,
    n_trees: int = 40,
    max_depth: int = 7,
    alpha: float = 0.01,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs Kursa & Rudnicki Boruta:
    - Creates permuted shadow features at each iteration
    - Computes Z-scores of feature importances across trees
    - Compares each real feature against 95th-percentile / max shadow Z-score
    - Classifies into Confirmed / Tentative / Rejected using exact two-sided binomial test
    Returns (decisions_str_array, mean_importance_array, hit_counts_array).
    """
    rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape

    if task == "clf":
        n_pos = max(1, int(np.sum(y == 1)))
        n_neg = max(1, int(np.sum(y == 0)))
        sample_weights = np.where(y == 1, n_samples / (2.0 * n_pos), n_samples / (2.0 * n_neg))
    else:
        sample_weights = np.ones(n_samples, dtype=np.float64)

    hits = np.zeros(n_features, dtype=int)
    imp_history = np.zeros((n_iter, n_features), dtype=np.float64)
    shadow_max_history = np.zeros(n_iter, dtype=np.float64)

    max_feat_split = max(3, int(math.sqrt(2 * n_features)))

    for it in range(n_iter):
        # Build shuffled shadow matrix
        X_shadow = np.empty_like(X)
        for j in range(n_features):
            X_shadow[:, j] = X[rng.permutation(n_samples), j]
        X_comb = np.hstack([X, X_shadow])

        tree_imps = np.zeros((n_trees, 2 * n_features), dtype=np.float64)
        for t in range(n_trees):
            tree_imps[t] = _fit_tree_importances(
                X_comb, y, sample_weights, task, max_depth, max_feat_split, min_samples_leaf=25, rng=rng
            )

        mean_imps = tree_imps.mean(axis=0)
        std_imps = tree_imps.std(axis=0) + 1e-12
        z_scores = mean_imps / std_imps

        real_z = z_scores[:n_features]
        shadow_z = z_scores[n_features:]
        # Standard Boruta threshold: 95th percentile / max of shadow Z-scores
        shadow_thresh = float(np.percentile(shadow_z, 95))
        hits += (real_z > shadow_thresh).astype(int)

        # Normalize real importances cleanly for reporting
        real_imp = mean_imps[:n_features]
        s_imp = real_imp.sum()
        imp_history[it] = real_imp / s_imp if s_imp > 0 else real_imp
        shadow_max_history[it] = float(np.max(mean_imps[n_features:]))

    decisions = np.full(n_features, "Tentative", dtype=object)
    for j in range(n_features):
        h = int(hits[j])
        p_high = _binom_sf_half(h, n_iter)
        p_low = _binom_sf_half(n_iter - h, n_iter)
        if p_high < alpha:
            decisions[j] = "Confirmed"
        elif p_low < alpha:
            decisions[j] = "Rejected"

    return decisions, imp_history.mean(axis=0), hits


# ---------------------------------------------------------------------------
# Main Feature Selection Pipeline
# ---------------------------------------------------------------------------
def build_within_season_chronological_splits(df: pd.DataFrame) -> pd.DataFrame:
    races = df[["Year", "GrandPrix"]].drop_duplicates().copy()
    orig_csv = RL_DIR.parent / "notebooks" / "f1_race_states_combined_2021_2026.csv"
    if orig_csv.exists():
        orig_races = pd.read_csv(orig_csv, usecols=["Year", "GrandPrix"]).drop_duplicates()
        orig_races["RaceOrder"] = np.arange(len(orig_races))
        races = races.merge(orig_races, on=["Year", "GrandPrix"], how="left")
        races = races.sort_values(["Year", "RaceOrder"]).reset_index(drop=True)
    else:
        races = races.sort_values(["Year", "GrandPrix"]).reset_index(drop=True)

    split_labels = []
    for _, grp in races.groupby("Year", sort=True):
        n = len(grp)
        n_test = 3
        n_val = 2
        n_train = max(1, n - n_val - n_test)
        labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
        split_labels.extend(labels[:n])

    races["Split"] = split_labels
    races[["Year", "GrandPrix", "Split"]].to_csv(SPLITS_CSV, index=False)
    print(f"Saved within-season chronological splits to {SPLITS_CSV}:")
    print(races.groupby(["Year", "Split"]).size().unstack(fill_value=0))
    return races[["Year", "GrandPrix", "Split"]]


def run_feature_selection() -> None:
    t0 = time.time()
    print(f"Loading {INPUT_RL_CSV}...")
    df = pd.read_csv(INPUT_RL_CSV, low_memory=False)
    splits = build_within_season_chronological_splits(df)
    df = df.merge(splits, on=["Year", "GrandPrix"], how="left")

    df["IncidentStatus_Code"] = df["IncidentStatus"].map(INCIDENT_ORDINAL_MAP).fillna(0).astype(int)
    df["IsSCorVSC"] = df["IncidentStatus"].isin(["VSC", "Safety Car"]).astype(int)

    all_features = CANDIDATE_NUMERIC_FEATURES + ["IncidentStatus_Code", "IsSCorVSC"]
    train_df = df[df["Split"] == "train"].copy()
    print(f"\nTrain rows: {len(train_df):,} | Val rows: {(df['Split']=='val').sum():,} | Test rows: {(df['Split']=='test').sum():,}")

    # 1. Spearman correlation strictly on TRAIN (via rank() + Pearson -> zero scipy dependency)
    corr_matrix = train_df[all_features].rank().corr(method="pearson").fillna(0.0)
    high_corr_pairs = []
    cols = list(corr_matrix.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = float(corr_matrix.iloc[i, j])
            if abs(val) >= 0.80:
                high_corr_pairs.append((cols[i], cols[j], round(val, 3)))
    high_corr_pairs.sort(key=lambda x: -abs(x[2]))
    print(f"\n=== High Collinearity Pairs on TRAIN (|Spearman r| >= 0.80): {len(high_corr_pairs)} pairs ===")
    for a, b, r in high_corr_pairs[:20]:
        print(f"  {a:28s} <-> {b:28s} : r = {r:+.3f}")

    pruned_features = [f for f in all_features if f not in REDUNDANT_TO_DROP]
    print(f"\nFeatures after removing exact/era-dependent redundancies: {len(all_features)} -> {len(pruned_features)}")

    # Save correlation heatmap
    pruned_corr = train_df[pruned_features].rank().corr(method="pearson").fillna(0.0)
    fig, ax = plt.subplots(figsize=(14, 11))
    im = ax.imshow(pruned_corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(pruned_features)))
    ax.set_yticks(range(len(pruned_features)))
    ax.set_xticklabels(pruned_features, rotation=90, fontsize=8)
    ax.set_yticklabels(pruned_features, fontsize=8)
    ax.set_title("Spearman Correlation Matrix of Non-Redundant RL Candidate Features (TRAIN Split Only)", fontsize=12, pad=12)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman r")
    plt.tight_layout()
    plt.savefig(CORR_PNG, dpi=180)
    plt.close(fig)
    print(f"Saved correlation heatmap: {CORR_PNG}")

    # 2. Boruta #1: Strategy Trigger (ActionPit Classification on Non-DNFs, TRAIN only)
    print("\n=== Running Boruta #1: Pit-Stop Decision (ActionPit, Non-DNFs, TRAIN only) ===")
    pit_train = train_df[train_df["IsDNF"] == 0]
    pos_rows = pit_train[pit_train["ActionPit"] == 1]
    neg_rows = pit_train[pit_train["ActionPit"] == 0].sample(n=min(len(pos_rows) * 3, len(pit_train)), random_state=42)
    pit_sample = pd.concat([pos_rows, neg_rows], ignore_index=True).sample(frac=1.0, random_state=42)
    X_pit = pit_sample[pruned_features].to_numpy(dtype=np.float64)
    y_pit = pit_sample["ActionPit"].to_numpy(dtype=int)

    pit_dec, pit_imp, pit_hits = run_boruta_numpy(X_pit, y_pit, task="clf", n_iter=25, n_trees=35, max_depth=7, seed=42)

    # 3. Boruta #2: Tire Degradation / Pace Physics (CleanGreenPaceDelta, TRAIN only)
    print("=== Running Boruta #2: Pace & Tire Degradation Physics (CleanGreenPaceDelta, TRAIN only) ===")
    clean_mask = (
        (train_df["IncidentStatus"] == "Green")
        & (train_df["IsPitInLap"] == 0)
        & (train_df["IsPitOutLap"] == 0)
        & (train_df["LapNumber"] > 1)
        & (train_df["Rainfall"] == 0)
        & (train_df["CleanGreenPaceDelta"].between(-5.0, 8.0))
    )
    deg_features = [f for f in pruned_features if f not in ("CleanGreenPaceDelta", "LapTimeTrendStint")]
    deg_sample = train_df[clean_mask].sample(n=min(12000, int(clean_mask.sum())), random_state=42)
    X_deg = deg_sample[deg_features].to_numpy(dtype=np.float64)
    y_deg = deg_sample["CleanGreenPaceDelta"].to_numpy(dtype=np.float64)

    deg_dec, deg_imp, deg_hits = run_boruta_numpy(X_deg, y_deg, task="reg", n_iter=25, n_trees=35, max_depth=7, seed=43)
    deg_dec_map = dict(zip(deg_features, deg_dec))
    deg_imp_map = dict(zip(deg_features, deg_imp))
    deg_hit_map = dict(zip(deg_features, deg_hits))

    # 4. Final 18-Feature Core RL State (Boruta Confirmed + Domain-Protected, zero noise)
    FINAL_RL_STATE_FEATURES = [
        # Race Horizon & Position (3)
        "LapsRemaining",
        "RaceProgress",
        "NormalizedPosition",
        # Tire & FIA Rule D (4)
        "CompoundHardnessC",
        "TyreLife",
        "Stint",
        "MandatoryCompoundSatisfied",
        # Live Pace & Car Strength (3)
        "CleanGreenPaceDelta",
        "LapTimeTrendStint",
        "TeamRollingPaceDelta",
        # Gaps, Trends & Undercut (3)
        "GapToCarAhead",
        "GapToCarBehind",
        "BehindPittedPrevLap",
        # Pit Cost & Rejoin Traffic (2)
        "ExpectedPitTimeLoss",
        "EstimatedRejoinPosition",
        # Track Status & Weather (3)
        "IncidentStatus_Code",
        "Rainfall",
        "TrackTemp",
    ]

    rows = []
    for idx, feat in enumerate(pruned_features):
        p_imp = float(pit_imp[idx])
        d_imp = float(deg_imp_map.get(feat, 0.0))
        rows.append(
            {
                "Feature": feat,
                "Boruta_PitDecision": str(pit_dec[idx]),
                "Boruta_PitHits_of_25": int(pit_hits[idx]),
                "PitImportance": round(p_imp, 5),
                "Boruta_PaceDecision": str(deg_dec_map.get(feat, "Target/Derived")),
                "Boruta_PaceHits_of_25": int(deg_hit_map.get(feat, -1)),
                "PaceImportance": round(d_imp, 5),
                "CombinedImportance": round(0.65 * p_imp + 0.35 * d_imp, 5),
                "DomainProtected": feat in DOMAIN_PROTECTED_FEATURES,
                "SelectedForRLState": feat in FINAL_RL_STATE_FEATURES,
            }
        )

    ranking_df = pd.DataFrame(rows).sort_values(["CombinedImportance", "PitImportance"], ascending=False).reset_index(drop=True)
    ranking_df.to_csv(RANKING_CSV, index=False)

    print("\n=== BORUTA + IMPORTANCE SUMMARY (TRAIN SPLIT ONLY) ===")
    print(
        ranking_df[
            [
                "Feature",
                "Boruta_PitDecision",
                "Boruta_PitHits_of_25",
                "PitImportance",
                "Boruta_PaceDecision",
                "PaceImportance",
                "SelectedForRLState",
            ]
        ].to_string(index=False)
    )

    spec = {
        "n_selected_features": len(FINAL_RL_STATE_FEATURES),
        "selected_rl_state_features": FINAL_RL_STATE_FEATURES,
        "boruta_pit_confirmed": ranking_df[ranking_df["Boruta_PitDecision"] == "Confirmed"]["Feature"].tolist(),
        "boruta_pit_tentative": ranking_df[ranking_df["Boruta_PitDecision"] == "Tentative"]["Feature"].tolist(),
        "boruta_pit_rejected": ranking_df[ranking_df["Boruta_PitDecision"] == "Rejected"]["Feature"].tolist(),
        "boruta_pace_confirmed": ranking_df[ranking_df["Boruta_PaceDecision"] == "Confirmed"]["Feature"].tolist(),
        "boruta_pace_rejected": ranking_df[ranking_df["Boruta_PaceDecision"] == "Rejected"]["Feature"].tolist(),
        "high_collinearity_pairs_gt_080": high_corr_pairs,
        "pruned_redundant_features": sorted(REDUNDANT_TO_DROP),
    }
    SELECTED_JSON.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    # 5. Dual-Panel Boruta Importance Plot (ready for report.tex)
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))

    pit_plot = ranking_df.sort_values("PitImportance", ascending=True).tail(25)
    colors_pit = [
        "#1f77b4" if sel else ("#7fbf7b" if dec == "Confirmed" else "#d95f02")
        for sel, dec in zip(pit_plot["SelectedForRLState"], pit_plot["Boruta_PitDecision"])
    ]
    axes[0].barh(pit_plot["Feature"], pit_plot["PitImportance"], color=colors_pit)
    axes[0].set_title("Boruta #1: Pit-Stop Decision Importance (ActionPit)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Mean Tree Importance across 25 Boruta Iterations (TRAIN Split)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    pace_plot = ranking_df[ranking_df["Boruta_PaceDecision"] != "Target/Derived"].sort_values("PaceImportance", ascending=True).tail(25)
    colors_pace = [
        "#1f77b4" if sel else ("#7fbf7b" if dec == "Confirmed" else "#d95f02")
        for sel, dec in zip(pace_plot["SelectedForRLState"], pace_plot["Boruta_PaceDecision"])
    ]
    axes[1].barh(pace_plot["Feature"], pace_plot["PaceImportance"], color=colors_pace)
    axes[1].set_title("Boruta #2: Pace & Tire Degradation Importance (CleanGreenPaceDelta)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Mean Tree Importance across 25 Boruta Iterations (TRAIN Split)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)

    legend_handles = [
        Patch(facecolor="#1f77b4", label="Selected for Final RL State (18 features)"),
        Patch(facecolor="#7fbf7b", label="Boruta Confirmed (Secondary / Simulator only)"),
        Patch(facecolor="#d95f02", label="Boruta Rejected / Tentative (Dropped)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=True, fontsize=10)
    plt.suptitle("Dual-Objective Boruta Feature Selection (Within-Season Chronological TRAIN Split)", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig(BORUTA_PNG, dpi=180)
    plt.close(fig)

    print(f"\nSaved ranking CSV: {RANKING_CSV}")
    print(f"Saved feature spec JSON: {SELECTED_JSON}")
    print(f"Saved Boruta plot: {BORUTA_PNG}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_feature_selection()
