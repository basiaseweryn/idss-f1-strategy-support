"""Reproducible, year-held-out backtest of the current dashboard CBR retrieval.

Usage (from repository root):
    python scripts/evaluate_cbr_retrieval.py

This measures agreement with historically OBSERVED near-term pit behaviour;
it does not measure optimal strategy, race position gain, or causal benefit.

All retrieval calls use utils.cbr.retrieve_similar_cases, with training-only
numerical bounds and the same feature-weight logic as app/pages/cbr_approach.py.
This script deliberately leaves the production CBR implementation unchanged.
The script does not modify production retrieval/scoring code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.cbr import retrieve_similar_cases
from utils.cbr_settings import DEFAULT_WEIGHTS, effective_weights

OLD_WEIGHTS = {
    "GrandPrix": 1.0, "RaceProgress": 2.5, "Compound": 2.0,
    "TyreLife": 2.0, "IncidentStatus": 3.0, "Rainfall": 3.0,
    "Position": 0.5, "GapToCarAhead": 1.0, "TrackTemp": 1.5,
}
UNIFORM_WEIGHTS = {feature: 1.0 for feature in DEFAULT_WEIGHTS}
FEATURES = ["RaceProgress", "TyreLife", "TrackTemp", "Position", "GapToCarAhead"]
ID_COLS = ["Year", "GrandPrix", "Driver", "LapNumber"]


def prepare_cases(path: Path) -> pd.DataFrame:
    """Fast, equivalent race progress/completed-race preparation, no rendering timelines."""
    df = pd.read_csv(path, low_memory=False)
    df = df.sort_values(ID_COLS, kind="mergesort").reset_index(drop=True)
    grp = df.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    race_grp = df.groupby(["Year", "GrandPrix"], sort=False)
    df["TotalLaps"] = race_grp["LapNumber"].transform("max")
    df["RaceProgress"] = df["LapNumber"] / df["TotalLaps"]
    df["CompletedRace"] = grp["LapNumber"].transform("max") >= (df["TotalLaps"] - 2)

    # The outcome of a live query at lap L is whether the driver PIT on L+1,L+2,L+3.
    # Group operations prevent using another driver's/race's pit event as the label.
    future_pits = pd.Series(False, index=df.index)
    future_lap_3 = grp["LapNumber"].shift(-3)
    for lead in (1, 2, 3):
        next_lap = grp["LapNumber"].shift(-lead)
        # Only count events actually 1--3 laps ahead in the same driver/race.
        future_pits |= (
            grp["PittedThisLap"].shift(-lead).eq(True)
            & next_lap.sub(df["LapNumber"]).between(1, 3)
        )
    df["NextPit3"] = future_pits.astype(int)
    # The ground-truth horizon must exist and be consecutive for evaluation queries.
    df["HorizonComplete"] = future_lap_3.eq(df["LapNumber"] + 3)
    return df


def choose_queries(df: pd.DataFrame, year: int, n_per_race: int, seed: int) -> pd.DataFrame:
    """Sample an equal number of genuinely observed race states in every event."""
    usable = df.loc[
        (df["Year"] == year)
        & df["CompletedRace"]
        & df["HorizonComplete"]
        & ~df["PittedThisLap"]
        & df["TyreLife"].notna()
        & df["Position"].notna()
        & df["TrackTemp"].notna()
        & df["Compound"].isin(["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"])
        & (df["GapToCarAhead"].notna() | df["Position"].eq(1))
    ].copy()
    sampled = []
    for i, (gp, grp) in enumerate(usable.groupby("GrandPrix", sort=True)):
        sampled.append(grp.sample(n=min(len(grp), n_per_race), random_state=seed + i))
    if not sampled:
        raise ValueError(f"No usable evaluation cases for year {year}")
    return pd.concat(sampled, ignore_index=True).sort_values(["GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)


def query_from_state(row: pd.Series) -> dict:
    """Match fields passed by app/pages/cbr_approach.py (not future variables)."""
    return {
        "GrandPrix": row["GrandPrix"],
        "RaceProgress": float(row["RaceProgress"]),
        "Compound": row["Compound"],
        "TyreLife": float(row["TyreLife"]),
        "IncidentStatus": row["IncidentStatus"],
        "Rainfall": int(row["Rainfall"]),
        "Position": float(row["Position"]),
        "GapToCarAhead": float(row["GapToCarAhead"]) if pd.notna(row["GapToCarAhead"]) else 0.0,
        "TrackTemp": float(row["TrackTemp"]),
    }


def score_queries(train: pd.DataFrame, queries: pd.DataFrame, weights: dict, k: int = 5) -> pd.DataFrame:
    """Return query-level matched-case pit frequency, using the shipped scorer."""
    if train.empty or queries.empty:
        raise ValueError("Training data and query sample must be nonempty")
    if int(train["Year"].max()) >= int(queries["Year"].min()):
        raise ValueError("Training reference states must precede every query year")
    train = train.loc[train["CompletedRace"]].copy()
    bounds = {}
    for col in FEATURES:
        arr = pd.to_numeric(train[col], errors="coerce")
        low, high = float(arr.min()), float(arr.max())
        bounds[col] = (low, high if high > low else low + 1.0)

    records = []
    for _, row in queries.iterrows():
        query = query_from_state(row)
        # Keep dashboard's special P1 handling. If P1 has no car ahead,
        # its ahead-gap weight is disabled rather than imputing a fake gap.
        adjusted_weights = effective_weights(query, weights)
        top = retrieve_similar_cases(train, query, adjusted_weights, bounds, k=k)
        if top.empty:
            raise RuntimeError("No similar historical cases returned for a valid query")
        if top["Similarity"].isna().any():
            raise RuntimeError("CBR produced NaN similarity scores")
        if top["Year"].max() >= row["Year"]:
            raise AssertionError("Historical test leakage: future or same-year match")
        records.append({
            "Year": int(row["Year"]),
            "GrandPrix": str(row["GrandPrix"]),
            "Driver": str(row["Driver"]),
            "LapNumber": int(row["LapNumber"]),
            "IncidentStatus": str(row["IncidentStatus"]),
            "Rainfall": int(row["Rainfall"]),
            "label": int(row["NextPit3"]),
            # Unweighted mean intentionally used: CBR's similarity scores are
            # not calibrated probabilities and should not be treated as such.
            "retrieved_pit_fraction": float(top["NextPit3"].mean()),
            "top1_pit": int(top.iloc[0]["NextPit3"]),
            "top1_similarity_pct": float(top.iloc[0]["Similarity"]),
            "n_cases": int(len(top)),
        })
    return pd.DataFrame.from_records(records)


def metric_summary(rows: pd.DataFrame) -> dict:
    label = rows["label"].to_numpy(dtype=int)
    p = rows["retrieved_pit_fraction"].to_numpy(dtype=float)
    ap = float(average_precision_score(label, p)) if len(np.unique(label)) > 1 else None
    auc = float(roc_auc_score(label, p)) if len(np.unique(label)) > 1 else None
    return {
        "n_queries": int(len(rows)),
        "n_races": int(rows["GrandPrix"].nunique()),
        "positive_queries": int(label.sum()),
        "positive_fraction": round(float(label.mean()), 5),
        "always_no_pit_accuracy": round(float((label == 0).mean()), 5),
        "prevalence_baseline_ap": round(float(label.mean()), 5),
        "average_precision": None if ap is None else round(ap, 5),
        "roc_auc": None if auc is None else round(auc, 5),
        "brier_score": round(float(brier_score_loss(label, p)), 5),
        "top1_label_agreement": round(float((rows["top1_pit"] == label).mean()), 5),
        "mean_top1_similarity_pct": round(float(rows["top1_similarity_pct"].mean()), 3),
        "mean_cases": round(float(rows["n_cases"].mean()), 2),
    }


def race_bootstrap_diff(a: pd.DataFrame, b: pd.DataFrame, seed: int = 2026, reps: int = 1000) -> dict:
    """95% interval for paired Brier(DEFAULT)-Brier(BASELINE) by race cluster."""
    if len(a) != len(b) or not a[["Year", "GrandPrix", "Driver", "LapNumber"]].equals(b[["Year", "GrandPrix", "Driver", "LapNumber"]]):
        raise ValueError("Compare identical query samples in the same order")
    sq_a = (a["label"].to_numpy() - a["retrieved_pit_fraction"].to_numpy()) ** 2
    sq_b = (b["label"].to_numpy() - b["retrieved_pit_fraction"].to_numpy()) ** 2
    diff = sq_a - sq_b
    groups = a["GrandPrix"].unique()
    locs = [np.flatnonzero(a["GrandPrix"].to_numpy() == gp) for gp in groups]
    rng = np.random.default_rng(seed)
    boot = np.empty(reps, dtype=float)
    for i in range(reps):
        selected = rng.integers(0, len(groups), len(groups))
        loc = np.concatenate([locs[s] for s in selected])
        boot[i] = diff[loc].mean()
    return {
        "default_minus_baseline_brier": round(float(diff.mean()), 5),
        "95pct_race_bootstrap_interval": [round(float(v), 5) for v in np.quantile(boot, [0.025, 0.975])],
    }


def run(csv_path: Path, output_path: Path, n_per_race: int = 12, seed: int = 193) -> dict:
    df = prepare_cases(csv_path)
    result = {
        "method": "Race-separated chronological backtest of the actual CBR retrieval function; k=5; target: historical pit in next three laps (not optimality).",
        "dataset": str(csv_path.relative_to(ROOT)) if csv_path.is_relative_to(ROOT) else str(csv_path),
        "weights": {"default": DEFAULT_WEIGHTS, "old": OLD_WEIGHTS, "uniform": UNIFORM_WEIGHTS},
        "sample_per_grand_prix": n_per_race,
        "k_similar_cases": 5,
        "random_seed": seed,
        "splits": {},
        "limitations": [
            "Pit-timing label reflects historical team behaviour, not optimal strategy or final position improvement.",
            "Predicted fraction is a descriptive neighbour vote, not a calibrated pit probability.",
            "Equal queries per GP; may not represent the race-state distribution. Non-pit current states and 3-lap-complete horizons only.",
            "2025 weights were informed by a separate feature-importance study; treat 2025 as exploratory validation and 2026 as out-of-time evaluation.",
            "Returned historical cases are restricted to finishers under the current production scorer.",
            "Current production scorer ignores GapToCarBehind and fills missing historical GapToCarAhead with the query value.",
            "Similarity is a retrieval heuristic, not a success rate or an estimated win probability.",
            "CompletedRace is a proxy (within two laps of event maximum), not an official classified-finisher flag.",
            "A label of 0 at the end of a historical completed race may simply mean there were no more pit opportunities.",
        ],
    }
    for year in (2025, 2026):
        # 2025 is held out from <=2024; 2026 is held out from <=2025.
        train = df[df["Year"] < year].copy()
        queries = choose_queries(df, year, n_per_race, seed)
        print(f"Year {year}: {len(queries)} queries, {train['CompletedRace'].sum()} reference cases; positives {int(queries.NextPit3.sum())}", flush=True)
        scores = {}
        for name, weights in (("default", DEFAULT_WEIGHTS), ("old", OLD_WEIGHTS), ("uniform", UNIFORM_WEIGHTS)):
            scores[name] = score_queries(train, queries, weights)
            print(f"  {name}: {metric_summary(scores[name])}", flush=True)
        bucket = {
            "n_reference_states": int(train["CompletedRace"].sum()),
            "n_reference_seasons": int(train["Year"].nunique()),
            "reference_years": sorted(int(x) for x in train["Year"].unique()),
            "groups": {name: metric_summary(scores[name]) for name in scores},
            "paired_default_vs_uniform": race_bootstrap_diff(scores["default"], scores["uniform"]),
            "paired_default_vs_old": race_bootstrap_diff(scores["default"], scores["old"]),
            "constant_prevalence_baseline": {
                "p_from_reference_cases": round(float(train.loc[train["CompletedRace"], "NextPit3"].mean()), 5),
                "brier_score": round(float(brier_score_loss(
                    queries["NextPit3"].to_numpy(dtype=int),
                    np.full(len(queries), train.loc[train["CompletedRace"], "NextPit3"].mean())
                )), 5),
            },
            "scenario_counts": {
                "non_green": int((queries["IncidentStatus"].str.lower() != "green").sum()),
                "rain": int(queries["Rainfall"].sum()),
            },
        }
        # Scenario results are descriptive (small n); report query and positives.
        for name, mask in (
            ("non_green", scores["default"]["IncidentStatus"].str.lower() != "green"),
            ("rain", scores["default"]["Rainfall"] == 1),
        ):
            if mask.any():
                bucket[f"{name}_default"] = metric_summary(scores["default"][mask])
        result["splits"][str(year)] = bucket

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved {output_path}", flush=True)
    return result


def plot_ap_comparison(results: dict, image_path: Path) -> bool:
    """Optionally reproduce the report figure (requires matplotlib)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: JSON results saved, PNG plot skipped.")
        return False

    years = ["2025", "2026"]
    groups = [("default", "Proposed defaults"),
              ("old", "Previous defaults"),
              ("uniform", "Uniform weights")]
    centers = np.arange(len(years))
    width = 0.23
    fig, ax = plt.subplots(figsize=(8.0, 4.7))
    for i, (key, label) in enumerate(groups):
        vals = [results["splits"][y]["groups"][key]["average_precision"] for y in years]
        bars = ax.bar(centers + (i - 1) * width, vals, width=width,
                      label=label)
        for bar, value in zip(bars, vals):
            ax.annotate(f"{value:.3f}", (bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)

    for x, year in zip(centers, years):
        prevalence = results["splits"][year]["groups"]["default"]["positive_fraction"]
        ax.hlines(prevalence, x - 0.38, x + 0.38,
                  linestyles="dashed", linewidth=1.5)
        ax.annotate(f"Prevalence {prevalence:.1%}", (x, prevalence),
                    xytext=(0, -13), textcoords="offset points",
                    fontsize=8, ha="center")
    ax.set_xticks(centers, ["2025 (validation)", "2026 (test)"])
    ax.set_ylabel("Average precision (higher is better)")
    ax.set_ylim(0, 0.205)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    image_path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(image_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {image_path}")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/f1_race_states_combined_2021_2026.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "documentation/cbr_retrieval_evaluation.json")
    parser.add_argument("--queries-per-race", type=int, default=12)
    parser.add_argument("--seed", type=int, default=193)
    parser.add_argument("--plot", type=Path, default=ROOT / "documentation/plots/cbr/cbr_ap_comparison.png")
    args = parser.parse_args()
    if args.queries_per_race < 1:
        parser.error("--queries-per-race must be positive")
    result = run(args.data, args.out, args.queries_per_race, args.seed)
    plot_ap_comparison(result, args.plot)
