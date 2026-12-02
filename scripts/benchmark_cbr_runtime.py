"""Measure retrieval-only response time on held-out historical scenarios.

This does NOT benchmark CSV loading, stint timeline generation, Plotly or
Streamlit rendering. Numbers are machine dependent. Run from repository root:
    python scripts/benchmark_cbr_runtime.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_cbr_retrieval import FEATURES, choose_queries, prepare_cases, query_from_state
from utils.cbr import retrieve_similar_cases
from utils.cbr_settings import DEFAULT_WEIGHTS, effective_weights

ROOT = Path(__file__).resolve().parents[1]


def benchmark(data_path: Path, samples: int = 12) -> dict:
    if samples < 1:
        raise ValueError("samples must be >= 1")
    all_cases = prepare_cases(data_path)
    reference = all_cases.loc[(all_cases.Year < 2026) & all_cases.CompletedRace].copy()
    reference_bounds = {}
    for key in FEATURES:
        raw = pd.to_numeric(reference[key], errors="coerce")
        low, high = float(raw.min()), float(raw.max())
        reference_bounds[key] = (low, high if high > low else low + 1.0)

    queries = choose_queries(all_cases, 2026, n_per_race=1, seed=193).head(samples)
    if queries.empty:
        raise ValueError("No valid query rows")
    elapsed = []
    for row in queries.itertuples(index=False):
        row = pd.Series(row._asdict())
        q = query_from_state(row)
        t0 = perf_counter()
        cases = retrieve_similar_cases(reference, q, effective_weights(q, DEFAULT_WEIGHTS), reference_bounds, k=5)
        dt = (perf_counter() - t0) * 1000
        assert 0 < len(cases) <= 5 and cases.Similarity.notna().all()
        elapsed.append(dt)
    return {
        "measurement": "CBR retrieval function only; no data load/Streamlit/rendering included",
        "reference_cases": int(len(reference)),
        "queries": len(elapsed),
        "median_ms": round(float(np.median(elapsed)), 1),
        "p90_ms": round(float(np.percentile(elapsed, 90)), 1),
        "min_ms": round(float(min(elapsed)), 1),
        "max_ms": round(float(max(elapsed)), 1),
        "note": "Exploratory machine-specific latency: repeat on users' deployment hardware for a defensible system response-time claim.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/f1_race_states_combined_2021_2026.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "documentation/cbr_runtime_evaluation.json")
    parser.add_argument("--samples", type=int, default=12)
    args = parser.parse_args()
    result = benchmark(args.data, args.samples)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
