"""Behavioural checks for the unchanged production CBR scorer and backtest labels."""

import numpy as np
import pandas as pd

from scripts.evaluate_cbr_retrieval import prepare_cases, query_from_state, score_queries
from utils.cbr import retrieve_similar_cases
from utils.cbr_settings import DEFAULT_WEIGHTS


def small_reference():
    rows = []
    for driver, life, inc, gap in (("A", 12, "Green", 1.0), ("B", 22, "Green", 1.0), ("C", 12, "VSC", np.nan)):
        for lap in [18, 19]:
            rows.append({
                "Year": 2024, "GrandPrix": "Test Grand Prix", "Driver": driver,
                "LapNumber": lap, "RaceProgress": lap / 50, "TyreLife": life,
                "TrackTemp": 32, "Position": 5, "GapToCarAhead": gap,
                "IncidentStatus": inc, "Rainfall": 0, "Compound": "MEDIUM",
                "CompletedRace": True,
            })
    df = pd.DataFrame(rows)
    bounds = {"RaceProgress": (0, 1), "TyreLife": (0, 50), "TrackTemp": (0, 60),
              "Position": (1, 22), "GapToCarAhead": (0, 10)}
    q = {"GrandPrix": "Test Grand Prix", "RaceProgress": 18 / 50,
         "TyreLife": 12, "TrackTemp": 32, "Position": 5, "GapToCarAhead": 1,
         "IncidentStatus": "Green", "Rainfall": 0, "Compound": "MEDIUM"}
    return df, bounds, q


def test_exact_case_ranks_at_100_percent_and_dedupes_driver():
    df, bounds, q = small_reference()
    results = retrieve_similar_cases(df, q, DEFAULT_WEIGHTS, bounds, k=3)
    assert len(results) == 3
    assert results.iloc[0]["Driver"] == "A"
    assert results.iloc[0]["Similarity"] == 100
    assert results["Driver"].nunique() == len(results)
    assert results["Similarity"].is_monotonic_decreasing


def test_non_green_status_is_rewarded():
    df, bounds, q = small_reference()
    q["IncidentStatus"] = "VSC"
    matches = retrieve_similar_cases(df, q, DEFAULT_WEIGHTS, bounds, k=3)
    assert matches.iloc[0]["Driver"] == "C"
    assert matches.iloc[0]["Similarity"] > matches.iloc[-1]["Similarity"]


def test_scores_bounded_and_missing_historical_gap_does_not_crash():
    df, bounds, q = small_reference()
    matches = retrieve_similar_cases(df, q, DEFAULT_WEIGHTS, bounds, k=3)
    assert np.isfinite(matches["Similarity"]).all()
    assert matches["Similarity"].between(0, 100).all()


def test_completed_race_filter():
    df, bounds, q = small_reference()
    df.loc[df.Driver == "A", "CompletedRace"] = False
    matches = retrieve_similar_cases(df, q, DEFAULT_WEIGHTS, bounds, k=3)
    assert "A" not in matches.Driver.to_list()


def test_next_three_lap_label_stays_with_driver_and_race(tmp_path):
    rows = []
    for year, driver, pit_lap in [(2024, "A", 4), (2024, "B", None), (2025, "A", None)]:
        for lap in range(1, 8):
            rows.append({"Year": year, "GrandPrix": "Test Grand Prix", "Driver": driver,
                         "LapNumber": lap, "PittedThisLap": pit_lap == lap})
    csv = tmp_path / "sample.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    df = prepare_cases(csv)
    a = df[(df.Year == 2024) & (df.Driver == "A")].set_index("LapNumber")
    b = df[(df.Year == 2024) & (df.Driver == "B")].set_index("LapNumber")
    later = df[(df.Year == 2025) & (df.Driver == "A")].set_index("LapNumber")
    assert a.loc[1, "NextPit3"] == 1
    assert a.loc[3, "NextPit3"] == 1
    assert a.loc[4, "NextPit3"] == 0  # current pit not counted as next pit
    assert b["NextPit3"].eq(0).all()
    assert later["NextPit3"].eq(0).all()
    assert not bool(a.loc[5, "HorizonComplete"])


def test_holdout_references_are_older_years_only():
    df, bounds, q = small_reference()
    df["NextPit3"] = [0, 0, 1, 1, 0, 0]
    queries = df.head(1).copy()
    queries["Year"] = 2025
    queries["Rainfall"] = 0
    rows = score_queries(df, queries, DEFAULT_WEIGHTS, k=3)
    assert len(rows) == 1
    assert 0 <= rows.loc[0, "retrieved_pit_fraction"] <= 1
    assert rows.loc[0, "n_cases"] == 3


def test_backtest_rejects_reference_year_leakage():
    """The evaluator must not accept same-year/future races even via bounds."""
    import pytest

    df, bounds, q = small_reference()
    df["NextPit3"] = 0
    queries = df.head(1).copy()  # same 2024 year as the case base
    with pytest.raises(ValueError, match="precede"):
        score_queries(df, queries, DEFAULT_WEIGHTS)


def test_query_fields_follow_production_weight_schema():
    """Avoid evaluating an alternative scoring model by accident."""
    df, _, _ = small_reference()
    q = query_from_state(df.iloc[0])
    assert set(q) == set(DEFAULT_WEIGHTS)
    assert "GapToCarBehind" not in DEFAULT_WEIGHTS  # informational form field


def test_vsc_and_safety_car_receive_partial_incident_similarity():
    df, bounds, q = small_reference()
    # Match the scenario except the incident status, to isolate partial credit.
    df["TyreLife"] = 12
    df["GapToCarAhead"] = 1.0
    df["RaceProgress"] = 18 / 50
    q["IncidentStatus"] = "Safety car"
    top = retrieve_similar_cases(df, q, DEFAULT_WEIGHTS, bounds, k=3)
    sim = dict(zip(top["Driver"], top["Similarity"]))
    assert sim["C"] > sim["A"]  # VSC closer to SC than green flag
    assert all(0 <= v <= 100 for v in sim.values())


def test_future_pit_label_does_not_cross_grand_prix(tmp_path):
    rows = []
    for gp, pit_lap in [("Race A", None), ("Race B", 2)]:
        for lap in range(1, 7):
            rows.append({"Year": 2024, "GrandPrix": gp, "Driver": "HAM",
                         "LapNumber": lap, "PittedThisLap": pit_lap == lap})
    path = tmp_path / "two_races.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    labeled = prepare_cases(path)
    assert labeled.loc[labeled.GrandPrix == "Race A", "NextPit3"].eq(0).all()
    assert labeled.loc[(labeled.GrandPrix == "Race B") & (labeled.LapNumber == 1), "NextPit3"].eq(1).all()
