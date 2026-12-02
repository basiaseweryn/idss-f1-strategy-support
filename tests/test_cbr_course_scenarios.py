"""Scenario- and integration-centred CBR checks aligned to Validation in IDSS.

These are software verification checks. They do NOT constitute stakeholder
acceptance or demonstrate that retrieved strategies maximise race position.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.audit_cbr_data_quality import audit
from utils.cbr import load_and_prepare_data, retrieve_similar_cases, render_strategy_bar
from utils.cbr_settings import DEFAULT_WEIGHTS, effective_weights, validate_cbr_inputs


@pytest.fixture
def scenario():
    cases = []
    for driver, gp, inc, rain, life in [
        ("A", "Monaco GP", "Green", 0, 10),
        ("B", "Monaco GP", "Safety Car", 1, 25),
        ("C", "Test GP", "VSC", 1, 25),
    ]:
        cases.append(dict(Year=2024, GrandPrix=gp, Driver=driver, LapNumber=20,
                          RaceProgress=0.4, TyreLife=life, Position=5,
                          GapToCarAhead=2., TrackTemp=30.,
                          Compound="MEDIUM", IncidentStatus=inc, Rainfall=rain,
                          CompletedRace=True))
    bounds = {"RaceProgress": (0, 1), "TyreLife": (0, 55),
              "Position": (1, 22), "GapToCarAhead": (0, 30),
              "TrackTemp": (0, 65)}
    return pd.DataFrame(cases), bounds


def base_query():
    return dict(GrandPrix="Monaco GP", RaceProgress=0.4,
                Compound="MEDIUM", TyreLife=10, IncidentStatus="Green",
                Rainfall=0, Position=5, GapToCarAhead=2., TrackTemp=30.)


def test_normal_scenario_returns_unique_ranked_explainable_cases(scenario):
    df, bounds = scenario
    top = retrieve_similar_cases(df, base_query(), DEFAULT_WEIGHTS, bounds, 3)
    assert top.Driver.tolist()[0] == "A"
    assert top.Similarity.iloc[0] == pytest.approx(100.)
    assert top.Similarity.is_monotonic_decreasing
    assert top[["Year", "GrandPrix", "Driver"]].duplicated().sum() == 0


def test_contrasting_safety_car_rain_scenario_changes_top_retrieval(scenario):
    df, bounds = scenario
    query = base_query()
    query.update(IncidentStatus="Safety car", Rainfall=1, TyreLife=25)
    top = retrieve_similar_cases(df, query, DEFAULT_WEIGHTS, bounds, 3)
    assert top.Driver.iloc[0] == "B"
    assert top.Similarity.between(0, 100).all()


def test_user_can_switch_off_circuit_feature_to_retrieve_other_gp(scenario):
    df, bounds = scenario
    query = base_query()
    query.update(IncidentStatus="VSC", Rainfall=1, TyreLife=25)
    weights = {key: 0. for key in DEFAULT_WEIGHTS}
    weights["IncidentStatus"] = 3.
    weights["Rainfall"] = 3.
    top = retrieve_similar_cases(df, query, weights, bounds, 3)
    assert top.Driver.iloc[0] == "C"


def test_k_larger_than_distinct_history_is_handled(scenario):
    df, bounds = scenario
    got = retrieve_similar_cases(df, base_query(), DEFAULT_WEIGHTS, bounds, 20)
    assert len(got) == 3


def test_no_applicable_weights_blocks_p1_before_scoring():
    query = base_query()
    query.update(CurrentLap=20, GapToCarBehind=4, k=5, Position=1)
    weights = {key: 0. for key in DEFAULT_WEIGHTS}
    weights["GapToCarAhead"] = 3.
    errors, warnings = validate_cbr_inputs(query, weights, {"Monaco GP": 70})
    assert errors
    assert "applicable" in " ".join(errors)
    assert effective_weights(query, weights)["GapToCarAhead"] == 0.


def test_missing_gap_is_known_perfect_match_artifact_in_current_scorer(scenario):
    """The observed score is a documented limitation, not a desired behaviour."""
    df, bounds = scenario
    df.loc[df.Driver == "A", "GapToCarAhead"] = np.nan
    q = base_query()
    top = retrieve_similar_cases(df, q, DEFAULT_WEIGHTS, bounds, 3)
    assert top.Driver.iloc[0] == "A"
    assert top.Similarity.iloc[0] == pytest.approx(100.)


def test_csv_to_race_state_to_retrieval_to_strategy_plot(tmp_path):
    """Exercise component dataflow without claiming Streamlit UI was tested."""
    rows = []
    for driver, pos in [("HAM", 1), ("VER", 2)]:
        for lap in range(1, 6):
            rows.append(dict(Year=2024, GrandPrix="Monaco GP", Driver=driver,
                LapNumber=lap, Position=pos, Compound="MEDIUM" if lap <= 3 else "HARD",
                TyreLife=lap, Stint=1 if lap <= 3 else 2,
                GapToCarAhead=np.nan if pos == 1 else 1.5,
                GapToCarBehind=np.nan if pos == 2 else 1.5,
                IncidentStatus="Green", Rainfall=0, TrackTemp=30., PittedThisLap=(lap == 4)))
    csv = tmp_path / "race.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    processed, timelines, bounds = load_and_prepare_data(str(csv))
    query = base_query()
    query.update(RaceProgress=3/5, TyreLife=3, Position=2, GapToCarAhead=1.5)
    top = retrieve_similar_cases(processed, query, DEFAULT_WEIGHTS, bounds, 2)
    assert len(top) == 2
    for row in top.itertuples():
        timeline = timelines[(row.Year, row.GrandPrix, row.Driver)]
        fig = render_strategy_bar({**timeline, "matched_lap": int(row.LapNumber)})
        assert len(fig.data) >= 1
    assert all(processed.CompletedRace)


def test_audit_separates_structural_missing_from_missing_non_leaders():
    df = pd.DataFrame([
        dict(Year=2024, GrandPrix="A", Driver="X", LapNumber=1, Compound="MEDIUM", TyreLife=4,
             IncidentStatus="Green", Rainfall=0, Position=1, GapToCarAhead=np.nan,
             GapToCarBehind=2, TrackTemp=35, PittedThisLap=False),
        dict(Year=2024, GrandPrix="A", Driver="Y", LapNumber=1, Compound="UNKNOWN", TyreLife=4,
             IncidentStatus="Green", Rainfall=0, Position=2, GapToCarAhead=np.nan,
             GapToCarBehind=np.nan, TrackTemp=35, PittedThisLap=False),
    ])
    result = audit(df)
    assert result["n_rows"] == 2
    assert result["gap_ahead_missing_p1_structural_candidate"] == 1
    assert result["gap_ahead_missing_non_p1_requires_investigation"] == 1
    assert result["unknown_or_unrecognised_compound"] == 1


def test_audit_rejects_missing_essential_schema():
    with pytest.raises(ValueError, match="columns missing"):
        audit(pd.DataFrame({"Year": [2024]}))
