"""Tests for Pepijn tasks 5 and 6; run: python -m pytest -q tests/test_cbr_validation.py"""

import pytest
from utils.cbr_settings import DEFAULT_WEIGHTS, effective_weights, validate_cbr_inputs


@pytest.fixture
def query():
    return {
        "GrandPrix": "Monaco Grand Prix",
        "CurrentLap": 20,
        "Compound": "MEDIUM",
        "TyreLife": 12,
        "Position": 3,
        "GapToCarAhead": 1.4,
        "GapToCarBehind": 1.8,
        "IncidentStatus": "Green",
        "Rainfall": 0,
        "TrackTemp": 34.0,
        "k": 5,
    }


@pytest.fixture
def limits():
    return {"Monaco Grand Prix": 79}


def test_defaults_only_weight_features_supported_by_existing_scorer():
    assert "GapToCarBehind" not in DEFAULT_WEIGHTS
    assert len(DEFAULT_WEIGHTS) == 9
    assert DEFAULT_WEIGHTS["TyreLife"] > DEFAULT_WEIGHTS["RaceProgress"]


def test_valid_input(query, limits):
    errors, warnings = validate_cbr_inputs(query, DEFAULT_WEIGHTS, limits)
    assert errors == []
    assert warnings == []


def test_invalid_circuit_or_lap(query, limits):
    query["CurrentLap"] = 80
    errors, _ = validate_cbr_inputs(query, DEFAULT_WEIGHTS, limits)
    assert any("Current lap" in e for e in errors)
    query["CurrentLap"] = 15
    query["GrandPrix"] = "Unknown Grand Prix"
    errors, _ = validate_cbr_inputs(query, DEFAULT_WEIGHTS, limits)
    assert any("Grand Prix" in e for e in errors)


def test_previously_used_tyre_is_allowed(query, limits):
    query["CurrentLap"] = 2
    query["TyreLife"] = 9
    errors, _ = validate_cbr_inputs(query, DEFAULT_WEIGHTS, limits)
    assert errors == []


def test_all_zero_weights_rejected(query, limits):
    errors, _ = validate_cbr_inputs(query, dict.fromkeys(DEFAULT_WEIGHTS, 0), limits)
    assert any("positive weight" in e for e in errors)


def test_non_finite_and_negative_gaps_rejected(query, limits):
    query["GapToCarAhead"] = float("nan")
    query["GapToCarBehind"] = -1
    errors, _ = validate_cbr_inputs(query, DEFAULT_WEIGHTS, limits)
    assert any("finite" in e for e in errors)
    assert any("negative" in e for e in errors)


def test_leader_gap_is_not_scored(query, limits):
    query["Position"] = 1
    errors, warnings = validate_cbr_inputs(query, DEFAULT_WEIGHTS, limits)
    assert not errors
    assert any("P1" in w for w in warnings)
    assert effective_weights(query, DEFAULT_WEIGHTS)["GapToCarAhead"] == 0


def test_only_inapplicable_weight_rejected(query, limits):
    query["Position"] = 1
    weights = dict.fromkeys(DEFAULT_WEIGHTS, 0.0)
    weights["GapToCarAhead"] = 1.0
    errors, _ = validate_cbr_inputs(query, weights, limits)
    assert any("applicable feature" in e for e in errors)


def test_wet_tyre_on_dry_track_warns_not_blocks(query, limits):
    query["Compound"] = "INTERMEDIATE"
    errors, warnings = validate_cbr_inputs(query, DEFAULT_WEIGHTS, limits)
    assert errors == []
    assert any("damp" in warning for warning in warnings)


def test_weight_out_of_range_rejected(query, limits):
    weights = DEFAULT_WEIGHTS.copy()
    weights["TrackTemp"] = 11
    errors, _ = validate_cbr_inputs(query, weights, limits)
    assert any("weight" in e for e in errors)
