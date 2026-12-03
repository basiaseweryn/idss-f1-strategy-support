"""CBR form input validation and expert-adjusted default similarity weights.

This module intentionally does not change the case-based retrieval or scoring
implementation in ``utils/cbr.py``. Form checks are testable without Streamlit.
"""

import math
from typing import Mapping

# Heuristic default weights informed by held-out pit-timing permutation importance
# (see scripts/evaluate_cbr_feature_importance.py). NOT optimized CBR weights.
# Important: the existing CBR scorer does not score GapToCarBehind, so there is
# deliberately no weight for that feature until the CBR team implements it.
DEFAULT_WEIGHTS: dict[str, float] = {
    "GrandPrix": 1.5,
    "RaceProgress": 3.0,
    "Compound": 2.0,
    "TyreLife": 3.5,
    "IncidentStatus": 2.5,
    "Rainfall": 2.0,
    "Position": 0.5,
    "GapToCarAhead": 0.5,
    "TrackTemp": 1.0,
}

VALID_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}
VALID_INCIDENTS = {"Green", "Yellow flag", "VSC", "Safety car", "Red flag"}


def effective_weights(query: Mapping, weights: Mapping[str, float]) -> dict[str, float]:
    """Drop gap-ahead weighting when P1 has no car ahead."""
    active = {name: float(weights[name]) for name in DEFAULT_WEIGHTS}
    if query.get("Position") == 1:
        active["GapToCarAhead"] = 0.0
    return active


def validate_cbr_inputs(
    query: Mapping,
    weights: Mapping[str, float],
    circuit_max_laps: Mapping[str, int],
    *,
    max_drivers: int = 22,
    max_cases: int = 20,
) -> tuple[list[str], list[str]]:
    """Return (blocking errors, contextual warnings) for the Streamlit form.

    ``CurrentLap`` and ``k`` are the raw widget inputs; ``RaceProgress`` is
    calculated only after validation. Historical lap maxima are data-derived
    approximations, not official lap counts for every season. A previously-used
    tyre set can be older than the current race lap.
    """
    errors: list[str] = []
    warnings: list[str] = []
    gp = query.get("GrandPrix")
    max_laps = circuit_max_laps.get(gp)
    if max_laps is None or max_laps < 1:
        errors.append("Select a Grand Prix available in the historical dataset.")

    def as_number(key: str) -> float | None:
        try:
            val = float(query[key])
        except (ValueError, KeyError, TypeError):
            errors.append(f"{key} must be a number.")
            return None
        if not math.isfinite(val):
            errors.append(f"{key} must be finite.")
            return None
        return val

    lap = as_number("CurrentLap")
    tyre_age = as_number("TyreLife")
    position = as_number("Position")
    gap_ahead = as_number("GapToCarAhead")
    #gap_behind = as_number("GapToCarBehind")
    track_temp = as_number("TrackTemp")
    k = as_number("k")

    if lap is not None and (not lap.is_integer() or lap < 1 or (max_laps and lap > max_laps)):
        errors.append(f"Current lap must be a whole number between 1 and {max_laps or '?' }.")
    if tyre_age is not None:
        if not tyre_age.is_integer() or tyre_age < 0:
            errors.append("Tyre age must be a non-negative whole number.")
        elif lap is not None and tyre_age > lap + 10:
            warnings.append("Tyres this old are unusual for this race lap; check the value.")
    if position is not None and (not position.is_integer() or not 1 <= position <= max_drivers):
        errors.append(f"Position must be a whole number between 1 and {max_drivers}.")
    #for name, value in (("Gap ahead", gap_ahead), ("Gap behind", gap_behind)):
    if gap_ahead is not None:
        if gap_ahead < 0:
            errors.append(f"Gap ahead cannot be negative.")
        elif gap_ahead > 120:
            warnings.append(f"Gap ahead exceeds 120 seconds; verify the timing format and lapped cars.")
    if track_temp is not None and not -5 <= track_temp <= 85:
        errors.append("Track temperature is outside the supported -5 to 85 °C range.")
    elif track_temp is not None and not 10 <= track_temp <= 60:
        warnings.append("Track temperature is unusual; check that it is track, not air, temperature.")
    if k is not None and (not k.is_integer() or not 1 <= k <= max_cases):
        errors.append(f"Number of cases must be between 1 and {max_cases}.")

    compound = query.get("Compound")
    incident = query.get("IncidentStatus")
    rainfall = query.get("Rainfall")
    if compound not in VALID_COMPOUNDS:
        errors.append("Select a supported tyre compound.")
    if incident not in VALID_INCIDENTS:
        errors.append("Select a supported track status.")
    if rainfall not in (0, 1, False, True):
        errors.append("Weather must be Dry or Rain.")

    if position == 1 and gap_ahead is not None and gap_ahead > 0:
        warnings.append("P1 has no car directly ahead: the gap-ahead weight is ignored.")
    if rainfall == 0 and compound in {"WET", "INTERMEDIATE"}:
        warnings.append("Wet tyres with no current rain are possible on a damp or drying circuit.")
    if rainfall == 1 and compound in {"SOFT", "MEDIUM", "HARD"}:
        warnings.append("Dry tyres during rain may occur in light or changing conditions.")
    if incident == "Red flag":
        warnings.append("A red flag suspends racing; historical pit-stop choices may not generalize.")

    total_weight = 0.0
    all_valid = True
    for feature in DEFAULT_WEIGHTS:
        try:
            value = float(weights[feature])
        except (ValueError, KeyError, TypeError):
            errors.append(f"Missing or invalid weight for {feature}.")
            all_valid = False
            continue
        if not math.isfinite(value) or not 0 <= value <= 10:
            errors.append(f"{feature} weight must be between 0 and 10.")
            all_valid = False
        else:
            total_weight += value
    if all_valid and total_weight <= 0:
        errors.append("At least one similarity feature must have a positive weight.")
    elif all_valid and sum(effective_weights(query, weights).values()) <= 0:
        errors.append("At least one applicable feature must have a positive weight.")

    return errors, warnings
