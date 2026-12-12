"""Whitebox XAI helpers for Case-Based Reasoning (CBR)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from utils.cbr import COMPOUND_ORDER, _find_col, _normalize_incident, retrieve_similar_cases
from utils.cbr_settings import effective_weights


def explain_cbr(
    df: pd.DataFrame,
    query: dict[str, Any],
    weights: dict[str, float],
    bounds: dict[str, tuple[float, float]],
    k: int = 5,
) -> dict[str, Any]:
    # Apply the exact same effective_weights rule as cbr_approach.py (e.g. GapToCarAhead=0 on P1)
    eff_weights = effective_weights(query, weights)
    top_df = retrieve_similar_cases(df, query, eff_weights, bounds, k=k)
    if top_df.empty:
        return {"empty": True, "action": "No match", "is_pit": False, "top1_sim": 0.0, "mean_sim": 0.0}

    # Compute exact additive feature contributions and active weights for Case #1
    inc_col = _find_col(df, ["IncidentStatus", "TrackStatus", "Flag", "Status"])
    q_inc = _normalize_incident(query["IncidentStatus"])
    boost_active = q_inc != "green"
    row1 = top_df.iloc[0]

    raw_sims: list[tuple[str, float, float]] = []
    if eff_weights.get("GrandPrix", 0) > 0:
        raw_sims.append(("GrandPrix", eff_weights["GrandPrix"], float(row1["GrandPrix"] == query["GrandPrix"])))
    if eff_weights.get("IncidentStatus", 0) > 0 and inc_col:
        eff_w = eff_weights["IncidentStatus"] * (3.0 if boost_active else 1.0)
        c_inc = _normalize_incident(row1[inc_col])
        s_inc = 1.0 if c_inc == q_inc else (0.9 if (q_inc in {"sc", "vsc"} and c_inc in {"sc", "vsc"}) else 0.0)
        raw_sims.append(("IncidentStatus", eff_w, s_inc))
    if eff_weights.get("Rainfall", 0) > 0:
        raw_sims.append(("Rainfall", eff_weights["Rainfall"], float(row1["Rainfall"] == query["Rainfall"])))
    if eff_weights.get("Compound", 0) > 0:
        qi, ci = COMPOUND_ORDER.get(query["Compound"], -1), COMPOUND_ORDER.get(row1["Compound"], -1)
        raw_sims.append(("Compound", eff_weights["Compound"], 0.0 if (qi == -1 or ci == -1) else max(0.0, 1.0 - 0.5 * abs(ci - qi))))
    for col in ("RaceProgress", "TyreLife", "TrackTemp", "Position", "GapToCarAhead"):
        w = eff_weights.get(col, 0.0)
        if w > 0 and col in row1.index:
            c_min, c_max = bounds[col]
            qn = float(np.clip((query[col] - c_min) / (c_max - c_min), 0.0, 1.0))
            val = query[col] if pd.isna(row1[col]) else float(row1[col])
            cn = float(np.clip((val - c_min) / (c_max - c_min), 0.0, 1.0))
            raw_sims.append((col, w, 1.0 - abs(qn - cn)))

    w_tot = sum(w for _, w, _ in raw_sims) or 1.0
    contributions = {name: round(100.0 * w * s / w_tot, 1) for name, w, s in raw_sims}
    active_weights = {
        feat: round(float(w) * (3.0 if (feat == "IncidentStatus" and boost_active) else 1.0), 1)
        for feat, w in eff_weights.items()
    }

    # Inspect each historical driver's current tire and actual next pit stop (when + compound)
    cases, w_pit, w_stay = [], 0.0, 0.0
    comp_votes: dict[str, float] = {}
    next_pit_deltas: list[int] = []
    next_comp_votes: dict[str, float] = {}
    for _, row in top_df.iterrows():
        yr, gp, drv, mlap = int(row["Year"]), str(row["GrandPrix"]), str(row["Driver"]), int(row["LapNumber"])
        sim_pct = float(row["Similarity"])
        cur_comp = str(row["Compound"])
        cur_age = int(row.get("TyreLife", 0)) if pd.notna(row.get("TyreLife")) else 0
        cur_stint = int(row.get("Stint", 1))
        hist = df[(df["Year"] == yr) & (df["GrandPrix"] == gp) & (df["Driver"] == drv)].sort_values("LapNumber")
        next_stints = hist[(hist["LapNumber"] >= mlap) & (hist["Stint"] > cur_stint)] if "Stint" in hist.columns else pd.DataFrame()

        if not next_stints.empty:
            pit_lap = int(next_stints.iloc[0]["LapNumber"])
            new_comp = str(next_stints.iloc[0]["Compound"])
            delta_l = pit_lap - mlap
            pitted_soon = delta_l <= 2
            next_pit_str = f"Lap {pit_lap} -> {new_comp} (+{delta_l}L)"
            next_pit_deltas.append(delta_l)
            next_comp_votes[new_comp] = next_comp_votes.get(new_comp, 0.0) + sim_pct
        else:
            pitted_soon, new_comp, next_pit_str = False, cur_comp, "No more pit"

        if pitted_soon:
            w_pit += sim_pct
            comp_votes[new_comp] = comp_votes.get(new_comp, 0.0) + sim_pct
        else:
            w_stay += sim_pct
        cases.append({
            "Case": f"{yr} {gp} · {drv}",
            "Lap": mlap,
            "Sim (%)": round(sim_pct, 1),
            "Tire": f"{cur_comp} ({cur_age}L)",
            "Next Pit": next_pit_str,
        })

    pit_share = w_pit / ((w_pit + w_stay) or 1.0)
    top1_sim = float(top_df.iloc[0]["Similarity"])
    mean_sim = float(top_df["Similarity"].mean())
    is_pit = pit_share >= 0.5
    best_comp = max(comp_votes, key=comp_votes.get).title() if comp_votes else "Medium"

    if next_pit_deltas:
        med_delta = int(round(float(np.median(next_pit_deltas))))
        top_next_comp = max(next_comp_votes, key=next_comp_votes.get)
        plan_text = f"Typical next pit: +{med_delta}L -> {top_next_comp} ({len(next_pit_deltas)}/{len(cases)} pitted)"
    else:
        plan_text = f"None of top-{len(cases)} pitted again"

    return {
        "empty": False,
        "action": f"Pit {best_comp}" if is_pit else "Stay out",
        "is_pit": is_pit,
        "pit_next_lap": (not is_pit and bool(next_pit_deltas) and int(round(float(np.median(next_pit_deltas)))) == 1),
        "next_compound": max(next_comp_votes, key=next_comp_votes.get) if next_comp_votes else "",
        "plan_text": plan_text,
        "top1_sim": round(top1_sim, 1),
        "mean_sim": round(mean_sim, 1),
        "boost_active": boost_active,
        "active_weights": active_weights,
        "contributions": contributions,
        "cases_df": pd.DataFrame(cases),
    }
