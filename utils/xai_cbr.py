"""Whitebox XAI helpers for Case-Based Reasoning (CBR)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from utils.cbr import COMPOUND_ORDER, _find_col, _normalize_incident, retrieve_similar_cases
from utils.cbr_settings import effective_weights

FEATURE_LABELS = {
    "GrandPrix": "Circuit",
    "IncidentStatus": "Track status",
    "Rainfall": "Weather / rain",
    "Compound": "Tire compound",
    "RaceProgress": "Race progress",
    "TyreLife": "Tire age",
    "TrackTemp": "Track temp",
    "Position": "Position",
    "GapToCarAhead": "Gap ahead",
}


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

    # Put human-readable label + active weight directly on each bar, sorted by contribution
    w_tot = sum(w for _, w, _ in raw_sims) or 1.0
    contributions = {
        f"{FEATURE_LABELS.get(name, name)} (w={w:g})": round(100.0 * w * s / w_tot, 1)
        for name, w, s in sorted(raw_sims, key=lambda x: -(x[1] * x[2]))
    }

    # Inspect each historical driver's actual pit lap (new stint starts on pit_lap + 1)
    cases, w_now, w_soon, w_stay = [], 0.0, 0.0, 0.0
    n_now = n_soon = 0
    now_comp_votes: dict[str, float] = {}
    soon_comp_votes: dict[str, float] = {}
    next_pit_deltas: list[int] = []
    next_comp_votes: dict[str, float] = {}
    for _, row in top_df.iterrows():
        yr, gp, drv, mlap = int(row["Year"]), str(row["GrandPrix"]), str(row["Driver"]), int(row["LapNumber"])
        sim_pct = float(row["Similarity"])
        cur_comp = str(row["Compound"])
        cur_age = int(row.get("TyreLife", 0)) if pd.notna(row.get("TyreLife")) else 0
        cur_stint = int(row.get("Stint", 1))
        hist = df[(df["Year"] == yr) & (df["GrandPrix"] == gp) & (df["Driver"] == drv)].sort_values("LapNumber")
        next_stints = hist[(hist["LapNumber"] > mlap) & (hist["Stint"] > cur_stint)] if "Stint" in hist.columns else pd.DataFrame()

        if not next_stints.empty:
            pit_lap = max(mlap, int(next_stints.iloc[0]["LapNumber"]) - 1)
            new_comp = str(next_stints.iloc[0]["Compound"])
            delta_l = pit_lap - mlap
            next_pit_str = f"Lap {pit_lap} → {new_comp} (now)" if delta_l == 0 else f"Lap {pit_lap} → {new_comp} (+{delta_l}L)"
            next_pit_deltas.append(delta_l)
            next_comp_votes[new_comp] = next_comp_votes.get(new_comp, 0.0) + sim_pct
            if delta_l == 0:
                w_now += sim_pct
                n_now += 1
                now_comp_votes[new_comp] = now_comp_votes.get(new_comp, 0.0) + sim_pct
                soon_comp_votes[new_comp] = soon_comp_votes.get(new_comp, 0.0) + sim_pct
            elif delta_l <= 2:
                w_soon += sim_pct
                n_soon += 1
                soon_comp_votes[new_comp] = soon_comp_votes.get(new_comp, 0.0) + sim_pct
            else:
                w_stay += sim_pct
        else:
            w_stay += sim_pct
            next_pit_str = "No more pit"

        cases.append({
            "Case": f"{yr} {gp} · {drv}",
            "Lap": mlap,
            "Sim (%)": round(sim_pct, 1),
            "Tire": f"{cur_comp} ({cur_age}L)",
            "Next Pit": next_pit_str,
        })

    # Clean 3-stage vote across all top-k cases: Box now (+0L) / Pit soon (+1..2L) / Stay out
    w_all = (w_now + w_soon + w_stay) or 1.0
    is_pit = (w_now / w_all) >= 0.5
    pit_soon = (not is_pit) and ((w_now + w_soon) / w_all >= 0.5)
    best_now_comp = max(now_comp_votes, key=now_comp_votes.get) if now_comp_votes else "MEDIUM"
    best_soon_comp = max(soon_comp_votes, key=soon_comp_votes.get) if soon_comp_votes else ""

    if is_pit:
        plan_text = f"{n_now}/{len(cases)} boxed on this lap → {best_now_comp}"
    elif pit_soon:
        plan_text = f"{n_now + n_soon}/{len(cases)} boxed within 0–2 laps → {best_soon_comp}"
    elif next_pit_deltas:
        med_delta = int(round(float(np.median(next_pit_deltas))))
        top_next_comp = max(next_comp_votes, key=next_comp_votes.get)
        plan_text = f"{len(next_pit_deltas)}/{len(cases)} pitted later (median +{med_delta}L → {top_next_comp})"
    else:
        plan_text = f"None of top-{len(cases)} pitted again"

    top1_sim = float(top_df.iloc[0]["Similarity"])
    return {
        "empty": False,
        "action": f"Pit {best_now_comp.title()}" if is_pit else "Stay out",
        "is_pit": is_pit,
        "pit_next_lap": pit_soon,
        "next_compound": best_soon_comp if pit_soon else "",
        "plan_text": plan_text,
        "top1_sim": round(top1_sim, 1),
        "boost_active": boost_active,
        "contributions": contributions,
        "cases_df": pd.DataFrame(cases),
    }
