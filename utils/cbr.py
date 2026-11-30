import numpy as np
import pandas as pd
import plotly.graph_objects as go

COMPOUND_COLORS = {
    "SOFT": "#FF3333",
    "MEDIUM": "#FFD700",
    "HARD": "#F0F0F0",
    "INTERMEDIATE": "#39B54A",
    "WET": "#00AEEF",
    "UNKNOWN": "#888888",
}

COMPOUND_ORDER = {
    "SOFT": 0,
    "MEDIUM": 1,
    "HARD": 2,
    "INTERMEDIATE": 3,
    "WET": 4,
}


INCIDENT_DISPLAY = {
    "green": "Green",
    "yellow": "Yellow flag",
    "vsc": "VSC",
    "sc": "Safety car",
    "red": "Red flag",
}

INCIDENT_STYLE = {
    "sc": {"short": "SC", "color": "#D97706", "fill": "rgba(245, 158, 11, 0.32)", "badge_bg": "#FBBF24"},
    "vsc": {"short": "VSC", "color": "#2563EB", "fill": "rgba(59, 130, 246, 0.25)", "badge_bg": "#93C5FD"},
    "yellow": {"short": "YF", "color": "#CA8A04", "fill": "rgba(234, 179, 8, 0.22)", "badge_bg": "#FEF08A"},
    "red": {"short": "RED", "color": "#DC2626", "fill": "rgba(239, 68, 68, 0.32)", "badge_bg": "#FCA5A5"},
}

#CORE PROJECT FUNCTIONS

def load_and_prepare_data(csv_path: str):
    """loads data from csv, computes race progess (since not all races have the same number of laps),
        builds stint timelines, numericalizes columns, computes min/max bounds
    """

    df = pd.read_csv(csv_path)

    #compute race progress normalized by each race's max lap
    df["TotalLaps"] = df.groupby(["Year", "GrandPrix"])["LapNumber"].transform("max")
    df["RaceProgress"] = df["LapNumber"] / df["TotalLaps"]

    incident_col = _find_col(df, ["IncidentStatus", "TrackStatus", "Flag", "Status"])
    rain_col = _find_col(df, ["Rainfall", "Rain", "IsRain", "WetTrack"])

    #stint timelines per (Year, GrandPrix, Driver)
    stint_timelines = {}
    sorted_df = df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).copy()
    sorted_df["Position_num"] = pd.to_numeric(sorted_df["Position"], errors="coerce")

    same_driver = (
        (sorted_df["Year"] == sorted_df["Year"].shift())
        & (sorted_df["GrandPrix"] == sorted_df["GrandPrix"].shift())
        & (sorted_df["Driver"] == sorted_df["Driver"].shift())
    )
    comp_changed = sorted_df["Compound"] != sorted_df["Compound"].shift()
    if "Stint" in sorted_df.columns:
        stint_changed = sorted_df["Stint"] != sorted_df["Stint"].shift()
        new_block = (~same_driver) | comp_changed | stint_changed
    else:
        new_block = (~same_driver) | comp_changed

    sorted_df["stint_block"] = new_block.cumsum()

    stint_rain_map = {}
    stint_inc_map = {}
    for keys, grp in sorted_df.groupby(["Year", "GrandPrix", "Driver", "stint_block"]):
        stint_rain_map[keys] = any(_is_wet_value(v) for v in grp[rain_col]) if rain_col else False
        stint_inc_map[keys] = _extract_incidents(grp[incident_col]) if incident_col else []

    stint_summary = (
        sorted_df.groupby(["Year", "GrandPrix", "Driver", "stint_block"], as_index=False)
        .agg(
            compound=("Compound", "first"),
            start_lap=("LapNumber", "min"),
            end_lap=("LapNumber", "max"),
            total_laps=("TotalLaps", "first"),
        )
    )
    stint_summary["laps"] = stint_summary["end_lap"] - stint_summary["start_lap"] + 1

    for (year, gp, driver), grp in stint_summary.groupby(["Year", "GrandPrix", "Driver"]):
        drv_rows = sorted_df[
            (sorted_df["Year"] == year)
            & (sorted_df["GrandPrix"] == gp)
            & (sorted_df["Driver"] == driver)
        ]

        race_rained = any(_is_wet_value(v) for v in drv_rows[rain_col]) if rain_col else False
        race_incidents = _extract_incidents(drv_rows[incident_col]) if incident_col else []

        valid_pos = drv_rows["Position_num"].dropna()
        start_pos = int(valid_pos.iloc[0]) if not valid_pos.empty else None
        final_pos = int(valid_pos.iloc[-1]) if not valid_pos.empty else None
        pos_delta_race = (
            (start_pos - final_pos)
            if (start_pos is not None and final_pos is not None)
            else None
        )

        blocks = []
        for row in grp.itertuples():
            block_key = (year, gp, driver, row.stint_block)
            blocks.append(
                {
                    "compound": str(row.compound),
                    "start_lap": int(row.start_lap),
                    "end_lap": int(row.end_lap),
                    "laps": int(row.laps),
                    "rained": stint_rain_map.get(block_key, False),
                    "incidents": stint_inc_map.get(block_key, []),
                }
            )
        stint_timelines[(year, gp, driver)] = {
            "blocks": blocks,
            "total_laps": int(grp["total_laps"].iloc[0]),
            "start_position": start_pos,
            "final_position": final_pos,
            "pos_delta_race": pos_delta_race,
            "rained": race_rained,
            "incidents": race_incidents,
            "incident_spans": _extract_incident_spans(drv_rows, incident_col),
        }

    #ensure numerical columns are numeric and compute min/max bounds
    num_cols = ["RaceProgress", "TyreLife", "TrackTemp", "Position", "GapToCarAhead", "GapToCarBehind"]
    bounds = {}
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].notna().any():
                col_min = float(df[col].min())
                col_max = float(df[col].max())
                bounds[col] = (col_min, col_max if col_max > col_min else col_min + 1.0)
            else:
                bounds[col] = (0.0, 1.0)

    race_max_lap = df.groupby(["Year", "GrandPrix"])["LapNumber"].transform("max")
    driver_max_lap = df.groupby(["Year", "GrandPrix", "Driver"])["LapNumber"].transform("max")
    #allow up to 2 laps down for lapped finishers; exclude earlier retirements/DNFs
    df["CompletedRace"] = driver_max_lap >= (race_max_lap - 2)

    return df, stint_timelines, bounds


def retrieve_similar_cases(df, query: dict, weights: dict, bounds: dict, k: int = 5):
    """computes weighted similarities across the entire case base to seek the most similar ones"""

    #check only the cases where the race was finished
    if "CompletedRace" in df.columns:
        df = df[df["CompletedRace"]].copy()

    total_weight = 0.0
    weighted_sim = np.zeros(len(df), dtype=float)

    #circuit (categorical match)
    w_gp = weights.get("GrandPrix", 0.0)
    if w_gp > 0 and "GrandPrix" in df.columns:
        sim_gp = (df["GrandPrix"] == query["GrandPrix"]).astype(float).values
        weighted_sim += w_gp * sim_gp
        total_weight += w_gp

    #incident match (handles "4" vs "Safety car" vs "SC", etc.)
    inc_col = _find_col(df, ["IncidentStatus", "TrackStatus", "Flag", "Status"])
    w_inc = weights.get("IncidentStatus", 0.0)
    if w_inc > 0 and inc_col is not None:
        q_inc = _normalize_incident(query["IncidentStatus"])
        c_inc = df[inc_col].map(_normalize_incident).values

        # (!!) boost weight when user specifically queries a non-green track event
        effective_w_inc = w_inc * 3.0 if q_inc != "green" else w_inc

        sim_inc = (c_inc == q_inc).astype(float)
        #give partial credit (0.4) between VSC and full Safety Car since both trigger cheap pit stops
        if q_inc in {"sc", "vsc"}:
            other_sc = "vsc" if q_inc == "sc" else "sc"
            sim_inc = np.where(c_inc == other_sc, 0.9, sim_inc)

        weighted_sim += effective_w_inc * sim_inc
        total_weight += effective_w_inc

    #rainfall
    w_rain = weights.get("Rainfall", 0.0)
    if w_rain > 0 and "Rainfall" in df.columns:
        sim_rain = (df["Rainfall"] == query["Rainfall"]).astype(float).values
        weighted_sim += w_rain * sim_rain
        total_weight += w_rain

    #tire compound
    w_comp = weights.get("Compound", 0.0)
    if w_comp > 0 and "Compound" in df.columns:
        q_idx = COMPOUND_ORDER.get(query["Compound"], -1)
        c_idx = df["Compound"].map(COMPOUND_ORDER).fillna(-1).values
        diff = np.abs(c_idx - q_idx)
        sim_comp = np.where(
            (q_idx == -1) | (c_idx == -1), 0.0, np.maximum(0.0, 1.0 - 0.5 * diff)
        )
        weighted_sim += w_comp * sim_comp
        total_weight += w_comp

    #rest
    for col in ["RaceProgress", "TyreLife", "TrackTemp", "Position", "GapToCarAhead"]:
        w = weights.get(col, 0.0)
        if w > 0 and col in df.columns:
            c_min, c_max = bounds[col]
            span = c_max - c_min
            q_norm = np.clip((query[col] - c_min) / span, 0.0, 1.0)
            c_norm = np.clip((df[col].fillna(query[col]).values - c_min) / span, 0.0, 1.0)
            sim_num = 1.0 - np.abs(q_norm - c_norm)
            weighted_sim += w * sim_num
            total_weight += w

    if total_weight == 0:
        total_weight = 1.0

    df_scored = df.copy()
    df_scored["Similarity"] = (weighted_sim / total_weight) * 100.0

    #fetch the requested top k

    top_cases = (
        df_scored.sort_values("Similarity", ascending=False)
        .drop_duplicates(subset=["Year", "GrandPrix", "Driver"], keep="first")
        .head(k)
    )
    return top_cases



def render_strategy_bar(case: dict):
    fig = go.Figure()

    #tire compound blocks
    for blk in case["blocks"]:
        comp = blk["compound"]
        rain_tag = " 🌧️" if blk.get("rained") else ""
        label_text = f"{comp[0]} ({blk['start_lap']}-{blk['end_lap']}){rain_tag}"
        inc_hover = ", ".join(blk.get("incidents", [])) if blk.get("incidents") else "None (Green)"
        rain_hover = "Yes (Rain)" if blk.get("rained") else "No (Dry)"

        fig.add_trace(
            go.Bar(
                y=["Strategy"],
                x=[blk["laps"]],
                orientation="h",
                marker=dict(
                    color=COMPOUND_COLORS.get(comp, "#888888"),
                    line=dict(color="#1E1E1E", width=2),
                ),
                text=label_text,
                textposition="inside",
                insidetextanchor="middle",
                constraintext="none",
                textfont=dict(
                    color="black" if comp in ["MEDIUM", "HARD"] else "white",
                    size=12,
                    family="Arial Black",
                ),
                hovertemplate=(
                    f"<b>{comp}</b><br>"
                    f"Laps: {blk['start_lap']}–{blk['end_lap']} ({blk['laps']} laps)<br>"
                    f"Weather: {rain_hover}<br>"
                    f"Incidents: {inc_hover}<extra></extra>"
                ),
                showlegend=False,
            )
        )

    #add annotation of incident spans
    spans = case.get("incident_spans", [])
    prev_mid_x = -999.0
    stagger_level = 0
    total_laps = max(float(case.get("total_laps", 1)), 1.0)

    for span in spans:
        x0 = span["start_lap"] - 0.5
        x1 = span["end_lap"] + 0.5
        raw_mid_x = (x0 + x1) / 2.0

        # Keep arrow tip pinned to raw_mid_x; shift only the label box near edges
        if raw_mid_x > total_laps * 0.88:
            ax_offset = -24
            xanchor = "right"
        elif raw_mid_x < total_laps * 0.08:
            ax_offset = 24
            xanchor = "left"
        else:
            ax_offset = 0
            xanchor = "center"

        lap_str = (
            f"L{span['start_lap']}"
            if span["start_lap"] == span["end_lap"]
            else f"L{span['start_lap']}-{span['end_lap']}"
        )

        if abs(raw_mid_x - prev_mid_x) < (total_laps * 0.16):
            stagger_level = (stagger_level + 1) % 2
        else:
            stagger_level = 0
        prev_mid_x = raw_mid_x

        ay_offset = 24 if stagger_level == 0 else 46
        badge_bg = span.get("badge_bg", "#E5E7EB")

        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor=span["fill"],
            line_width=1.5,
            line_dash="dot",
            line_color=span["color"],
        )
        fig.add_annotation(
            x=raw_mid_x,
            y=-0.12,
            yref="paper",
            text=f"<b>{span['short']} ({lap_str})</b>",
            showarrow=True,
            arrowhead=2,
            arrowsize=0.8,
            arrowwidth=1.4,
            arrowcolor=span["color"],
            ax=ax_offset,
            ay=ay_offset,
            xanchor=xanchor,
            bgcolor=badge_bg,
            bordercolor=span["color"],
            borderwidth=1,
            borderpad=2,
            font=dict(size=10, color="#111827", family="Arial"),
        )

    #query matched lap marker on top
    fig.add_vline(
        x=case["matched_lap"],
        line_width=2.5,
        line_dash="dash",
        line_color="#0D9488",
        annotation_text=f"Lap {case['matched_lap']}",
        annotation_position="top",
        annotation_font_color="#0D9488",
    )

    fig.update_layout(
        barmode="stack",
        height=165,
        margin=dict(l=10, r=18, t=30, b=62),
        xaxis=dict(range=[0, case["total_laps"]], showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


#HELPER/NORMALIZATION FUNCTIONS

def _normalize_incident(val) -> str:
    """maps raw status codes or strings to canonical categories ("green", "yellow", "vsc", "sc", "red")."""
    if pd.isna(val):
        return "green"
    s = str(val).strip().lower()
    if s in {"", "1", "green", "green flag", "clear", "none", "nan"}:
        return "green"
    if s in {"6", "7", "vsc", "virtual safety car", "vscdeployed", "vscending"}:
        return "vsc"
    if s in {"4", "sc", "safety car", "safetycar"}:
        return "sc"
    if s in {"5", "red", "red flag", "redflag"}:
        return "red"
    if s in {"2", "3", "yellow", "yellow flag", "double yellow"}:
        return "yellow"
    return s


def _extract_incidents(series: pd.Series) -> list[str]:
    """Collect unique non-green canonical incident labels in order of appearance."""
    incidents = []
    for raw in series.dropna():
        norm = _normalize_incident(raw)
        if norm == "green":
            continue
        label = INCIDENT_DISPLAY.get(norm, norm.upper())
        if label not in incidents:
            incidents.append(label)
    return incidents



def _extract_incident_spans(drv_rows: pd.DataFrame, incident_col: str | None) -> list[dict]:
    """returns contiguous lap intervals where non-green track statuses occurred."""
    if not incident_col or incident_col not in drv_rows.columns:
        return []

    sub = drv_rows[["LapNumber", incident_col]].copy()
    sub["norm_inc"] = sub[incident_col].map(_normalize_incident)
    sub["inc_group"] = (sub["norm_inc"] != sub["norm_inc"].shift()).cumsum()

    spans = []
    for _, grp in sub.groupby("inc_group"):
        inc_type = grp["norm_inc"].iloc[0]
        if inc_type == "green":
            continue
        start_lap = int(grp["LapNumber"].min())
        end_lap = int(grp["LapNumber"].max())
        style = INCIDENT_STYLE.get(
            inc_type,
            {"short": inc_type.upper()[:4], "color": "#A855F7", "fill": "rgba(168, 85, 247, 0.22)"},
        )
        spans.append(
            {
                "type": inc_type,
                "label": INCIDENT_DISPLAY.get(inc_type, inc_type.upper()),
                "short": style["short"],
                "color": style["color"],
                "fill": style["fill"],
                "start_lap": start_lap,
                "end_lap": end_lap,
            }
        )
    return spans

def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _is_wet_value(val) -> bool:
    """converts rainfall indications to wet/dry boolean"""
    if pd.isna(val):
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float, np.number)):
        return float(val) > 0
    s = str(val).strip().lower()
    return s in {"1", "true", "yes", "rain", "wet", "raining"}


def _extract_incidents(series: pd.Series) -> list[str]:
    """scans a sequence of lap statuses and returns unique, non-green incident names in chronological order."""
    incidents = []
    for raw in series.dropna():
        txt = str(raw).strip()
        if not txt:
            continue
        low = txt.lower()
        if low in {"green", "green flag", "clear", "none", "0", "1", "nan"}:
            continue
        if txt not in incidents:
            incidents.append(txt)
    return incidents

def _short_incident_tag(inc_list: list[str]) -> str:
    if not inc_list:
        return ""
    tags = []
    for item in inc_list:
        low = item.lower()
        if "safety car" in low or low == "sc":
            tags.append("SC")
        elif "vsc" in low or "virtual" in low:
            tags.append("VSC")
        elif "yellow" in low:
            tags.append("YF")
        elif "red" in low:
            tags.append("RED")
        else:
            tags.append(item[:6].upper())
    unique_tags = list(dict.fromkeys(tags))
    return " / ".join(unique_tags[:2])

