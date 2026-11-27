"""
Build normalized, pit-lane-annotated vector geometry for all 31 F1 circuits in our dataset.

Source geometry: MIT-licensed `bacinger/f1-circuits` GeoJSON (real GPS circuit outlines).
Output: `rl/data/circuit_vectors.json` (used offline by the Streamlit SVG circuit renderer).
"""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RL_DIR = Path(__file__).resolve().parent
DATA_DIR = RL_DIR / "data"
CIRCUIT_META_CSV = DATA_DIR / "f1_circuit_metadata_rl.csv"
OUTPUT_JSON = DATA_DIR / "circuit_vectors.json"

GEOJSON_URL = "https://raw.githubusercontent.com/bacinger/f1-circuits/master/f1-circuits.geojson"

# Exact mapping from our 31 dataset GrandPrix names to `bacinger/f1-circuits` IDs
GP_TO_GEOJSON_ID: dict[str, str] = {
    "Abu Dhabi Grand Prix": "ae-2009",
    "Australian Grand Prix": "au-1953",
    "Austrian Grand Prix": "at-1969",
    "Azerbaijan Grand Prix": "az-2016",
    "Bahrain Grand Prix": "bh-2002",
    "Belgian Grand Prix": "be-1925",
    "British Grand Prix": "gb-1948",
    "Canadian Grand Prix": "ca-1978",
    "Chinese Grand Prix": "cn-2004",
    "Dutch Grand Prix": "nl-1948",
    "Emilia Romagna Grand Prix": "it-1953",
    "French Grand Prix": "fr-1969",
    "Hungarian Grand Prix": "hu-1986",
    "Italian Grand Prix": "it-1922",
    "Japanese Grand Prix": "jp-1962",
    "Las Vegas Grand Prix": "us-2023",
    "Malaysian Grand Prix": "my-1999",
    "Mexico City Grand Prix": "mx-1962",
    "Miami Grand Prix": "us-2022",
    "Monaco Grand Prix": "mc-1929",
    "Portuguese Grand Prix": "pt-2008",
    "Qatar Grand Prix": "qa-2004",
    "Russian Grand Prix": "ru-2014",
    "Saudi Arabian Grand Prix": "sa-2021",
    "Singapore Grand Prix": "sg-2008",
    "Spanish Grand Prix": "es-1991",
    "Spanish Grand Prix (Madrid)": "es-2026",
    "Styrian Grand Prix": "at-1969",
    "São Paulo Grand Prix": "br-1940",
    "Turkish Grand Prix": "tr-2005",
    "United States Grand Prix": "us-2012",
}

# Circuits with 60 km/h pit lane speed limit (all others are 80 km/h)
PIT_SPEED_60 = {
    "Monaco Grand Prix",
    "Singapore Grand Prix",
    "Dutch Grand Prix",
    "Australian Grand Prix",
}

# Canvas dimensions for clean SVG aspect ratio
VIEWBOX_W = 760.0
VIEWBOX_H = 440.0
PAD_X = 76.0
PAD_TOP = 64.0
PAD_BOTTOM = 62.0


def resample_closed_loop(pts: np.ndarray, n_samples: int = 240) -> np.ndarray:
    """Resamples a closed 2D loop uniformly by arc length, preserving index 0 (Start/Finish)."""
    if np.linalg.norm(pts[0] - pts[-1]) > 1e-9:
        pts = np.vstack([pts, pts[0]])
    segs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(segs, axis=1)
    keep = seg_lens > 1e-12
    pts = np.vstack([pts[:-1][keep], pts[0]])
    seg_lens = seg_lens[keep]
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = cum[-1]
    target_s = np.linspace(0.0, total_len, n_samples, endpoint=False)
    xs = np.interp(target_s, cum, pts[:, 0])
    ys = np.interp(target_s, cum, pts[:, 1])
    return np.column_stack([xs, ys])


def fit_to_viewbox(coords: list[list[float]]) -> tuple[np.ndarray, bool]:
    """
    Projects (lon, lat) with cosine-latitude scaling into SVG viewBox coordinates.
    Returns (resampled_points_240x2, is_clockwise_in_svg).
    """
    arr = np.asarray(coords, dtype=np.float64)
    lon = arr[:, 0]
    lat = arr[:, 1]
    lat0 = float(np.mean(lat))
    x = (lon - float(np.mean(lon))) * math.cos(math.radians(lat0))
    y = -(lat - lat0)  # Flip latitude so North is up in SVG

    raw = np.column_stack([x, y])
    pts = resample_closed_loop(raw, n_samples=240)

    # Rotate subtly only if tall & narrow (aspect > 1.35 vertical) so every track fills landscape well
    min_x, max_x = pts[:, 0].min(), pts[:, 0].max()
    min_y, max_y = pts[:, 1].min(), pts[:, 1].max()
    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)

    avail_w = VIEWBOX_W - 2.0 * PAD_X
    avail_h = VIEWBOX_H - PAD_TOP - PAD_BOTTOM
    scale = min(avail_w / span_x, avail_h / span_y)

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    target_cx = VIEWBOX_W * 0.5
    target_cy = PAD_TOP + avail_h * 0.5

    pts_svg = np.empty_like(pts)
    pts_svg[:, 0] = (pts[:, 0] - cx) * scale + target_cx
    pts_svg[:, 1] = (pts[:, 1] - cy) * scale + target_cy

    # Signed shoelace area in SVG coords (y down): area > 0 => clockwise visually
    x0 = pts_svg[:, 0]
    y0 = pts_svg[:, 1]
    area = 0.5 * float(np.sum(x0 * np.roll(y0, -1) - np.roll(x0, -1) * y0))
    is_cw = area > 0.0
    return pts_svg, is_cw


def _unit_normals(pts: np.ndarray, inward_sign: float) -> tuple[np.ndarray, np.ndarray]:
    """Computes smooth unit tangents and inward-pointing unit normals along a closed loop."""
    n = len(pts)
    prev_p = np.roll(pts, 2, axis=0)
    next_p = np.roll(pts, -2, axis=0)
    tang = next_p - prev_p
    norms = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = tang / np.maximum(norms, 1e-9)
    # Right-hand normal in SVG (y down): (-ty, tx). For CW loop, right-hand normal points inward!
    nrm = np.column_stack([-tang[:, 1], tang[:, 0]]) * inward_sign
    return tang, nrm


def build_pit_lane(pts: np.ndarray, is_cw: bool) -> dict:
    """
    Constructs a clean, non-overlapping parallel pit lane along the Start/Finish straight
    (indices wrapping across 0: entry at ~91.5% lap -> pit boxes at 0% -> exit at ~8.5% lap).
    Chooses the side (inward vs. outward) that maximizes clearance from the rest of the track!
    """
    n = len(pts)
    n_pre = 20   # ~8.3% before Start/Finish (Pit Entry)
    n_post = 20  # ~8.3% after Start/Finish (Pit Exit)
    idxs = [(i % n) for i in range(-n_pre, n_post + 1)]
    m = len(idxs)

    # Test both normal signs (+1 and -1) and pick whichever side has more open space away from other corners
    other_mask = np.ones(n, dtype=bool)
    for k in range(-n_pre - 6, n_post + 7):
        other_mask[k % n] = False
    other_pts = pts[other_mask]

    best_sign = 1.0 if is_cw else -1.0
    best_clearance = -1.0
    for cand_sign in (1.0 if is_cw else -1.0, -1.0 if is_cw else 1.0):
        _, nrm = _unit_normals(pts, cand_sign)
        mid_pts = pts[idxs[6:-6]] + 18.0 * nrm[idxs[6:-6]]
        # Keep inside canvas bounds too
        margin_pen = 0.0
        if (
            mid_pts[:, 0].min() < 26
            or mid_pts[:, 0].max() > VIEWBOX_W - 26
            or mid_pts[:, 1].min() < 46
            or mid_pts[:, 1].max() > VIEWBOX_H - 48
        ):
            margin_pen = -50.0
        dists = np.linalg.norm(mid_pts[:, None, :] - other_pts[None, :, :], axis=2)
        min_d = float(dists.min()) + margin_pen
        # Slight preference (+4px) for infield side when both sides are completely clear
        if cand_sign == (1.0 if is_cw else -1.0):
            min_d += 4.0
        if min_d > best_clearance:
            best_clearance = min_d
            best_sign = cand_sign

    tang, nrm = _unit_normals(pts, best_sign)
    # Smooth taper: 0 at entry/exit -> full offset (16px) across pit boxes
    offset_mag = 16.5
    pit_pts = []
    for k, idx in enumerate(idxs):
        u = k / (m - 1)
        if u < 0.22:
            w = 0.5 * (1.0 - math.cos(math.pi * (u / 0.22)))
        elif u > 0.78:
            w = 0.5 * (1.0 - math.cos(math.pi * ((1.0 - u) / 0.22)))
        else:
            w = 1.0
        p = pts[idx] + (offset_mag * w) * nrm[idx]
        pit_pts.append([round(float(p[0]), 2), round(float(p[1]), 2)])

    # Compute label anchor points slightly offset away from track for clean readability
    entry_idx = idxs[0]
    exit_idx = idxs[-1]
    sf_idx = 0
    mid_pit = pit_pts[m // 2]

    return {
        "pit_pts": pit_pts,
        "pit_entry": [round(float(pts[entry_idx, 0]), 2), round(float(pts[entry_idx, 1]), 2)],
        "pit_exit": [round(float(pts[exit_idx, 0]), 2), round(float(pts[exit_idx, 1]), 2)],
        "pit_entry_label_dir": [round(float(nrm[entry_idx, 0]), 3), round(float(nrm[entry_idx, 1]), 3)],
        "pit_exit_label_dir": [round(float(nrm[exit_idx, 0]), 3), round(float(nrm[exit_idx, 1]), 3)],
        "sf_pt": [round(float(pts[sf_idx, 0]), 2), round(float(pts[sf_idx, 1]), 2)],
        "sf_tang": [round(float(tang[sf_idx, 0]), 3), round(float(tang[sf_idx, 1]), 3)],
        "sf_norm": [round(float(nrm[sf_idx, 0]), 3), round(float(nrm[sf_idx, 1]), 3)],
        "pit_mid": mid_pit,
    }


def main() -> None:
    print("Downloading MIT-licensed F1 circuit GeoJSON...")
    req = urllib.request.Request(GEOJSON_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        gj = json.loads(resp.read().decode("utf-8"))

    by_id = {f["properties"]["id"]: f for f in gj["features"]}
    meta_df = pd.read_csv(CIRCUIT_META_CSV)

    out: dict[str, dict] = {}
    for gp in sorted(meta_df["GrandPrix"].unique()):
        cid = GP_TO_GEOJSON_ID[gp]
        feat = by_id[cid]
        props = feat["properties"]
        coords = feat["geometry"]["coordinates"]

        pts_svg, is_cw = fit_to_viewbox(coords)
        pit_geom = build_pit_lane(pts_svg, is_cw)

        # Direction arrow markers at 3 evenly spaced spots (S1, S2, S3)
        tang_all, _ = _unit_normals(pts_svg, 1.0)
        arrow_idxs = [42, 120, 196]
        arrows = [
            {
                "x": round(float(pts_svg[i, 0]), 2),
                "y": round(float(pts_svg[i, 1]), 2),
                "tx": round(float(tang_all[i, 0]), 3),
                "ty": round(float(tang_all[i, 1]), 3),
            }
            for i in arrow_idxs
        ]

        out[gp] = {
            "id": cid,
            "circuit_name": str(props.get("Name", gp)),
            "location": str(props.get("Location", "")),
            "length_m": int(props.get("length", 5000)),
            "altitude_m": int(props.get("altitude", 0)),
            "first_gp": int(props.get("firstgp", 2000)),
            "pit_speed_kmh": 60 if gp in PIT_SPEED_60 else 80,
            "direction": "Clockwise" if is_cw else "Counter-clockwise",
            "viewbox": [int(VIEWBOX_W), int(VIEWBOX_H)],
            "track_pts": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts_svg],
            "arrows": arrows,
            **pit_geom,
        }

    OUTPUT_JSON.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    size_kb = OUTPUT_JSON.stat().st_size / 1024.0
    print(f"Saved {len(out)} circuit vector geometries to {OUTPUT_JSON} ({size_kb:.1f} KB).")


if __name__ == "__main__":
    main()
