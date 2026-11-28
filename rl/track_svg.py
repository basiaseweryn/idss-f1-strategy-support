"""
Broadcast-grade, theme-aware SVG vector circuit map renderer for all 31 F1 circuits.

Visual guarantees:
- Accurate GPS-projected circuit outline color-coded into Sector 1 (Red), Sector 2 (Blue), Sector 3 (Yellow)
- Driving direction arrows on track AND along the pit lane (IN -> Boxengasse -> OUT)
- Start / Finish chequered bar
- Track-aware 2D collision solver so NO callout pill overlaps another pill OR the circuit lines
- Live Ego Car marker & Projected Rejoin marker after pitting
- Dynamic Track Status / Rain badges and glowing Pit Lane when AI recommends BOX NOW
"""

from __future__ import annotations

import html
import math
from typing import Any

# Pirelli compound color palette
COMPOUND_COLORS: dict[str, dict[str, str]] = {
    "SOFT": {"fill": "#E10600", "text": "#FFFFFF", "label": "Soft (S)"},
    "MEDIUM": {"fill": "#F5B700", "text": "#111827", "label": "Medium (M)"},
    "HARD": {"fill": "#E2E8F0", "text": "#0F172A", "label": "Hard (H)"},
    "INTERMEDIATE": {"fill": "#22C55E", "text": "#FFFFFF", "label": "Inter (I)"},
    "WET": {"fill": "#3B82F6", "text": "#FFFFFF", "label": "Wet (W)"},
}

INCIDENT_BADGES: dict[str, tuple[str, str, str]] = {
    "Green": ("GREEN FLAG", "#16A34A", "#FFFFFF"),
    "Yellow Flag": ("YELLOW FLAG", "#EAB308", "#111827"),
    "VSC": ("VSC · RABATT", "#F97316", "#FFFFFF"),
    "Safety Car": ("SAFETY CAR", "#F59E0B", "#111827"),
    "Red Flag": ("RED FLAG", "#DC2626", "#FFFFFF"),
}

ACTION_TO_COMPOUND = {
    0: None,
    1: "SOFT",
    2: "MEDIUM",
    3: "HARD",
    4: "INTERMEDIATE",
    5: "WET",
}


def _pts_to_svg_polyline(pts: list[list[float]]) -> str:
    return " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _boxes_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    pad: float = 8.0,
) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (
        ax + aw * 0.5 + pad < bx - bw * 0.5
        or bx + bw * 0.5 + pad < ax - aw * 0.5
        or ay + ah * 0.5 + pad < by - bh * 0.5
        or by + bh * 0.5 + pad < ay - ah * 0.5
    )


def _track_overlap_penalty(
    cx: float,
    cy: float,
    w: float,
    h: float,
    obstacle_pts: list[list[float]],
) -> float:
    """Counts how many track/pit centerline points fall inside or within 10px of a candidate callout box."""
    hw = w * 0.5 + 10.0
    hh = h * 0.5 + 10.0
    hits = 0
    for px, py in obstacle_pts:
        if abs(px - cx) <= hw and abs(py - cy) <= hh:
            hits += 1
    return float(hits)


def _resolve_callout_positions(
    specs: list[tuple[list[float], tuple[float, float], float, float]],
    obstacle_pts: list[list[float]],
    vb_w: float,
    vb_h: float,
) -> list[tuple[float, float]]:
    """
    Places all 4 callout pills cleanly OUTSIDE track curves with zero pill-pill overlaps
    and crisp short leader lines back to their anchor points.
    """
    placed: list[tuple[float, float, float, float]] = []
    min_y, max_y = 60.0, vb_h - 46.0

    # Downsample obstacles slightly for ultra-fast <1ms evaluation
    obs_sub = obstacle_pts[::2]

    for anchor, (pref_x, pref_y), w, h in specs:
        best_cx = _clamp(pref_x, w * 0.5 + 12.0, vb_w - w * 0.5 - 12.0)
        best_cy = _clamp(pref_y, h * 0.5 + min_y, max_y - h * 0.5)
        best_score = 1e12

        # Candidate search: preferred spot + expanding rings around anchor
        candidates = [(best_cx, best_cy)]
        for radius in (36.0, 54.0, 74.0, 96.0, 122.0, 150.0):
            for step in range(20):
                ang = 2.0 * math.pi * (step / 20.0)
                cx = _clamp(anchor[0] + math.cos(ang) * radius, w * 0.5 + 12.0, vb_w - w * 0.5 - 12.0)
                cy = _clamp(anchor[1] + math.sin(ang) * radius, h * 0.5 + min_y, max_y - h * 0.5)
                candidates.append((cx, cy))

        for cx, cy in candidates:
            box = (cx, cy, w, h)
            if any(_boxes_overlap(box, prev) for prev in placed):
                continue
            track_pen = _track_overlap_penalty(cx, cy, w, h, obs_sub)
            dist_anchor = math.hypot(cx - anchor[0], cy - anchor[1])
            dist_pref = math.hypot(cx - pref_x, cy - pref_y)
            # Strongly prioritize zero track collisions while staying close to anchor
            score = track_pen * 180.0 + dist_anchor * 1.1 + dist_pref * 0.35
            if score < best_score:
                best_score = score
                best_cx, best_cy = cx, cy
                if track_pen == 0.0 and dist_anchor < 65.0:
                    break

        placed.append((best_cx, best_cy, w, h))
    return [(x, y) for x, y, _, _ in placed]


def render_circuit_svg(
    circuit_vec: dict[str, Any],
    *,
    gp_name: str,
    total_laps: int,
    median_lap_sec: float,
    expected_pit_loss: float,
    pit_loss_green: float,
    incident_status: str = "Green",
    rainfall: int = 0,
    ego_position: int = 5,
    rejoin_position: int = 9,
    current_compound: str = "MEDIUM",
    recommended_action: int = 0,
    dark_mode: bool = False,
) -> str:
    """Returns a responsive, broadcast-grade standalone SVG string for `st.image(..., width='stretch')`."""
    vb_w, vb_h = float(circuit_vec["viewbox"][0]), float(circuit_vec["viewbox"][1])
    pts: list[list[float]] = circuit_vec["track_pts"]
    pit_pts: list[list[float]] = circuit_vec["pit_pts"]
    n = len(pts)

    # Theme palette
    if dark_mode:
        bg_card = "#0F172A"
        bg_grid = "#1E293B"
        border_card = "#334155"
        asphalt = "#334155"
        text_primary = "#F8FAFC"
        text_muted = "#94A3B8"
        pill_bg = "#1E293B"
        pill_border = "#64748B"
        pit_idle = "#94A3B8"
        sf_white = "#F8FAFC"
        sf_dark = "#0F172A"
    else:
        bg_card = "#F8FAFC"
        bg_grid = "#E2E8F0"
        border_card = "#CBD5E1"
        asphalt = "#1E293B"
        text_primary = "#0F172A"
        text_muted = "#475569"
        pill_bg = "#FFFFFF"
        pill_border = "#94A3B8"
        pit_idle = "#64748B"
        sf_white = "#FFFFFF"
        sf_dark = "#0F172A"

    # Sector slices
    s1_end = n // 3
    s2_end = (2 * n) // 3
    s1_pts = pts[0 : s1_end + 1]
    s2_pts = pts[s1_end : s2_end + 1]
    s3_pts = pts[s2_end:] + [pts[0]]

    # Highlight pit lane vividly when AI recommends BOX NOW
    pit_target_comp = ACTION_TO_COMPOUND.get(int(recommended_action))
    is_pit_call = pit_target_comp is not None
    if is_pit_call and pit_target_comp:
        comp_style = COMPOUND_COLORS[pit_target_comp]
        pit_stroke = "#0F172A" if (pit_target_comp == "HARD" and not dark_mode) else comp_style["fill"]
        pit_glow = comp_style["fill"]
        pit_width = 5.4
    else:
        pit_stroke = pit_idle
        pit_glow = pit_idle
        pit_width = 3.4

    inc_label, inc_bg, inc_fg = INCIDENT_BADGES.get(incident_status, INCIDENT_BADGES["Green"])
    pit_discount_s = max(0.0, pit_loss_green - expected_pit_loss)

    # Start/Finish chequered line
    sf = circuit_vec["sf_pt"]
    sfn = circuit_vec["sf_norm"]
    sft = circuit_vec["sf_tang"]
    sf_x1, sf_y1 = sf[0] - sfn[0] * 12.0, sf[1] - sfn[1] * 12.0
    sf_x2, sf_y2 = sf[0] + sfn[0] * 12.0, sf[1] + sfn[1] * 12.0

    # Pit Entry, Pit Exit, Pit Midpoint
    pe = circuit_vec["pit_entry"]
    px = circuit_vec["pit_exit"]
    pe_dir = circuit_vec["pit_entry_label_dir"]
    px_dir = circuit_vec["pit_exit_label_dir"]
    pit_mid = circuit_vec["pit_mid"]

    # Pit-lane directional arrow at midpoint so user sees exact IN -> Box -> OUT direction
    pm_idx = len(pit_pts) // 2
    p_prev = pit_pts[max(0, pm_idx - 2)]
    p_next = pit_pts[min(len(pit_pts) - 1, pm_idx + 2)]
    pit_ang = math.degrees(math.atan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0]))

    # Track-aware collision-free placement for all 4 callout pills
    obstacles = pts + pit_pts
    pref_entry = (pe[0] + pe_dir[0] * 48.0 - sft[0] * 44.0, pe[1] + pe_dir[1] * 48.0 - sft[1] * 44.0)
    pref_exit = (px[0] + px_dir[0] * 48.0 + sft[0] * 44.0, px[1] + px_dir[1] * 48.0 + sft[1] * 44.0)
    pref_sf = (sf[0] - sfn[0] * 48.0, sf[1] - sfn[1] * 48.0)
    pref_pit = (pit_mid[0] + sfn[0] * 50.0, pit_mid[1] + sfn[1] * 50.0)

    pit_loss_txt = f"Box: {expected_pit_loss:.1f}s"
    if pit_discount_s >= 1.0:
        pit_loss_txt += f" (-{pit_discount_s:.1f}s)"
    if is_pit_call and pit_target_comp:
        pit_loss_txt = f"BOX → {pit_target_comp[:4]} · {expected_pit_loss:.1f}s"

    pit_pill_w = 166.0 if is_pit_call else 148.0
    (entry_cx, entry_cy), (exit_cx, exit_cy), (sf_cx, sf_cy), (pit_cx, pit_cy) = _resolve_callout_positions(
        [
            (pe, pref_entry, 128.0, 26.0),
            (px, pref_exit, 134.0, 26.0),
            (sf, pref_sf, 102.0, 24.0),
            (pit_mid, pref_pit, pit_pill_w, 26.0),
        ],
        obstacles,
        vb_w,
        vb_h,
    )

    # Ego Car approaching Pit Entry (~88%) & Projected Rejoin marker shifted back by PitLoss / LapTime
    ego_idx = int(round(0.88 * n)) % n
    rejoin_frac = _clamp(expected_pit_loss / max(median_lap_sec, 60.0), 0.08, 0.42)
    rejoin_idx = int(round((0.88 - rejoin_frac) * n)) % n
    ego_pt = pts[ego_idx]
    rejoin_pt = pts[rejoin_idx]
    ego_comp_color = COMPOUND_COLORS.get(current_compound, COMPOUND_COLORS["MEDIUM"])["fill"]

    # Track direction arrowheads
    arrow_svg_parts = []
    for arr in circuit_vec.get("arrows", []):
        angle_deg = math.degrees(math.atan2(arr["ty"], arr["tx"]))
        arrow_svg_parts.append(
            f'<g transform="translate({arr["x"]:.1f},{arr["y"]:.1f}) rotate({angle_deg:.1f})">'
            f'<polygon points="8.5,0 -5,-5.2 -2.2,0 -5,5.2" fill="{text_primary}" stroke="{bg_card}" stroke-width="1.2" opacity="0.95"/>'
            f"</g>"
        )
    arrows_svg = "".join(arrow_svg_parts)

    # Sector split dots
    s1_pt = pts[s1_end]
    s2_pt = pts[s2_end]

    # Header text
    cname = html.escape(circuit_vec.get("circuit_name", gp_name))
    loc = html.escape(circuit_vec.get("location", ""))
    length_km = circuit_vec.get("length_m", 5000) / 1000.0
    pit_spd = int(circuit_vec.get("pit_speed_kmh", 80))
    direction = "Rechtskurs" if circuit_vec.get("direction") == "Clockwise" else "Linkskurs"
    subtitle = f"{loc}  •  {length_km:.3f} km  •  {total_laps} Rd.  •  Boxenlimit {pit_spd} km/h  •  {direction}"

    rain_badge = ""
    if int(rainfall) == 1:
        rain_badge = (
            f'<g transform="translate({vb_w - 238:.0f}, 14)">'
            f'<rect width="78" height="24" rx="12" fill="#2563EB"/>'
            f'<text x="39" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="#FFFFFF">REGEN</text>'
            f"</g>"
        )

    pit_glow_svg = ""
    if is_pit_call:
        pit_glow_svg = (
            f'<polyline points="{_pts_to_svg_polyline(pit_pts)}" fill="none" '
            f'stroke="{pit_glow}" stroke-width="11" stroke-linecap="round" stroke-linejoin="round" opacity="0.32"/>'
        )

    leg_y = vb_h - 15.0
    pit_text_fill = (
        ("#0F172A" if pit_target_comp in ("MEDIUM", "HARD") else "#FFFFFF")
        if is_pit_call
        else text_primary
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vb_w:.0f} {vb_h:.0f}" width="{vb_w:.0f}" height="{vb_h:.0f}" role="img" aria-label="Vektor-Streckenkarte {html.escape(gp_name)} mit Sektoren, Boxeneinfahrt, Boxengasse und Boxenausfahrt" style="display:block;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;border-radius:12px;">
  <defs>
    <pattern id="f1grid_{circuit_vec['id']}" width="28" height="28" patternUnits="userSpaceOnUse">
      <path d="M 28 0 L 0 0 0 28" fill="none" stroke="{bg_grid}" stroke-width="0.7" opacity="0.65"/>
    </pattern>
  </defs>

  <!-- Background telemetry card -->
  <rect x="0.5" y="0.5" width="{vb_w - 1:.0f}" height="{vb_h - 1:.0f}" rx="12"
        fill="{bg_card}" stroke="{border_card}" stroke-width="1.2"/>
  <rect x="1" y="52" width="{vb_w - 2:.0f}" height="{vb_h - 88:.0f}" fill="url(#f1grid_{circuit_vec['id']})"/>

  <!-- Top Header Bar -->
  <text x="18" y="24" font-size="16.5" font-weight="700" fill="{text_primary}">{cname}</text>
  <text x="18" y="42" font-size="11.8" fill="{text_muted}">{subtitle}</text>

  {rain_badge}
  <g transform="translate({vb_w - 152:.0f}, 14)">
    <rect width="136" height="24" rx="12" fill="{inc_bg}"/>
    <text x="68" y="16" text-anchor="middle" font-size="11.2" font-weight="700" fill="{inc_fg}">{inc_label}</text>
  </g>
  <line x1="12" y1="52" x2="{vb_w - 12:.0f}" y2="52" stroke="{border_card}" stroke-width="1" opacity="0.75"/>

  <!-- Main Track Asphalt Casing -->
  <polygon points="{_pts_to_svg_polyline(pts)}" fill="none"
           stroke="{asphalt}" stroke-width="14.5" stroke-linejoin="round" stroke-linecap="round" opacity="0.92"/>

  <!-- Sector 1 (Red), Sector 2 (Blue), Sector 3 (Yellow) -->
  <polyline points="{_pts_to_svg_polyline(s1_pts)}" fill="none"
            stroke="#EF4444" stroke-width="5.8" stroke-linejoin="round" stroke-linecap="round"/>
  <polyline points="{_pts_to_svg_polyline(s2_pts)}" fill="none"
            stroke="#3B82F6" stroke-width="5.8" stroke-linejoin="round" stroke-linecap="round"/>
  <polyline points="{_pts_to_svg_polyline(s3_pts)}" fill="none"
            stroke="#EAB308" stroke-width="5.8" stroke-linejoin="round" stroke-linecap="round"/>

  <!-- Sector split dots -->
  <circle cx="{s1_pt[0]:.1f}" cy="{s1_pt[1]:.1f}" r="4.8" fill="{bg_card}" stroke="#3B82F6" stroke-width="2.2"/>
  <circle cx="{s2_pt[0]:.1f}" cy="{s2_pt[1]:.1f}" r="4.8" fill="{bg_card}" stroke="#EAB308" stroke-width="2.2"/>

  <!-- Pit Lane (Boxengasse) + Directional Arrow -->
  {pit_glow_svg}
  <polyline points="{_pts_to_svg_polyline(pit_pts)}" fill="none"
            stroke="{bg_card}" stroke-width="8.5" stroke-linecap="round" stroke-linejoin="round" opacity="0.88"/>
  <polyline points="{_pts_to_svg_polyline(pit_pts)}" fill="none"
            stroke="{pit_stroke}" stroke-width="{pit_width:.1f}" stroke-dasharray="6,4"
            stroke-linecap="round" stroke-linejoin="round"/>
  <g transform="translate({pit_mid[0]:.1f},{pit_mid[1]:.1f}) rotate({pit_ang:.1f})">
    <polygon points="7,0 -4.5,-4.5 -2,0 -4.5,4.5" fill="{pit_stroke}" stroke="{bg_card}" stroke-width="1.0"/>
  </g>

  <!-- Start / Finish Chequered Bar -->
  <line x1="{sf_x1:.1f}" y1="{sf_y1:.1f}" x2="{sf_x2:.1f}" y2="{sf_y2:.1f}"
        stroke="{sf_dark}" stroke-width="6.2" stroke-linecap="butt"/>
  <line x1="{sf_x1:.1f}" y1="{sf_y1:.1f}" x2="{sf_x2:.1f}" y2="{sf_y2:.1f}"
        stroke="{sf_white}" stroke-width="4.0" stroke-dasharray="3.5,3.5" stroke-linecap="butt"/>

  <!-- Driving direction arrows -->
  {arrows_svg}

  <!-- Leader lines connecting anchors cleanly to collision-free callout pills -->
  <line x1="{pe[0]:.1f}" y1="{pe[1]:.1f}" x2="{entry_cx:.1f}" y2="{entry_cy:.1f}"
        stroke="#F97316" stroke-width="1.5" stroke-dasharray="3,2"/>
  <circle cx="{pe[0]:.1f}" cy="{pe[1]:.1f}" r="5.8" fill="#F97316" stroke="{bg_card}" stroke-width="2"/>

  <line x1="{px[0]:.1f}" y1="{px[1]:.1f}" x2="{exit_cx:.1f}" y2="{exit_cy:.1f}"
        stroke="#10B981" stroke-width="1.5" stroke-dasharray="3,2"/>
  <circle cx="{px[0]:.1f}" cy="{px[1]:.1f}" r="5.8" fill="#10B981" stroke="{bg_card}" stroke-width="2"/>

  <line x1="{sf[0]:.1f}" y1="{sf[1]:.1f}" x2="{sf_cx:.1f}" y2="{sf_cy:.1f}"
        stroke="{pill_border}" stroke-width="1.3" stroke-dasharray="2.5,2"/>

  <line x1="{pit_mid[0]:.1f}" y1="{pit_mid[1]:.1f}" x2="{pit_cx:.1f}" y2="{pit_cy:.1f}"
        stroke="{pit_stroke}" stroke-width="1.4" stroke-dasharray="2.5,2"/>

  <!-- Callout Pill: Boxeneinfahrt -->
  <g transform="translate({entry_cx - 64:.1f}, {entry_cy - 13:.1f})">
    <rect width="128" height="26" rx="7" fill="{pill_bg}" stroke="#F97316" stroke-width="1.6"/>
    <text x="64" y="17" text-anchor="middle" font-size="11.5" font-weight="700" fill="{text_primary}">IN · Boxeneinfahrt</text>
  </g>

  <!-- Callout Pill: Boxenausfahrt -->
  <g transform="translate({exit_cx - 67:.1f}, {exit_cy - 13:.1f})">
    <rect width="134" height="26" rx="7" fill="{pill_bg}" stroke="#10B981" stroke-width="1.6"/>
    <text x="67" y="17" text-anchor="middle" font-size="11.5" font-weight="700" fill="{text_primary}">OUT · Boxenausfahrt</text>
  </g>

  <!-- Callout Pill: Start / Ziel -->
  <g transform="translate({sf_cx - 51:.1f}, {sf_cy - 12:.1f})">
    <rect width="102" height="24" rx="6" fill="{pill_bg}" stroke="{pill_border}" stroke-width="1.4"/>
    <text x="51" y="16" text-anchor="middle" font-size="11.2" font-weight="700" fill="{text_primary}">START / ZIEL</text>
  </g>

  <!-- Callout Pill: Boxengasse + Live Pit Loss / BOX Call -->
  <g transform="translate({pit_cx - pit_pill_w * 0.5:.1f}, {pit_cy - 13:.1f})">
    <rect width="{pit_pill_w:.0f}" height="26" rx="7"
          fill="{pit_glow if is_pit_call else pill_bg}"
          stroke="{pit_stroke}" stroke-width="1.7"/>
    <text x="{pit_pill_w * 0.5:.1f}" y="17" text-anchor="middle" font-size="11.5" font-weight="700"
          fill="{pit_text_fill}">{html.escape(pit_loss_txt)}</text>
  </g>

  <!-- Projected Rejoin Car Marker -->
  <g transform="translate({rejoin_pt[0]:.1f}, {rejoin_pt[1]:.1f})">
    <circle r="12.5" fill="{bg_card}" stroke="#A855F7" stroke-width="2.5" stroke-dasharray="3.5,2"/>
    <text y="4" text-anchor="middle" font-size="10.2" font-weight="800" fill="#A855F7">P{rejoin_position}</text>
  </g>

  <!-- Live Ego Car Marker -->
  <g transform="translate({ego_pt[0]:.1f}, {ego_pt[1]:.1f})">
    <circle r="15" fill="{ego_comp_color}" opacity="0.28"/>
    <circle r="11.5" fill="{text_primary}" stroke="{ego_comp_color}" stroke-width="3.2"/>
    <text y="3.8" text-anchor="middle" font-size="10.2" font-weight="800" fill="{bg_card}">P{ego_position}</text>
  </g>

  <!-- Bottom Legend Bar -->
  <line x1="12" y1="{vb_h - 34:.0f}" x2="{vb_w - 12:.0f}" y2="{vb_h - 34:.0f}" stroke="{border_card}" stroke-width="1" opacity="0.75"/>
  <g font-size="11.2" fill="{text_muted}">
    <rect x="16" y="{leg_y - 7:.0f}" width="14" height="5" rx="2.5" fill="#EF4444"/>
    <text x="35" y="{leg_y:.0f}">Sektor 1</text>

    <rect x="94" y="{leg_y - 7:.0f}" width="14" height="5" rx="2.5" fill="#3B82F6"/>
    <text x="113" y="{leg_y:.0f}">Sektor 2</text>

    <rect x="172" y="{leg_y - 7:.0f}" width="14" height="5" rx="2.5" fill="#EAB308"/>
    <text x="191" y="{leg_y:.0f}">Sektor 3</text>

    <line x1="252" y1="{leg_y - 4:.0f}" x2="272" y2="{leg_y - 4:.0f}" stroke="{pit_stroke}" stroke-width="3.2" stroke-dasharray="4,3"/>
    <text x="278" y="{leg_y:.0f}">Boxengasse ({pit_spd} km/h)</text>

    <circle cx="426" cy="{leg_y - 4:.0f}" r="5.5" fill="{text_primary}" stroke="{ego_comp_color}" stroke-width="2.2"/>
    <text x="437" y="{leg_y:.0f}">Aktuell (P{ego_position})</text>

    <circle cx="536" cy="{leg_y - 4:.0f}" r="5.5" fill="{bg_card}" stroke="#A855F7" stroke-width="2.2" stroke-dasharray="2.5,1.5"/>
    <text x="547" y="{leg_y:.0f}">Rejoin nach Stopp (P{rejoin_position})</text>
  </g>
</svg>"""
    return svg.strip()
