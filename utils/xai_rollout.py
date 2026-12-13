"""On-demand counterfactual race trajectory rollout for DQN explainability."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import plotly.graph_objects as go

ROOT_DIR = Path(__file__).resolve().parents[1]
for _p in (ROOT_DIR, ROOT_DIR / "dqn_sim"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dqn_sim import explain as dqn_explain  # noqa: E402
from utils.xai_dqn import ACTIONS  # noqa: E402

CHOSEN_COLOR = "#1565C0"  # colorblind-safe blue
ALT_COLOR = "#E65100"     # colorblind-safe orange


def _trace_path(env, model, first_action: int) -> tuple[list[int], list[int], list[float], list[tuple[int, str, int]]]:
    # Clone simulator and record lap-by-lap position, cumulative race time, and pit stops
    c = env.clone()
    laps, positions, times, stops = [c.t - 1], [int(c.position)], [float(c.cum_prev)], []
    obs, _, done, _, info = c.step(int(first_action))
    pos = int(info["final_position"]) if done else int(info["position"])
    laps.append(env.t)
    positions.append(pos)
    times.append(float(c.cum_prev))
    if info.get("pit"):
        stops.append((env.t, c.compound, pos))

    while not done:
        lap = c.t
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = c.step(int(action))
        pos = int(info["final_position"]) if done else int(info["position"])
        laps.append(lap)
        positions.append(pos)
        times.append(float(c.cum_prev))
        if info.get("pit"):
            stops.append((lap, c.compound, pos))
    return laps, positions, times, stops


def build_what_if_chart(
    env, res: dict[str, Any], sim_key: str, ref_race: str, metric: str = "position",
) -> tuple[go.Figure | None, str, str]:
    # Guard blocked-pit laps and mandatory FIA Rule D stops where no free alternative exists
    if env._required() and not env._satisfied() and env.t == env.T - 1:
        return None, "", "Mandatory FIA Rule D pit stop enforced on this lap, no free stay-out alternative."
    valid = dqn_explain.valid_actions(env)
    if len(valid) <= 1:
        return None, "", "Only Stay out is legal on this lap, no counterfactual trajectory available."

    # Pick the same primary seed and chosen vs. alternative pair as explain_dqn()
    seeds = res[f"{sim_key}_seeds"] or [res[f"dqn_{sim_key}"]]
    primary = int(res["dqn_card"].get(sim_key, {}).get("primary_seed", 0))
    model = seeds[primary if primary < len(seeds) else 0]
    q_vals = dqn_explain.q_values(model, env._obs())
    chosen = dqn_explain.best_action(q_vals, valid)
    alt = max((x for x in valid if x > 0), key=lambda x: q_vals[x]) if chosen == 0 else 0
    env_rain = float(env.R["rain"][min(env.t, env.T)]) >= 0.5
    labels = ["Stay out", "Pit Intermediate", "Pit Intermediate", "Pit Intermediate"] if env_rain else ACTIONS

    c_laps, c_pos, c_times, c_stops = _trace_path(env, model, chosen)
    a_laps, a_pos, a_times, a_stops = _trace_path(env, model, alt)

    # Summarize both strategies (stops, finish position, final time gap) for both chart views
    dt_end = a_times[-1] - c_times[-1]
    dt_txt = "same time" if abs(dt_end) < 0.5 else (f"+{dt_end:.1f} s slower" if dt_end > 0 else f"{abs(dt_end):.1f} s faster")
    c_plan = ", ".join(f"L{s[0]} {s[1]}" for s in c_stops) or "no stop"
    a_plan = ", ".join(f"L{s[0]} {s[1]}" for s in a_stops) or "no stop"
    c_name = f"Chosen: {labels[chosen]} ({c_plan} · P{c_pos[-1]})"
    a_name = f"Alt: {labels[alt]} ({a_plan} · P{a_pos[-1]}, {dt_txt})"
    header = f"**{c_name}** vs. **{a_name}** - forces Lap {env.t} action, then DQN plays both to finish."

    fig = go.Figure()
    if metric == "time":
        # Positive delta means Chosen is ahead on clock (Alternative takes longer)
        dt_curve = [round(a - c, 1) for a, c in zip(a_times, c_times)]
        dt_by_lap = dict(zip(c_laps, dt_curve))
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        fig.add_trace(go.Scatter(
            x=c_laps, y=dt_curve, mode="lines", name="Time gap: Alt − Chosen (s)",
            line=dict(color="#475569", width=2.4),
            hovertemplate="Lap %{x}: %{y:+.1f} s (positive = Chosen ahead)<extra></extra>",
        ))
        for tag, stops, color, sym, pos_lbl in (
            ("Chosen", c_stops, CHOSEN_COLOR, "circle", "top center"),
            ("Alt", a_stops, ALT_COLOR, "square", "bottom center"),
        ):
            if stops:
                fig.add_trace(go.Scatter(
                    x=[s[0] for s in stops], y=[dt_by_lap[s[0]] for s in stops],
                    mode="markers+text", name=f"{tag} pit stop", cliponaxis=False,
                    marker=dict(color=color, size=9, symbol=sym, line=dict(color="white", width=1)),
                    text=[f"{tag}: L{s[0]} {s[1]}" for s in stops], textposition=pos_lbl,
                    textfont=dict(color=color, size=11),
                    hovertemplate=f"{tag} pit L%{{x}} (gap %{{y:+.1f}} s)<extra></extra>",
                ))
        pad = max(abs(min(dt_curve)), abs(max(dt_curve)), 6.0) * 0.25
        fig.update_yaxes(title="Chosen lead vs. Alternative (s)", range=[min(dt_curve) - pad, max(dt_curve) + pad])
        fig.add_annotation(x=1.0, y=0.98, xref="paper", yref="paper", text="▲ Chosen faster (ahead)", showarrow=False, xanchor="right", font=dict(color=CHOSEN_COLOR, size=11))
        fig.add_annotation(x=1.0, y=0.02, xref="paper", yref="paper", text="▼ Alternative faster (ahead)", showarrow=False, xanchor="right", font=dict(color=ALT_COLOR, size=11))
    else:
        # Plot discrete race positions as honest step curves with P1 at the top and margin padding
        for tag, name, laps, pos, stops, color, dash, sym, pos_lbl in (
            ("Chosen", c_name, c_laps, c_pos, c_stops, CHOSEN_COLOR, "solid", "circle", "top center"),
            ("Alt", a_name, a_laps, a_pos, a_stops, ALT_COLOR, "dash", "square", "bottom center"),
        ):
            fig.add_trace(go.Scatter(
                x=laps, y=pos, mode="lines", name=name,
                line=dict(color=color, width=2.5, dash=dash, shape="hv"),
                hovertemplate="Lap %{x}: P%{y}<extra>" + name + "</extra>",
            ))
            if stops:
                fig.add_trace(go.Scatter(
                    x=[s[0] for s in stops], y=[s[2] for s in stops],
                    mode="markers+text", showlegend=False, cliponaxis=False,
                    marker=dict(color=color, size=9, symbol=sym, line=dict(color="white", width=1)),
                    text=[f"{tag}: L{s[0]} {s[1]}" for s in stops], textposition=pos_lbl,
                    textfont=dict(color=color, size=11),
                    hovertemplate=f"{tag} pit %{{text}} (rejoin P%{{y}})<extra></extra>",
                ))
        y_top = max(0.3, min(c_pos + a_pos) - 1.2)
        y_bot = max(c_pos + a_pos) + 1.4
        fig.update_yaxes(title="Race Position", range=[y_bot, y_top], dtick=2)

    fig.update_layout(
        height=300, margin=dict(l=10, r=24, t=36, b=10), xaxis_title="Lap",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    caveat = (
        f"Single-seed rollout in fixed **{ref_race}** reference field "
        "(rivals do not react to your stop; future SC/VSC off by default). "
        "Can differ from Q-network expected value across training races."
    )
    return fig, header, caveat
