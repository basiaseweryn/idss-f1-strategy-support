"""
Model confidence and short explanation of a DQN recommendation.

Confidence (how much can the recommendation be trusted):
  * decision probability: softmax of the Q-values of the valid actions, summed per decision class
    ("stay out" vs "pit now"), with a temperature `tau` fitted on validation states so that the probability matches
    how often an independently trained DQN (another seed) takes the same decision;
  * vote: how many of the trained DQNs (seeds) take the same decision in the same state.
  The Q-margin (best pit action minus "stay out", in reward units) is also reported.

Explanation (why this action and not the other):
  * counterfactual rollouts in the simulator: from the current state, take the chosen action, then follow the
    policy until the flag; same for the alternative action. The two projected finishing positions are compared;
  * occlusion: the observation is split in groups (tyres, gaps, rejoin traffic, ...); each group is replaced by a
    reference value (mean over validation states) and the change in the Q-gap between the two actions says which
    group drives the decision.
  Both are approximations of what the network does, not a proof: the text says "the model's estimate".

    python explain.py --sim nn --runs dqn_nn_rj_s0_s0 dqn_nn_rj_s1_s1 ...    # fits tau + reference state -> app/models
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

import env_v2 as ev
from paths import MODELS

CARD_PATH = MODELS / "confidence_card.json"

# observation indices (see env_v2.F1StrategyEnvV2._obs) grouped by meaning
GROUPS = {
    "tyres": [6, 7, 8, 9, 10, 11, 12, 24, 25],            # compound, age, pace lost on the current stint
    "stops_rule": [13, 14, 15, 16, 17],                   # stops made, compounds used, two-compound rule
    "gaps": [18, 19, 20, 21, 22, 23],                     # gap ahead / behind and their trend
    "rejoin": [40, 41, 42, 43],                           # estimated rejoin position, gap, traffic, places lost
    "track_status": [26, 27, 28, 29, 30, 35, 36],         # green/yellow/VSC/SC/red, cost of a stop
    "weather": [31, 32, 33, 34],
    "race_stage": [0, 1, 2],
    "position": [3, 4, 5, 37, 38, 39],                    # position, grid, overtaking difficulty, rivals' stops
}


# --------------------------------------------------------------------------------------
# Q-values, decision classes
# --------------------------------------------------------------------------------------
def q_values(model, obs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model.q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()


def valid_actions(env) -> list[int]:
    return [0] + ([1, 2, 3] if env.action_valid(1) else [])


def decision_class(action: int) -> str:
    return "stay" if action == 0 else "pit"


def class_probs(q: np.ndarray, valid: list[int], tau: float) -> dict[str, float]:
    z = np.array([q[a] for a in valid]) / max(tau, 1e-6)
    p = np.exp(z - z.max())
    p /= p.sum()
    out = {"stay": 0.0, "pit": 0.0}
    for a, pa in zip(valid, p):
        out[decision_class(a)] += float(pa)
    return out


def best_action(q: np.ndarray, valid: list[int]) -> int:
    return max(valid, key=lambda a: q[a])


# --------------------------------------------------------------------------------------
# Confidence
# --------------------------------------------------------------------------------------
def assess(env, models: list, primary: int, tau: float) -> dict:
    """Confidence of the decision of models[primary] in the current state of `env` (vote over all `models`)."""
    obs, valid = env._obs(), valid_actions(env)
    q = q_values(models[primary], obs)
    a = best_action(q, valid)
    cls = decision_class(a)
    probs = class_probs(q, valid, tau)
    votes = sum(decision_class(best_action(q_values(m, obs), valid)) == cls for m in models)
    pit_q = max((q[x] for x in valid if x > 0), default=None)
    margin = None if pit_q is None else float(abs(pit_q - q[0]))
    return dict(decision=cls, probability=probs[cls], votes=int(votes), n_models=len(models), q_margin=margin)


# --------------------------------------------------------------------------------------
# Explanation
# --------------------------------------------------------------------------------------
def _rollout(env, model, first_action: int) -> tuple[int, list, float]:
    """Projected final position, stops and race time if `first_action` is taken now and the policy plays afterwards."""
    c = env.clone()
    obs, _, done, _, info = c.step(int(first_action))
    stops = [(env.t, c.compound)] if info.get("pit") else []
    while not done:
        lap = c.t
        a, _ = model.predict(c._obs(), deterministic=True)
        _, _, done, _, info = c.step(int(a))
        if info.get("pit"):
            stops.append((lap, c.compound))
    return int(info.get("final_position")), stops, float(info.get("race_time", 0.0))


def _group_effects(model, obs: np.ndarray, ref: np.ndarray, a: int, b: int) -> dict[str, float]:
    """How much of the Q-gap Q(a) - Q(b) is carried by each observation group (occlusion with the reference state)."""
    q = q_values(model, obs)
    gap = float(q[a] - q[b])
    eff = {}
    for name, idx in GROUPS.items():
        o2 = obs.copy()
        o2[idx] = ref[idx]
        q2 = q_values(model, o2)
        eff[name] = gap - float(q2[a] - q2[b])
    return eff


def _driver_text(group: str, env, chosen_stay: bool) -> str:
    """One short reason, with the numbers of the current state."""
    if group == "rejoin":
        rank, gap, traffic, lost = env._rejoin(int(env.R["inc"][min(env.t, env.T)]))
        place = int(round(rank * max(env.F - 1, 1))) + 1
        n_close = int(round(traffic * 10))
        near = f", with {n_close} car(s) within 2.5 s of the rejoin point" if n_close else ""
        if chosen_stay:
            return f"a stop now would drop the car to about P{place}{near}"
        return f"the track position after a stop stays acceptable (about P{place}{near})"
    if group == "tyres":
        stint = max(env.last_pace - env.best_pace_stint, 0.0)
        if stint < 0.05:  # would read "0.0" (e.g. live mode, which has no stint history)
            if chosen_stay:
                return f"the {env.compound.lower()} tyres (age {env.tyre_life} laps) can still do the job"
            return f"the current {env.compound.lower()} tyres (age {env.tyre_life} laps)"
        if chosen_stay:
            return f"the {env.compound.lower()} tyres (age {env.tyre_life} laps, {stint:.1f} s/lap slower than their best) can still do the job"
        return f"the {env.compound.lower()} tyres (age {env.tyre_life} laps) have lost {stint:.1f} s/lap against their best stint"
    if group == "track_status":
        inc = int(env.R["inc"][min(env.t, env.T)])
        loss = env._pit_loss(inc)
        if chosen_stay:
            return f"a stop would still cost about {loss:.0f} s under the current track status"
        return f"the current track status makes the stop cheap (about {loss:.0f} s)"
    if group == "gaps":
        if chosen_stay:
            return f"the gaps ({env.gap_a:.1f} s ahead, {env.gap_b:.1f} s behind) are worth protecting"
        return f"the gaps ({env.gap_a:.1f} s ahead, {env.gap_b:.1f} s behind) allow a stop"
    if group == "stops_rule":
        need = env._required() and not env._satisfied()
        return ("the two-compound rule is not yet satisfied" if need else
                f"{env.stops} stop(s) already made and the compound rule is satisfied")
    if group == "race_stage":
        early = env.t / env.T < 0.5
        if chosen_stay:
            return (f"lap {env.t} of {env.T}: too early for a stop to pay off" if early
                    else f"lap {env.t} of {env.T}: too few laps left for a new set to pay off")
        return f"lap {env.t} of {env.T}: enough laps left to gain from a fresh set"
    if group == "weather":
        return "the rain changes which compound is worth fitting"
    return "the current position and the grid situation"


def explain(env, models: list, primary: int, ref: np.ndarray | None) -> dict:
    """Two-line explanation of the decision of models[primary], with counterfactual finishing positions."""
    model = models[primary]
    obs, valid = env._obs(), valid_actions(env)
    q = q_values(model, obs)
    chosen = best_action(q, valid)
    if len(valid) == 1:
        return dict(lines=["No stop is possible on this lap, so the car stays out."], chosen="stay", alternative=None)
    if chosen == 0:
        alt = max((x for x in valid if x > 0), key=lambda x: q[x])
    else:
        alt = 0
    pos_c, stops_c, time_c = _rollout(env, model, chosen)
    pos_a, stops_a, time_a = _rollout(env, model, alt)
    rain = float(env.R["rain"][min(env.t, env.T)]) >= 0.5
    name = lambda x: "stay out" if x == 0 else f"pit now for the {'intermediate' if rain else ev.COMPOUND_NAMES[x - 1].lower()} tyre"
    nxt = lambda stops, first: (f", next stop lap {stops[0][0]}" if stops and first == 0 else "")
    if pos_c == pos_a:
        dt = time_a - time_c
        if abs(dt) < 1.0:
            faster = "; the two options are almost equal in race time"
        elif dt > 0:
            faster = f"; the alternative would finish {dt:.0f} s later in total"
        else:
            faster = f"; the alternative is {abs(dt):.0f} s faster in total but gives no better position"
        line1 = (f"{name(chosen).capitalize()}{nxt(stops_c, chosen)}: the simulator projects the same finish (P{pos_c}) "
                 f"if the car were to {name(alt)}{nxt(stops_a, alt)}{faster}.")
    else:
        line1 = (f"{name(chosen).capitalize()}{nxt(stops_c, chosen)}: projected finish P{pos_c}, "
                 f"against P{pos_a} if the car were to {name(alt)}{nxt(stops_a, alt)} (simulator estimate).")
    lines = [line1]
    if ref is not None:
        eff = _group_effects(model, obs, ref, chosen, alt)
        ranked = sorted(eff.items(), key=lambda kv: -kv[1])
        usable = [(g, v) for g, v in ranked if v > 0.05 and not (g == "weather" and env.R["rain"][min(env.t, env.T)] < 0.5)]
        top = [g for g, _ in usable if g != "position"][:2] or [g for g, _ in usable][:1]
        if top:
            lines.append("Main reasons for the model: " + "; ".join(_driver_text(g, env, chosen == 0) for g in top) + ".")
    return dict(lines=lines, chosen=name(chosen), alternative=name(alt), projected={"chosen": pos_c, "alternative": pos_a})


def load_card() -> dict:
    return json.loads(CARD_PATH.read_text()) if CARD_PATH.exists() else {}


# --------------------------------------------------------------------------------------
# Calibration (run once after training)
# --------------------------------------------------------------------------------------
def sample_states(sim: str, n_states: int, seed: int = 0, split: str = "val"):
    """States of validation episodes, reached by replaying the real strategy up to a random lap."""
    import advisor
    import loader
    env = loader.make_env(sim, split, seed=seed)
    rng = np.random.default_rng(seed)
    out = []
    eps = env.episodes
    while len(out) < n_states:
        ep = eps[int(rng.integers(len(eps)))]
        env.reset(options={"episode": ep})
        t = int(rng.integers(5, max(6, env.T - 4)))
        if advisor.replay_until(env, ep, t):
            continue
        out.append((env.clone(), env._obs()))
    return out


def fit_tau(states, models: list) -> tuple[float, float]:
    """tau minimising the log-loss of 'another seed takes the same decision' predicted by the softmax."""
    rows = []
    for env, obs in states:
        valid = valid_actions(env)
        qs = [q_values(m, obs) for m in models]
        cls = [decision_class(best_action(q, valid)) for q in qs]
        for k, q in enumerate(qs):
            others = [c for j, c in enumerate(cls) if j != k]
            rows.append((q, valid, cls[k], np.mean([c == cls[k] for c in others])))
    best = (1e9, None)
    for tau in np.geomspace(0.02, 5.0, 60):
        ll = 0.0
        for q, valid, c, agree in rows:
            p = min(max(class_probs(q, valid, tau)[c], 1e-4), 1 - 1e-4)
            ll += -(agree * np.log(p) + (1 - agree) * np.log(1 - p))
        ll /= len(rows)
        if ll < best[0]:
            best = (ll, float(tau))
    return best[1], best[0]


if __name__ == "__main__":
    import sys

    from stable_baselines3 import DQN

    from paths import RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True, choices=["nn", "rf"])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n_states", type=int, default=600)
    a = ap.parse_args()
    models = [DQN.load(RUNS / r / "best_model.zip", device="cpu") for r in a.runs]
    states = sample_states(a.sim, a.n_states)
    tau, ll = fit_tau(states, models)
    ref = np.mean([o for _, o in states], axis=0)
    agree = np.mean([len({decision_class(best_action(q_values(m, o), valid_actions(e))) for m in models}) == 1 for e, o in states])
    card = load_card()
    card[a.sim] = dict(tau=tau, logloss=round(ll, 4), n_states=len(states), runs=a.runs,
                       all_models_agree_share=round(float(agree), 3), reference_obs=[round(float(v), 5) for v in ref])
    CARD_PATH.write_text(json.dumps(card, indent=1))
    print(a.sim, "tau", round(tau, 3), "logloss", round(ll, 4), "share of states where all models agree", round(float(agree), 3))
    sys.exit(0)
