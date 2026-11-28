"""
Conseiller de strategie : les deux sorties du rapport, construites au-dessus du DQN entraine.

  Mode 1 (immediat) : "faut-il rentrer MAINTENANT ou dans N tours ?"  -> prochain tour d'arret recommande
                      (N = 0 : maintenant), obtenu en deroulant la politique dans le simulateur.
  Mode 2 (feuille de route) : tous les arrets restants (tour, gomme), avec replanification : on rejoue la
                      course reelle jusqu'au tour courant (un evenement reel, ex. un SC, est donc pris en compte)
                      puis on deroule a nouveau la politique.

    python advisor.py --run dqn_nn_s0 --sim nn --split val
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN

import env_v2 as ev
import pace_models as pm

from paths import RACES, RESULTS, RUNS


def replay_until(env: ev.F1StrategyEnvV2, episode, t_now: int) -> bool:
    """Remet l'environnement sur l'episode et rejoue la VRAIE strategie jusqu'au debut du tour t_now.
    Renvoie True si la course est deja finie."""
    env.reset(options={"episode": episode})
    real = dict(zip(env.E["real_pit_laps"], env.E["real_pit_compounds"]))
    done = False
    while env.t < t_now and not done:
        forced = real.get(env.t)
        _, _, done, _, _ = env.step(0, forced_compound=forced) if forced in ev.COMPOUND_NAMES else env.step(0)
    return done


def trace(env: ev.F1StrategyEnvV2, model, episode, t_now: int, who: str, incident=None) -> dict:
    """Position tour par tour + arrets, pour tracer les strategies.
    who : 'real' (vraie strategie), 'agent' (vraie strategie jusqu'a t_now puis DQN), 'one_stop' (1 arret a 44 %).
    incident : (tour, code) pour forcer un SC (3) / VSC (2) de 4 tours, applique seulement au deroule apres t_now."""
    positions, stops = {}, []
    if who == "one_stop":
        env.reset(options={"episode": episode})
        T = env.T
        done = False
        while not done:
            t = env.t
            go = t == int(round(0.44 * T)) and env.stops == 0 and env.R["rain"][t] < 0.5
            comp = next((n for n in ("HARD", "MEDIUM", "SOFT") if n != env.compound), None) if go else None
            _, _, done, _, info = env.step(ev.NAME_TO_ACTION[comp] if comp else 0)
            positions[t] = info["position"]
            if info.get("pit"):
                stops.append((t, env.compound))
        return dict(positions=positions, stops=stops, final=info["final_position"])
    replay_until(env, episode, t_now)
    for l, c in zip(env.E["real_pit_laps"], env.E["real_pit_compounds"]):
        if l < t_now:
            stops.append((l, c))
    cur = env.clone(inject_incident=incident) if incident else env
    real = dict(zip(env.E["real_pit_laps"], env.E["real_pit_compounds"]))
    done, info = False, {}
    obs = cur._obs()
    while not done:
        t = cur.t
        if who == "real":
            f = real.get(t)
            obs, _, done, _, info = cur.step(0, forced_compound=f) if f in ev.COMPOUND_NAMES else cur.step(0)
        else:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = cur.step(int(a))
        positions[t] = info["position"]
        if info.get("pit"):
            stops.append((t, cur.compound))
    return dict(positions=positions, stops=stops, final=info["final_position"])


def roadmap(env: ev.F1StrategyEnvV2, model, episode, t_now: int) -> dict:
    """Rejoue la vraie course jusqu'au debut du tour t_now, puis laisse la politique decider jusqu'a l'arrivee."""
    obs, _ = env.reset(options={"episode": episode})
    real = dict(zip(env.E["real_pit_laps"], env.E["real_pit_compounds"]))
    done = False
    while env.t < t_now and not done:
        forced = real.get(env.t)
        _, _, done, _, _ = env.step(0, forced_compound=forced if forced in ev.COMPOUND_NAMES else None) if forced else env.step(0)
    obs = env._obs()
    stops, info = [], {}
    while not done:
        lap = env.t
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(int(a))
        if info.get("pit"):
            stops.append((lap, env.compound))
    return {"stops": stops, "final_position": info.get("final_position"), "t_now": t_now}


def _rollout_from(env, model) -> tuple[list, int]:
    """Deroule la politique depuis l'etat courant de `env` (sur une copie) ; renvoie les arrets restants."""
    c = env.clone()
    obs, stops, done, info = c._obs(), [], False, {}
    while not done:
        lap = c.t
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = c.step(int(a))
        if info.get("pit"):
            stops.append((lap, c.compound))
    return stops, info.get("final_position")


def recommend(env, model) -> dict:
    """Mode 1 + mode 2 sur l'etat COURANT de l'environnement (apres reset/steps) :
      - decision immediate (rentrer maintenant, avec quelle gomme, ou rester dehors) et valeurs Q associees ;
      - N = nombre de tours avant le prochain arret recommande (0 = maintenant) ;
      - feuille de route des arrets restants (tour, gomme)."""
    import torch
    obs = env._obs()
    with torch.no_grad():
        q = model.q_net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))[0].numpy()
    valid = [0] + ([1, 2, 3] if env.action_valid(1) else [])
    best = max(valid, key=lambda a: q[a])
    stops, final = _rollout_from(env, model)
    t_now = env.t
    next_n = (stops[0][0] - t_now) if stops else None
    now = "rentrer maintenant" if next_n == 0 else "rester en piste"
    return dict(tour=t_now, decision=now, prochain_arret_dans_N_tours=next_n,
                gomme_conseillee=stops[0][1] if next_n == 0 else None,
                q_values={n: round(float(q[i]), 2) for i, n in enumerate(["rester", "SOFT", "MEDIUM", "HARD"])},
                feuille_de_route=[f"tour {l} -> {c}" for l, c in stops], position_finale_projetee=final)


def replan_demo(env, model, episode, t_now, incident=(3, "SC"), lap_offset=1) -> dict:
    """Replanification : meme situation au tour t_now, avec et sans safety car declenchee au tour suivant."""
    env.reset(options={"episode": episode})
    real = dict(zip(env.E["real_pit_laps"], env.E["real_pit_compounds"]))
    done = False
    while env.t < t_now and not done:
        f = real.get(env.t)
        _, _, done, _, _ = env.step(0, forced_compound=f) if f in ev.COMPOUND_NAMES else env.step(0)
    base = recommend(env, model)
    code, name = incident
    env2 = env.clone(inject_incident=(t_now + lap_offset, code))
    after = recommend(env2, model)
    return dict(course=f"{env.R['year']} {env.R['gp']}", pilote=env.E["driver"], tour=t_now,
                sans_evenement=base, **{f"avec_{name}_au_tour_{t_now + lap_offset}": after})


def evaluate_mode1(env, model, horizon_laps=(10, 20, 30)) -> dict:
    """Compare le prochain arret recommande au prochain arret reel (TargetNextPitLap) aux tours 10, 20, 30."""
    errs, agree_soon, n_both, n_cases = [], [], 0, 0
    for ep in env.episodes:
        env.reset(options={"episode": ep})
        E, T = env.E, env.T
        for t in horizon_laps:
            if t >= T - 3:
                continue
            real_next = next((l for l in E["real_pit_laps"] if l >= t), None)
            r = roadmap(env, model, ep, t)
            ag_next = next((l for l, _ in r["stops"]), None)
            n_cases += 1
            real_soon = real_next is not None and real_next - t <= 3
            ag_soon = ag_next is not None and ag_next - t <= 3
            agree_soon.append(real_soon == ag_soon)
            if real_next is not None and ag_next is not None:
                n_both += 1
                errs.append(abs(ag_next - real_next))
    return dict(cas=n_cases, cas_avec_arret_reel_et_agent=n_both,
                erreur_moyenne_tours_sur_prochain_arret=float(np.mean(errs)) if errs else None,
                mediane_erreur_tours=float(np.median(errs)) if errs else None,
                accord_sur_arret_dans_les_3_prochains_tours=float(np.mean(agree_soon)))


def demo(env, model, n=3, seed=0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for k in rng.permutation(len(env.episodes))[:n]:
        ep = env.episodes[k]
        env.reset(options={"episode": ep})
        t = int(rng.integers(8, max(9, env.T // 2)))
        r = roadmap(env, model, ep, t)
        out.append(dict(course=f"{env.R['year']} {env.R['gp']}", pilote=env.E["driver"], tour_courant=t,
                        prochains_arrets_recommandes=[f"tour {l} -> {c}" for l, c in r["stops"]] or ["aucun"],
                        arrets_reels=[f"tour {l} -> {c}" for l, c in zip(env.E["real_pit_laps"], env.E["real_pit_compounds"])],
                        position_finale_simulee=r["final_position"], position_finale_reelle=env.E["final_pos"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sim", default="nn", choices=["nn", "rf"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()
    races = pickle.load(open(RACES, "rb"))
    env = ev.F1StrategyEnvV2(races, pm.load_models()[args.sim], split=args.split, seed=3)
    model = DQN.load(RUNS / args.run / "best_model.zip", device="cpu")
    rng = np.random.default_rng(5)
    reps = []
    for k in rng.permutation(len(env.episodes))[:12]:
        ri, _ = env.episodes[k]
        t = int(rng.integers(12, max(13, env.races[ri]["T"] // 2)))
        try:
            reps.append(replan_demo(env, model, env.episodes[k], t))
        except Exception as e:            # episode trop court, etc.
            continue
    changed = [r for r in reps if r["sans_evenement"]["feuille_de_route"] != next(v for kk, v in r.items() if kk.startswith("avec_"))["feuille_de_route"]]
    res = dict(mode1=evaluate_mode1(env, model), exemples=demo(env, model),
               replanification=dict(cas=len(reps), feuille_de_route_modifiee_apres_SC=len(changed), details=reps[:4]))
    (RESULTS / f"advisor_{args.run}_{args.split}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
