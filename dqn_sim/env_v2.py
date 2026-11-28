"""
Environnement gymnasium v2 : strategie d'arrets aux stands, simulateur de rythme APPRIS (NN ou RF).

Principe (voir RAPPORT_PHASE_B.md) :
  * un episode = un pilote reel d'une course reelle, repris au debut du tour 2 (etat reel apres le tour 1) ;
  * les 19-21 autres voitures rejouent leur course reelle (temps cumules reels) ; statut de piste et meteo
    sont ceux de la course reelle (ils ne dependent pas de notre pilote) ;
  * seul le pilote controle est simule : son temps au tour = mediane du peloton sur ce tour + ecart de rythme
    predit par le modele appris (gomme, age du pneu, temperature, equipe, circuit...) ; un arret ajoute la
    perte nette d'arret (table de circuit, selon vert / VSC / SC, rouge = gratuit) ;
  * position et ecarts = rang du pilote parmi les temps cumules reels des adversaires, avec une regle de
    depassement (il faut un avantage de rythme > seuil, impossible sous SC/VSC/drapeau rouge) ;
  * regle des deux gommes : ne s'applique QU'EN COURSE SECHE (si pneus pluie/inter utilises, elle est levee).

Actions (Discrete 4) : 0 = rester en piste, 1/2/3 = rentrer et monter SOFT/MEDIUM/HARD. S'il pleut, tout
arret monte des INTERMEDIAIRES. Une action invalide (arret au dernier tour, ou juste apres un arret) est
executee comme "rester en piste". Au dernier tour d'arret possible, si la regle D est exigee et non remplie,
"rester" est converti en arret vers une gomme seche pas encore utilisee.
"""
from __future__ import annotations

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import simdata as sd

from paths import MODELS
F1_POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
COMPOUND_NAMES = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
NAME_TO_ACTION = {"SOFT": 1, "MEDIUM": 2, "HARD": 3}
OBS_DIM = 44
CLIFF_PENALTY = 0.25            # s/tour par tour au-dela de l'age max vu dans les donnees (hypothese, voir rapport)


def _load_age_caps() -> dict[int, int]:
    p = MODELS / "pace_report.json"
    caps = {int(k): int(v) for k, v in json.loads(p.read_text())["age_cap_p99"].items()} if p.exists() else {}
    for c in range(1, 8):
        caps.setdefault(c, 40)
    return caps


class F1StrategyEnvV2(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, races: list[dict], pace_model, split: str = "train", seed: int = 0,
                 time_w: float = 0.0, deg_scale: float = 1.0, bunching: bool = False):
        """time_w : poids (par seconde) d'un terme de recompense 'temps gagne sur le peloton' (substitut lisse de la
        position finale) ; deg_scale : multiplicateur d'essai de l'effet de l'age du pneu (1.0 = appris des donnees)."""
        self.time_w, self.deg_scale, self.bunching = time_w, deg_scale, bunching
        super().__init__()
        self.races = [r for r in races if r["split"] == split]
        assert self.races, f"aucune course pour le split {split}"
        self.episodes = [(ri, ei) for ri, r in enumerate(self.races) for ei in range(len(r["egos"]))]
        self.pace = pace_model
        self.caps = _load_age_caps()
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(OBS_DIM,), dtype=np.float32)
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ utilitaires
    def _comp_c(self, name: str) -> int:
        c = self.R["circuit"]
        return {"SOFT": c["soft_c"], "MEDIUM": c["med_c"], "HARD": c["hard_c"], "INTERMEDIATE": 6, "WET": 7}[name]

    def _pit_loss(self, inc: int) -> float:
        c = self.R["circuit"]
        if inc == 4:                                    # drapeau rouge : changement de pneus gratuit
            return 0.0
        base = {0: c["pit_green"], 1: c["pit_green"], 2: c["pit_vsc"], 3: c["pit_sc"]}[inc]
        return max(8.0, base + self.E["team_pit_delta"])

    def _required(self) -> bool:
        """La regle des deux gommes est exigee tant qu'aucun pneu pluie/inter n'a ete utilise."""
        return not self.wet_used

    def _satisfied(self) -> bool:
        return (len(self.dry_used) >= 2) or self.wet_used

    # ------------------------------------------------------------------ reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        if "episode" in options:
            ri, ei = options["episode"]
        else:
            ri, ei = self.episodes[int(self.rng.integers(len(self.episodes)))]
        self.R, self.E = self.races[ri], self.races[ri]["egos"][ei]
        R, E = self.R, self.E
        self.T, self.F = R["T"], R["F"]
        self.i = E["i"]
        self.t = 2
        self.cum_prev = float(R["cum"][self.i, 1])
        self.cum_hist = {1: self.cum_prev}
        self.position = int(E["pos_lap1"])
        self.start_pos = int(E["start_pos"])
        self.comp_c, self.compound, self.tyre_life = E["comp_c"], E["compound"], E["tyre_life"]
        self.stops = E["stops"]
        self.wet_used = bool(E["wet_used"]) or self.comp_c >= 6
        self.dry_used = set()
        if self.comp_c <= 5:
            self.dry_used.add(self.compound)
        for k in range(max(0, E["dry_used"] - len(self.dry_used))):
            self.dry_used.add(f"_prev{k}")
        self.best_pace_stint = 0.0
        self.last_pace = 0.0
        self.total_pace_loss = 0.0
        self._neighbours(1)
        self.position = self.rank
        self.prev_gap_a, self.prev_gap_b = self.gap_a, self.gap_b
        self.ahead_pitted = self.behind_pitted = 0
        self.violation = False
        return self._obs(), {}

    def reset_live(self, episode, lap: int, compound: str, tyre_age: int, position: int, gap_ahead: float,
                   gap_behind: float, start_pos: int, dry_used: set, wet_used: bool, stops: int,
                   incident: int = 0, rain: float = 0.0, track_temp: float | None = None,
                   follow_reference_events: bool = False, team_pit_delta: float = 0.0):
        """Etat 'en direct' saisi a la main (comme le formulaire de la page CBR) : le pilote est INSERE dans la course de
        reference `episode` au debut du tour `lap`, avec la position et les ecarts donnes ; les autres voitures rejouent
        la course de reference. Statut de piste, pluie et temperature saisis valent pour la suite de la course
        (statut : seulement le tour courant, 4 tours pour un SC/VSC), sauf si follow_reference_events=True."""
        self.reset(options={"episode": episode})
        R = dict(self.R)
        for k in ("inc", "rain", "track"):
            R[k] = self.R[k].copy()
        T = self.T
        lap = int(min(max(lap, 2), T - 1))
        if not follow_reference_events:
            R["inc"][lap:] = 0
            dur = 4 if incident in (2, 3) else 1
            R["inc"][lap:min(lap + dur, T + 1)] = incident
        R["rain"][lap:] = rain
        if track_temp is not None:
            R["track"][lap:] = track_temp
        self.R = R
        self.E = dict(self.E, team_pit_delta=float(team_pit_delta), team_pace=0.0, start_pos=int(start_pos))
        self.start_pos = int(start_pos)
        self.t = lap
        self.compound, self.comp_c, self.tyre_life = compound, self._comp_c(compound), int(max(tyre_age, 1))
        self.stops = int(stops)
        self.dry_used = set(dry_used)
        self.wet_used = bool(wet_used) or self.comp_c >= 6
        # temps cumule du pilote : on l'insere entre les voitures de la course de reference
        others = R["cum"][:, lap - 1].copy()
        others[self.i] = np.inf
        field = np.sort(others[np.isfinite(others)])
        n = len(field)
        p = int(min(max(position, 1), n + 1))
        if p >= 2 and p - 1 < n:
            low, high = field[p - 2], field[p - 1]
            target = low + max(gap_ahead, 0.05)
            if target >= high - 0.05:
                target = 0.5 * (low + high)
        elif p >= 2:
            target = field[p - 2] + max(gap_ahead, 0.05)
        else:
            target = field[0] - max(gap_behind, 0.05)
        self.cum_prev = float(target)
        self.cum_hist = {L: float(target) * L / (lap - 1) for L in range(1, lap)}
        self.cum_hist[lap - 1] = float(target)
        self._neighbours(lap - 1)
        self.position = self.rank
        self.prev_gap_a, self.prev_gap_b = self.gap_a, self.gap_b
        self.best_pace_stint = self.last_pace = 0.0
        self.ahead_pitted = self.behind_pitted = 0
        self.violation = False
        return self._obs(), {"effective_gap_ahead": self.gap_a, "effective_gap_behind": self.gap_b, "position": self.position}

    def clone(self, inject_incident: tuple[int, int] | None = None) -> "F1StrategyEnvV2":
        """Copie de l'etat courant (partage les donnees de course en lecture seule) pour derouler la politique
        sans modifier l'episode. inject_incident=(tour, code) force un statut de piste a partir de ce tour
        (code 2=VSC, 3=SC) pendant 4 tours : sert a montrer la replanification apres un evenement."""
        import copy
        c = copy.copy(self)
        c.dry_used, c.cum_hist = set(self.dry_used), dict(self.cum_hist)
        if inject_incident is not None:
            lap, code = inject_incident
            c.R = dict(self.R)
            c.R["inc"] = self.R["inc"].copy()
            c.R["inc"][lap:min(lap + 4, self.T + 1)] = code
        return c

    # ------------------------------------------------------------------ voisins
    def _neighbours(self, lap: int, cum: float | None = None):
        """Ecarts et voitures voisines a la fin du tour `lap`, d'apres les temps cumules des adversaires."""
        cum = self.cum_prev if cum is None else cum
        others = self.R["cum"][:, lap].copy()
        others[self.i] = np.inf
        fin = np.isfinite(others)
        ahead = fin & (others < cum)
        behind = fin & (others > cum)
        self.rank = 1 + int(ahead.sum())
        if ahead.any():
            ja = np.where(ahead)[0][np.argmax(others[ahead])]
            self.gap_a, self.has_a, self.j_ahead = min(cum - others[ja], 90.0), 1, ja
        else:
            self.gap_a, self.has_a, self.j_ahead = 0.0, 0, -1
        if behind.any():
            jb = np.where(behind)[0][np.argmin(others[behind])]
            self.gap_b, self.has_b, self.j_behind = min(others[jb] - cum, 99.0), 1, jb
        else:
            self.gap_b, self.has_b, self.j_behind = 99.0, 0, -1

    def classify(self) -> int:
        """Classement final : tours completes (decroissant) puis temps. Une voiture doublee termine un tour de moins
        (elle franchit la ligne apres l'arrivee du leader), un abandon termine moins de tours."""
        cum_all = self.R["cum"]
        T = self.T
        rivals = cum_all.copy()
        rivals[self.i, :] = np.inf
        laps_r = np.array([int(np.max(np.where(np.isfinite(rivals[j, 1:T + 1]))[0]) + 1) if np.isfinite(rivals[j, 1:T + 1]).any() else 0
                           for j in range(rivals.shape[0])])
        time_r = np.array([rivals[j, laps_r[j]] if laps_r[j] > 0 else np.inf for j in range(rivals.shape[0])])
        leader_finish = min(float(np.min(rivals[:, T])), self.cum_hist[T])
        done_before = [L for L in range(1, T + 1) if self.cum_hist[L] <= leader_finish]
        laps_e = min(T, (max(done_before) + 1) if done_before else 1)
        t_e = self.cum_hist[laps_e]
        better = (laps_r > laps_e) | ((laps_r == laps_e) & (time_r < t_e))
        better[self.i] = False
        return 1 + int(better.sum())

    # ------------------------------------------------------------------ observation
    def _rejoin(self, inc: int) -> tuple[float, float, float, float]:
        """Si le pilote rentrait maintenant : position estimee en repartant, ecart devant apres l'arret, nombre de voitures
        a +-2,5 s autour du point de sortie (trafic), places perdues."""
        others = self.R["cum"][:, min(self.t - 1, self.T)].copy()
        others[self.i] = np.inf
        fin = others[np.isfinite(others)]
        if fin.size == 0:
            return 0.0, 1.0, 0.0, 0.0
        out_time = self.cum_prev + self._pit_loss(inc)
        rank = 1 + int((fin < out_time).sum())
        ahead = fin[fin < out_time]
        gap = float(out_time - ahead.max()) if ahead.size else 30.0
        traffic = int((np.abs(fin - out_time) < 2.5).sum())
        return (rank - 1) / max(self.F - 1, 1), min(gap, 30.0) / 30.0, min(traffic, 10) / 10.0, (rank - self.position) / self.F

    def _obs(self) -> np.ndarray:
        R, E, t = self.R, self.E, self.t
        tt = min(t, self.T)
        inc = int(R["inc"][tt])
        inc_oh = np.zeros(5, dtype=np.float32)
        inc_oh[inc] = 1.0
        # gomme actuelle : SOFT/MEDIUM/HARD/INTER/WET (par nom, pas par numero Pirelli)
        comp_oh = np.zeros(5, dtype=np.float32)
        comp_oh[COMPOUND_NAMES.index(self.compound) if self.compound in COMPOUND_NAMES else 1] = 1.0
        required = 1.0 if self._required() else 0.0
        satisfied = 1.0 if self._satisfied() else 0.0
        remaining = self.T - t + 1
        urgent = 1.0 if (required and not satisfied and remaining <= 6) else 0.0
        stint_gap = float(np.clip(self.last_pace - self.best_pace_stint, 0.0, 5.0)) / 5.0
        v = np.array([
            t / self.T, remaining / 70.0, self.T / 78.0,
            (self.position - 1) / max(self.F - 1, 1), (self.start_pos - 1) / max(self.F - 1, 1),
            (self.start_pos - self.position) / self.F,
            *comp_oh, self.comp_c / 7.0, min(self.tyre_life, 60) / 50.0, self.stops / 4.0, len(self.dry_used) / 3.0,
            required, satisfied, urgent,
            min(self.gap_a, 30.0) / 30.0, float(self.has_a), min(self.gap_b, 30.0) / 30.0, float(self.has_b),
            float(np.clip(self.gap_a - self.prev_gap_a, -5, 5)) / 5.0, float(np.clip(self.gap_b - self.prev_gap_b, -5, 5)) / 5.0,
            float(np.clip(self.last_pace, -5, 5)) / 5.0, stint_gap,
            *inc_oh, R["air"][tt] / 50.0, R["track"][tt] / 60.0, R["rain"][tt], R["hum"][tt] / 100.0,
            self._pit_loss(inc) / 35.0, E["team_pit_delta"] / 2.0, R["circuit"]["overtake"],
            float(self.ahead_pitted), float(self.behind_pitted),
            *self._rejoin(inc),
        ], dtype=np.float32)
        assert v.shape[0] == OBS_DIM, v.shape
        return v

    # ------------------------------------------------------------------ pas
    def action_valid(self, a: int) -> bool:
        return a == 0 or (self.t < self.T and self.tyre_life > 1)

    def step(self, action: int, forced_compound: str | None = None):
        R, E, t = self.R, self.E, self.t
        a = int(action)
        info: dict = {}
        inc = int(R["inc"][t])
        rain = float(R["rain"][t])

        if forced_compound is None and not self.action_valid(a):
            a, info["invalid"] = 0, 1
        # dernier tour d'arret possible : si la regle D est exigee et non remplie, "rester" devient un arret force
        if forced_compound is None and self._required() and not self._satisfied() and t == self.T - 1:
            wanted = COMPOUND_NAMES[a - 1] if a > 0 and rain < 0.5 else None
            if a == 0 or wanted in self.dry_used or wanted is None:
                a, info["forced_rule_d"] = (a if a > 0 else 3), 1
        pit = a > 0 or forced_compound is not None
        new_name = new_c = None
        if pit:
            if forced_compound is not None:
                new_name = forced_compound
            elif rain >= 0.5:
                new_name = "INTERMEDIATE"
            else:
                new_name = COMPOUND_NAMES[a - 1]
                if info.get("forced_rule_d") and new_name in self.dry_used:   # gomme seche pas encore utilisee
                    for nm in ("HARD", "MEDIUM", "SOFT"):
                        if nm not in self.dry_used:
                            new_name = nm
                            break
            new_c = self._comp_c(new_name)

        # ----- temps au tour du pilote controle (gomme actuelle : l'arret a lieu a la fin du tour)
        neutral = inc in sd.NEUTRALISED
        if neutral:
            delta = 0.0
        else:
            cap = self.caps.get(self.comp_c, 40)
            feats = sd.pace_features(self.comp_c, sd.ROLE.get(self.compound, 1), min(self.tyre_life, cap), rain, R["track"][t], R["air"][t],
                                     t / self.T, t, E["team_pace"], R["circuit"]["lap_time"], R["circuit"]["pit_green"])
            delta = float(self.pace.predict(feats)[0])
            if self.deg_scale != 1.0 and self.tyre_life > 2:
                ref = sd.pace_features(self.comp_c, sd.ROLE.get(self.compound, 1), 2, rain, R["track"][t], R["air"][t],
                                       t / self.T, t, E["team_pace"], R["circuit"]["lap_time"], R["circuit"]["pit_green"])
                delta = float(self.pace.predict(ref)[0]) + self.deg_scale * (delta - float(self.pace.predict(ref)[0]))
            if self.tyre_life > cap and self.comp_c <= 5:
                delta += CLIFF_PENALTY * (self.tyre_life - cap)
        lap_time = float(R["fmed"][t]) + delta
        pit_part = self._pit_loss(inc) if pit else 0.0
        cum_new = self.cum_prev + lap_time
        # SC / VSC : le peloton se resserre derriere la voiture de securite ; le pilote rattrape la voiture devant
        # (c'est ce qui rend un arret sous SC bon marche), puis paie l'arret par-dessus.
        if self.bunching and inc in (2, 3) and self.j_ahead >= 0:
            tgt = R["cum"][self.j_ahead, t]
            if np.isfinite(tgt):
                cum_new = min(cum_new, float(tgt) + (1.0 if inc == 3 else 2.5))
        cum_new += pit_part
        lap_time = cum_new - self.cum_prev

        # ----- depassements : il faut un avantage de rythme > seuil, impossible sous SC/VSC/rouge
        theta = 0.15 + 0.85 * R["circuit"]["overtake"]
        prev = R["cum"][:, t - 1].copy()
        prev[self.i] = np.inf
        nowc = R["cum"][:, t]
        cand = np.where(np.isfinite(prev) & (prev < self.cum_prev))[0]
        for j in cand[np.argsort(-prev[cand])]:          # du plus proche au plus eloigne
            if not np.isfinite(nowc[j]) or cum_new >= nowc[j]:
                continue                                  # ne le depasse pas (ou le rival a abandonne)
            if inc == 4:
                continue                                  # drapeau rouge : voitures a l'arret, pas de blocage
            rival_pits = R["pit_in"][j, t] == 1 or R["pit_in"][j, t - 1] == 1
            if neutral and rival_pits:
                continue                                  # sous SC/VSC on double une voiture qui rentre aux stands
            adv = (R["lap_time"][j, t] - lap_time) if np.isfinite(R["lap_time"][j, t]) else 0.0
            if neutral or adv < theta:
                cum_new = float(nowc[j]) + 0.3            # reste coince derriere lui
        self.prev_gap_a, self.prev_gap_b, prev_pos = self.gap_a, self.gap_b, self.position
        self._neighbours(t, cum_new)
        self.cum_prev = cum_new
        self.cum_hist[t] = cum_new
        self.position = self.rank
        self.ahead_pitted = int(R["pit_in"][self.j_ahead, t]) if self.j_ahead >= 0 else 0
        self.behind_pitted = int(R["pit_in"][self.j_behind, t]) if self.j_behind >= 0 else 0

        # ----- rythme observe + etat des pneus pour le tour suivant
        if not neutral:
            self.last_pace = delta
            self.best_pace_stint = min(self.best_pace_stint, delta) if self.tyre_life > 1 else delta
        if pit:
            self.compound, self.comp_c, self.tyre_life = new_name, new_c, 1
            self.stops += 1
            if new_c <= 5:
                self.dry_used.add(new_name)
            else:
                self.wet_used = True
            self.best_pace_stint = 0.0
        else:
            self.tyre_life += 1

        # ----- recompense (rapport : gain de position, gestion des ecarts, regle D conditionnelle)
        reward = 0.35 * (prev_pos - self.position)
        if self.time_w:
            reward += self.time_w * float(np.clip(R["fmed"][t] - lap_time, -40.0, 40.0))
        ga, gb = min(self.gap_a, 15.0) if self.has_a else 0.0, min(self.gap_b, 15.0) if self.has_b else 15.0
        reward += 0.025 * float(np.tanh((gb - ga) / 6.0))
        self.t += 1
        terminated = self.t > self.T
        if terminated:
            final_pos = self.classify()
            if self._required() and not self._satisfied():     # malus uniquement en course seche
                self.violation = True
                reward -= 30.0
                final_pos = self.F
            reward += 1.5 * (self.start_pos - final_pos) + 0.25 * F1_POINTS.get(final_pos, 0)
            info.update(final_position=final_pos, stops=self.stops, rule_d_violation=int(self.violation),
                        points=F1_POINTS.get(final_pos, 0), race_time=self.cum_prev,
                        start_position=self.start_pos, real_final_position=E["final_pos"])
        obs = self._obs() if not terminated else np.zeros(OBS_DIM, dtype=np.float32)
        info.update(pit=int(pit), position=self.position, pit_neutral=int(pit and inc in (2, 3)))
        self.pit_neutral_count = getattr(self, "pit_neutral_count", 0) + (1 if (pit and inc in (2, 3)) else 0)
        if terminated:
            info["pit_neutral_count"] = self.pit_neutral_count
            self.pit_neutral_count = 0
        return obs, float(reward), terminated, False, info


# ---------------------------------------------------------------------- politiques scriptees
def run_scripted(env: F1StrategyEnvV2, episode: tuple[int, int], kind: str) -> dict:
    """kind : 'replay' (vraie strategie), 'one_stop' (arret au tour 44 % sur la gomme la plus dure)."""
    env.reset(options={"episode": episode})
    E, T = env.E, env.T
    real = dict(zip(E["real_pit_laps"], E["real_pit_compounds"]))
    info: dict = {}
    done = False
    while not done:
        t = env.t
        if kind == "replay":
            if t in real and real[t] in COMPOUND_NAMES:
                _, _, done, _, info = env.step(0, forced_compound=real[t])
            else:
                _, _, done, _, info = env.step(0)
        else:
            go = (t == int(round(0.44 * T)) and env.stops == 0 and env.R["rain"][t] < 0.5)
            if kind == "one_stop_sc" and env.stops == 0 and env.R["rain"][t] < 0.5:
                # variante reactive : rentre sous le premier SC/VSC si le pneu a deja 12+ tours (arret bon marche)
                go = go or (int(env.R["inc"][t]) in (2, 3) and env.tyre_life >= 12 and t >= int(0.2 * T) and t < T - 3)
            comp = None
            if go:
                avail = [n for n in ("HARD", "MEDIUM", "SOFT") if n != env.compound]
                comp = avail[0]
            _, _, done, _, info = env.step(NAME_TO_ACTION[comp] if comp else 0)
    return info
