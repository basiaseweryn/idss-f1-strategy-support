"""
Preparation des donnees de simulation (phase B) a partir du CSV nettoye de Florian.

Deux sorties :
  1. `pace_frame()` : table d'entrainement du modele de rythme (une ligne = un tour "normal" d'un pilote),
     cible = LapTime - mediane du peloton sur ce tour.
  2. `build_races()` : une structure par course (tableaux numpy) pour rejouer les voitures adverses
     dans l'environnement : temps cumules, arrets, statut de piste, meteo, circuit.

Aucun appel reseau. Le decoupage train/val/test est celui de Florian (par course, chronologique).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RL_CSV = REPO / "rl" / "data" / "f1_race_states_rl_2021_2026.csv"
SPLITS_CSV = REPO / "rl" / "data" / "race_splits.csv"
CIRCUIT_CSV = REPO / "rl" / "data" / "f1_circuit_metadata_rl.csv"

INCIDENTS = ["Green", "Yellow Flag", "VSC", "Safety Car", "Red Flag"]
INC_CODE = {n: i for i, n in enumerate(INCIDENTS)}
NEUTRALISED = {2, 3, 4}          # VSC, SC, Red : pas de depassement, rythme = peloton

# colonnes d'entree du modele de rythme (ordre fixe, partage entre entrainement et environnement)
ROLE = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3, "WET": 4}
PACE_COLS = [
    "CompoundHardnessC", "Role", "IsInter", "IsWet", "TyreLife", "Rainfall", "TrackTemp", "AirTemp",
    "RaceProgress", "LapNumber", "TeamRollingPaceDelta", "LogCircuitLapTime", "CircuitPitLossGreen",
]


def pace_features(comp_c, role, tyre_life, rain, track_temp, air_temp, progress, lap_no, team_pace,
                  circuit_lap_time, pit_loss_green) -> np.ndarray:
    """Construit la matrice (n, len(PACE_COLS)) ; accepte des scalaires ou des tableaux."""
    comp_c = np.atleast_1d(np.asarray(comp_c, dtype=np.float32))
    n = comp_c.shape[0]

    def col(x):
        return np.broadcast_to(np.asarray(x, dtype=np.float32), (n,))

    return np.stack([
        comp_c, col(role),
        (comp_c == 6).astype(np.float32),
        (comp_c == 7).astype(np.float32),
        col(tyre_life), col(rain), col(track_temp), col(air_temp), col(progress), col(lap_no),
        col(team_pace), np.log(col(circuit_lap_time)), col(pit_loss_green),
    ], axis=1).astype(np.float32)


def load_clean() -> pd.DataFrame:
    """Charge le CSV de Florian, ajoute le split, verifie les invariants dont depend la simulation."""
    d = pd.read_csv(RL_CSV, low_memory=False)
    splits = pd.read_csv(SPLITS_CSV)
    d = d.merge(splits, on=["Year", "GrandPrix"], how="left")
    assert d["Split"].notna().all(), "course sans split"
    circuit = pd.read_csv(CIRCUIT_CSV)[["GrandPrix", "MedianCleanLapTime"]]
    d = d.merge(circuit, on="GrandPrix", how="left")
    assert d["MedianCleanLapTime"].notna().all(), "circuit sans temps median"

    needed = ["LapTime", "Position", "TyreLife", "CompoundHardnessC", "IncidentStatus", "TrackTemp",
              "AirTemp", "Rainfall", "Humidity", "TeamRollingPaceDelta", "TeamPitDelta",
              "GapToCarAhead", "GapToCarBehind"]
    assert d[needed].notna().all().all(), "NaN inattendu"
    assert set(d["IncidentStatus"].unique()) <= set(INCIDENTS), "statut inconnu"
    # regle des deux gommes : coherence du drapeau avec ses composantes (dry>=2 OU pluie/inter utilise)
    expected = ((d["DistinctDryCompoundsUsed"] >= 2) | (d["WetOrInterUsed"] == 1)).astype(int)
    assert (expected == d["MandatoryCompoundSatisfied"]).all(), "drapeau regle D incoherent"
    d["IncCode"] = d["IncidentStatus"].map(INC_CODE).astype(int)
    return d


CIRCUIT_COLS = {"CircuitPitLossGreen": "pit_green", "CircuitPitLossVSC": "pit_vsc", "CircuitPitLossSC": "pit_sc",
                "CircuitOvertakeDifficulty": "overtake", "MedianCleanLapTime": "lap_time"}


def circuit_table(d: pd.DataFrame) -> tuple[dict, dict]:
    """Constantes de circuit estimees sur les courses TRAIN uniquement (un circuit jamais vu en train recoit la
    mediane globale du train : on ne lit jamais une valeur calculee sur la course evaluee)."""
    tr = d[d["Split"] == "train"]
    per_gp = tr.groupby("GrandPrix")[list(CIRCUIT_COLS)].median()
    glob = per_gp.median()
    return ({gp: {CIRCUIT_COLS[c]: float(row[c]) for c in CIRCUIT_COLS} for gp, row in per_gp.iterrows()},
            {CIRCUIT_COLS[c]: float(glob[c]) for c in CIRCUIT_COLS})


def field_median(d: pd.DataFrame) -> pd.Series:
    """Mediane de LapTime des voitures qui roulent normalement (ni tour d'entree ni de sortie des stands)."""
    ok = d[(d["IsPitInLap"] == 0) & (d["IsPitOutLap"] == 0)]
    return ok.groupby(["Year", "GrandPrix", "LapNumber"])["LapTime"].median().rename("FieldMedian")


def pace_frame(d: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tours 'normaux' (vert/jaune, hors tour 1, hors arrets, hors voitures doublees) + cible de rythme."""
    d = load_clean() if d is None else d
    fm = field_median(d)
    x = d.merge(fm, left_on=["Year", "GrandPrix", "LapNumber"], right_index=True, how="left")
    keep = (
        (x["LapNumber"] >= 2) & (x["IsPitInLap"] == 0) & (x["IsPitOutLap"] == 0) & (x["IsLapped"] == 0)
        & (x["IncCode"] <= 1) & (x["ChangedTyreUnderRedFlag"] == 0)
    )
    x = x[keep].copy()
    per_gp, glob = circuit_table(d)
    for col_name, key in CIRCUIT_COLS.items():
        x[col_name] = x["GrandPrix"].map(lambda g: per_gp.get(g, glob)[key])
    x["Role"] = x["Compound"].map(ROLE).fillna(1).astype(int)
    x["PaceDelta"] = x["LapTime"] - x["FieldMedian"]
    x = x[x["PaceDelta"].between(-6.0, 12.0)]                  # ecarte tours aberrants (drapeau rouge, erreurs)
    x["IsInter"] = (x["CompoundHardnessC"] == 6).astype(int)
    x["IsWet"] = (x["CompoundHardnessC"] == 7).astype(int)
    x["LogCircuitLapTime"] = np.log(x["MedianCleanLapTime"])
    return x.reset_index(drop=True)


def pace_xy(x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = pace_features(x["CompoundHardnessC"].to_numpy(), x["Role"].to_numpy(), x["TyreLife"].to_numpy(), x["Rainfall"].to_numpy(),
                      x["TrackTemp"].to_numpy(), x["AirTemp"].to_numpy(), x["RaceProgress"].to_numpy(),
                      x["LapNumber"].to_numpy(), x["TeamRollingPaceDelta"].to_numpy(),
                      x["MedianCleanLapTime"].to_numpy(), x["CircuitPitLossGreen"].to_numpy())
    return X, x["PaceDelta"].to_numpy(dtype=np.float32)


# --------------------------------------------------------------------------------------
# Structures de course pour l'environnement
# --------------------------------------------------------------------------------------
def build_races(d: pd.DataFrame | None = None) -> list[dict]:
    d = load_clean() if d is None else d
    fm = field_median(d)
    per_gp, glob = circuit_table(d)
    races: list[dict] = []
    for (year, gp), r in d.groupby(["Year", "GrandPrix"], sort=True):
        T = int(r["TotalLaps"].iloc[0])
        if T < 15:
            continue
        drivers = sorted(r["Driver"].unique())
        n = len(drivers)
        idx = {dr: i for i, dr in enumerate(drivers)}
        lap_time = np.full((n, T + 2), np.nan)
        pit_in = np.zeros((n, T + 2), dtype=np.int8)
        position = np.zeros((n, T + 2), dtype=np.int16)
        for dr, g in r.groupby("Driver"):
            i = idx[dr]
            lt = g["LapNumber"].to_numpy(dtype=int)
            lap_time[i, lt] = g["LapTime"].to_numpy()
            pit_in[i, lt] = g["IsPitInLap"].to_numpy()
            position[i, lt] = g["Position"].to_numpy()
        # temps cumules ; un trou dans la serie (ou une absence apres l'abandon) => inf pour la suite
        cum = np.full((n, T + 2), np.inf)
        valid = np.zeros(n, dtype=bool)
        for i in range(n):
            running = 0.0
            for lap in range(1, T + 1):
                v = lap_time[i, lap]
                if np.isnan(v):
                    break
                running += v
                cum[i, lap] = running
            valid[i] = not np.isnan(lap_time[i, 1:3]).any()

        lap_rows = r.groupby("LapNumber")
        inc = np.zeros(T + 2, dtype=np.int8)
        rain = np.zeros(T + 2, dtype=np.float32)
        air = np.zeros(T + 2, dtype=np.float32)
        track = np.zeros(T + 2, dtype=np.float32)
        hum = np.zeros(T + 2, dtype=np.float32)
        fmed = np.zeros(T + 2, dtype=np.float64)
        for lap in range(1, T + 1):
            if lap in lap_rows.groups:
                g = lap_rows.get_group(lap)
                vc = g["IncCode"].value_counts()
                inc[lap] = int(max(vc.index[vc == vc.max()]))        # egalite : statut le plus severe
                rain[lap] = float(g["Rainfall"].mean() >= 0.5)
                air[lap] = float(g["AirTemp"].median())
                track[lap] = float(g["TrackTemp"].median())
                hum[lap] = float(g["Humidity"].median())
            else:
                inc[lap], rain[lap], air[lap], track[lap], hum[lap] = inc[lap - 1], rain[lap - 1], air[lap - 1], track[lap - 1], hum[lap - 1]
            fmed[lap] = fm.get((year, gp, lap), np.nan)
        # trous eventuels de la mediane : on reprend la precedente
        for lap in range(1, T + 1):
            if np.isnan(fmed[lap]) or fmed[lap] == 0:
                fmed[lap] = fmed[lap - 1] if lap > 1 else float(r["MedianCleanLapTime"].iloc[0])

        first = r.groupby("Driver").first()
        circuit = dict(per_gp.get(str(gp), glob))
        circuit.update(hard_c=int(r["PirelliHardC"].iloc[0]), med_c=int(r["PirelliMediumC"].iloc[0]),
                       soft_c=int(r["PirelliSoftC"].iloc[0]), known_circuit=int(str(gp) in per_gp))
        # dernier tour absent du CSV pour les voitures encore dans le tour du leader : on l'impute
        # (sinon le pilote simule finirait systematiquement devant elles)
        leader_T = np.min(cum[:, T])
        if np.isfinite(leader_T):
            for j in range(n):
                if (not np.isfinite(cum[j, T])) and np.isfinite(cum[j, T - 1]) and cum[j, T - 1] <= leader_T:
                    cum[j, T] = cum[j, T - 1] + fmed[T]
                    lap_time[j, T] = fmed[T]
        egos: list[dict] = []
        for dr in drivers:
            i = idx[dr]
            g = r[r["Driver"] == dr].sort_values("LapNumber")
            if (not valid[i]) or int(g["IsDNF"].iloc[0]) == 1 or int(g["LapNumber"].max()) < T - 3:
                continue
            if not np.isfinite(cum[i, 2]):
                continue
            lap2 = g[g["LapNumber"] == 2].iloc[0]
            lap1 = g[g["LapNumber"] == 1].iloc[0]
            pits = g[g["IsPitInLap"] == 1]
            egos.append(dict(
                driver=dr, i=i, team=str(first.loc[dr, "Team"]),
                start_pos=int(lap1["StartingPosition"]), pos_lap1=int(lap1["Position"]),
                team_pit_delta=float(lap2["TeamPitDelta"]), team_pace=float(lap2["TeamRollingPaceDelta"]),
                comp_c=int(lap2["CompoundHardnessC"]), compound=str(lap2["Compound"]), tyre_life=int(lap2["TyreLife"]),
                stops=int(lap2["StopsCompleted"]), dry_used=int(lap2["DistinctDryCompoundsUsed"]),
                wet_used=int(lap2["WetOrInterUsed"]),
                final_pos=int(lap2["FinalPosition"]), points=float(lap2["PointsScored"]),
                real_pit_laps=pits["LapNumber"].astype(int).tolist(),
                real_pit_compounds=pits["NextCompound"].astype(str).tolist(),
                real_net_loss=pits["ActualNetPitTimeLoss"].astype(float).tolist(),
            ))
        if not egos:
            continue
        races.append(dict(
            year=int(year), gp=str(gp), split=str(r["Split"].iloc[0]), T=T, F=int(r["FieldSize"].iloc[0]),
            drivers=drivers, cum=cum, lap_time=lap_time, pit_in=pit_in, inc=inc, rain=rain, air=air,
            track=track, hum=hum, fmed=fmed, circuit=circuit, egos=egos,
        ))
    return races


if __name__ == "__main__":
    import pickle

    d = load_clean()
    x = pace_frame(d)
    print("lignes tours normaux:", len(x), x.groupby("Split").size().to_dict())
    print(x["PaceDelta"].describe().round(3).to_dict())
    races = build_races(d)
    print("courses:", len(races), {s: sum(1 for r in races if r["split"] == s) for s in ("train", "val", "test")})
    print("episodes (pilote x course):", {s: sum(len(r["egos"]) for r in races if r["split"] == s) for s in ("train", "val", "test")})
    from paths import RACES
    out = RACES
    with open(out, "wb") as f:
        pickle.dump(races, f)
    print("ecrit", out, round(out.stat().st_size / 1e6, 1), "Mo")
