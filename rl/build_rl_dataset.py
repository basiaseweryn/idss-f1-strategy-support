"""
Standalone RL Dataset Builder for F1 Pit Stop Strategy IDSS (2021-2026).

Safety guarantee:
- Reads `notebooks/f1_race_states_combined_2021_2026.csv` READ-ONLY.
- Never modifies any existing CSV or notebook in the repository.
- Checkpoints fetched API deltas into `notebooks/rl_deltas_ff1_2021_2022.csv`,
  `notebooks/rl_deltas_of1_2023_2026.csv`, and `notebooks/rl_flags_of1_2023_2026.csv`.
- Outputs the clean, feature-engineered RL dataset to
  `notebooks/f1_race_states_rl_2021_2026.csv` alongside circuit lookup metadata
  `notebooks/f1_circuit_metadata_rl.csv`.
"""

from __future__ import annotations

import logging
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fastf1
from fastf1.exceptions import RateLimitExceededError
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("fastf1").setLevel(logging.ERROR)

ROOT_DIR = Path(__file__).resolve().parent.parent
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"
RL_DATA_DIR = Path(__file__).resolve().parent / "data"
RL_CACHE_DIR = RL_DATA_DIR / "cache"
CACHE_DIR = RL_CACHE_DIR / "f1_cache"

INPUT_CSV = NOTEBOOKS_DIR / "f1_race_states_combined_2021_2026.csv"
FF1_DELTA_CSV = RL_CACHE_DIR / "rl_deltas_ff1_2021_2022.csv"
OF1_DELTA_CSV = RL_CACHE_DIR / "rl_deltas_of1_2023_2026.csv"
OF1_FLAGS_CSV = RL_CACHE_DIR / "rl_flags_of1_2023_2026.csv"
OUTPUT_RL_CSV = RL_DATA_DIR / "f1_race_states_rl_2021_2026.csv"
OUTPUT_CIRCUIT_CSV = RL_DATA_DIR / "f1_circuit_metadata_rl.csv"

OPENF1_BASE_URL = "https://api.openf1.org/v1"
JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"

LOCATION_TO_GP = {
    "Sakhir": "Bahrain Grand Prix",
    "Jeddah": "Saudi Arabian Grand Prix",
    "Melbourne": "Australian Grand Prix",
    "Baku": "Azerbaijan Grand Prix",
    "Miami": "Miami Grand Prix",
    "Miami Gardens": "Miami Grand Prix",
    "Imola": "Emilia Romagna Grand Prix",
    "Monaco": "Monaco Grand Prix",
    "Monte Carlo": "Monaco Grand Prix",
    "Barcelona": "Spanish Grand Prix",
    "Montmeló": "Spanish Grand Prix",
    "Montréal": "Canadian Grand Prix",
    "Montreal": "Canadian Grand Prix",
    "Spielberg": "Austrian Grand Prix",
    "Silverstone": "British Grand Prix",
    "Budapest": "Hungarian Grand Prix",
    "Mogyoród": "Hungarian Grand Prix",
    "Spa-Francorchamps": "Belgian Grand Prix",
    "Zandvoort": "Dutch Grand Prix",
    "Monza": "Italian Grand Prix",
    "Marina Bay": "Singapore Grand Prix",
    "Singapore": "Singapore Grand Prix",
    "Suzuka": "Japanese Grand Prix",
    "Lusail": "Qatar Grand Prix",
    "Austin": "United States Grand Prix",
    "Mexico City": "Mexico City Grand Prix",
    "São Paulo": "São Paulo Grand Prix",
    "Sao Paulo": "São Paulo Grand Prix",
    "Interlagos": "São Paulo Grand Prix",
    "Las Vegas": "Las Vegas Grand Prix",
    "Yas Island": "Abu Dhabi Grand Prix",
    "Yas Marina": "Abu Dhabi Grand Prix",
    "Shanghai": "Chinese Grand Prix",
    "Madrid": "Spanish Grand Prix (Madrid)",
    "Kuala Lumpur": "Malaysian Grand Prix",
}

JOLPICA_GP_MAP = {
    "Bahrain Grand Prix": "Bahrain Grand Prix",
    "Emilia Romagna Grand Prix": "Emilia Romagna Grand Prix",
    "Portuguese Grand Prix": "Portuguese Grand Prix",
    "Spanish Grand Prix": "Spanish Grand Prix",
    "Monaco Grand Prix": "Monaco Grand Prix",
    "Azerbaijan Grand Prix": "Azerbaijan Grand Prix",
    "French Grand Prix": "French Grand Prix",
    "Styrian Grand Prix": "Styrian Grand Prix",
    "Austrian Grand Prix": "Austrian Grand Prix",
    "British Grand Prix": "British Grand Prix",
    "Hungarian Grand Prix": "Hungarian Grand Prix",
    "Belgian Grand Prix": "Belgian Grand Prix",
    "Dutch Grand Prix": "Dutch Grand Prix",
    "Italian Grand Prix": "Italian Grand Prix",
    "Russian Grand Prix": "Russian Grand Prix",
    "Turkish Grand Prix": "Turkish Grand Prix",
    "United States Grand Prix": "United States Grand Prix",
    "Mexico City Grand Prix": "Mexico City Grand Prix",
    "Brazilian Grand Prix": "São Paulo Grand Prix",
    "São Paulo Grand Prix": "São Paulo Grand Prix",
    "Qatar Grand Prix": "Qatar Grand Prix",
    "Saudi Arabian Grand Prix": "Saudi Arabian Grand Prix",
    "Abu Dhabi Grand Prix": "Abu Dhabi Grand Prix",
    "Australian Grand Prix": "Australian Grand Prix",
    "Miami Grand Prix": "Miami Grand Prix",
    "Canadian Grand Prix": "Canadian Grand Prix",
    "Singapore Grand Prix": "Singapore Grand Prix",
    "Japanese Grand Prix": "Japanese Grand Prix",
}

CIRCUIT_PIRELLI_ALLOCATION: dict[str, tuple[int, int, int]] = {
    "Bahrain Grand Prix": (1, 2, 3),
    "Saudi Arabian Grand Prix": (2, 3, 4),
    "Australian Grand Prix": (3, 4, 5),
    "Azerbaijan Grand Prix": (3, 4, 5),
    "Miami Grand Prix": (2, 3, 4),
    "Emilia Romagna Grand Prix": (3, 4, 5),
    "Monaco Grand Prix": (3, 4, 5),
    "Spanish Grand Prix": (1, 2, 3),
    "Spanish Grand Prix (Madrid)": (2, 3, 4),
    "Canadian Grand Prix": (3, 4, 5),
    "Austrian Grand Prix": (3, 4, 5),
    "Styrian Grand Prix": (2, 3, 4),
    "British Grand Prix": (1, 2, 3),
    "Hungarian Grand Prix": (3, 4, 5),
    "Belgian Grand Prix": (2, 3, 4),
    "Dutch Grand Prix": (1, 2, 3),
    "Italian Grand Prix": (3, 4, 5),
    "Singapore Grand Prix": (3, 4, 5),
    "Japanese Grand Prix": (1, 2, 3),
    "Qatar Grand Prix": (1, 2, 3),
    "United States Grand Prix": (2, 3, 4),
    "Mexico City Grand Prix": (3, 4, 5),
    "São Paulo Grand Prix": (3, 4, 5),
    "Las Vegas Grand Prix": (3, 4, 5),
    "Abu Dhabi Grand Prix": (3, 4, 5),
    "Chinese Grand Prix": (2, 3, 4),
    "French Grand Prix": (2, 3, 4),
    "Portuguese Grand Prix": (1, 2, 3),
    "Russian Grand Prix": (3, 4, 5),
    "Turkish Grand Prix": (2, 3, 4),
    "Malaysian Grand Prix": (1, 2, 3),
}

TEAM_NORMALIZATION = {
    "Alfa Romeo Racing": "Sauber",
    "Alfa Romeo": "Sauber",
    "Kick Sauber": "Sauber",
    "Stake F1 Team Kick Sauber": "Sauber",
    "Audi": "Sauber",
    "AlphaTauri": "Racing Bulls",
    "RB F1 Team": "Racing Bulls",
    "RB": "Racing Bulls",
    "Visa Cash App RB": "Racing Bulls",
    "Racing Bulls": "Racing Bulls",
    "Alpine F1 Team": "Alpine",
    "Alpine": "Alpine",
    "Aston Martin": "Aston Martin",
    "Aston Martin Aramco": "Aston Martin",
    "Ferrari": "Ferrari",
    "Haas F1 Team": "Haas",
    "MoneyGram Haas F1 Team": "Haas",
    "McLaren": "McLaren",
    "Mercedes": "Mercedes",
    "Red Bull Racing": "Red Bull Racing",
    "Oracle Red Bull Racing": "Red Bull Racing",
    "Red Bull": "Red Bull Racing",
    "Williams": "Williams",
    "Cadillac": "Cadillac",
    "Cadillac F1 Team": "Cadillac",
}

ACTION_MAP = {
    "STAY_OUT": 0,
    "SOFT": 1,
    "MEDIUM": 2,
    "HARD": 3,
    "INTERMEDIATE": 4,
    "WET": 5,
}

VALID_COMPOUNDS = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"}
DRY_COMPOUNDS = {"SOFT", "MEDIUM", "HARD"}
WET_COMPOUNDS = {"INTERMEDIATE", "WET"}
F1_POINTS_MAP = {1: 25.0, 2: 18.0, 3: 15.0, 4: 12.0, 5: 10.0, 6: 8.0, 7: 6.0, 8: 4.0, 9: 2.0, 10: 1.0}


def normalize_team(team_val) -> str:
    if pd.isna(team_val) or not str(team_val).strip():
        return "Unknown"
    raw = str(team_val).strip()
    if raw in TEAM_NORMALIZATION:
        return TEAM_NORMALIZATION[raw]
    for key, norm in TEAM_NORMALIZATION.items():
        if key.lower() in raw.lower():
            return norm
    return raw


def classify_finish_status(raw_status: str, dnf_flag: bool = False, dsq_flag: bool = False, dns_flag: bool = False) -> tuple[str, int]:
    if dsq_flag or "disqual" in str(raw_status).lower():
        return "DSQ", 1
    if dns_flag or "did not start" in str(raw_status).lower():
        return "DNS", 1
    if dnf_flag:
        return "DNF", 1
    s = str(raw_status).strip()
    if not s or s.lower() == "nan":
        return "Unknown", 0
    if s == "Finished" or s.startswith("+") or "Lap" in s:
        return ("Finished" if s == "Finished" else "Lapped"), 0
    return "DNF", 1


def parse_laptime_str(t_str: str) -> float:
    if not t_str:
        return np.nan
    s = str(t_str).strip()
    try:
        if ":" in s:
            parts = s.split(":")
            if len(parts) == 2:
                return float(parts[0]) * 60.0 + float(parts[1])
            if len(parts) == 3:
                return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        return float(s)
    except Exception:
        return np.nan


# ---------------------------------------------------------------------------
# 1. FastF1 + Public Jolpica-F1 Fallback Delta Fetcher (2021-2022)
# ---------------------------------------------------------------------------
def fetch_jolpica_race(session_http: requests.Session, year: int, round_num: int, gp_name: str) -> pd.DataFrame:
    """Polite fallback using the public Jolpica/Ergast F1 API when FastF1 hits 500 calls/hr."""
    def jget(path: str, params: dict | None = None) -> dict:
        for attempt in range(6):
            time.sleep(0.32)
            try:
                r = session_http.get(f"{JOLPICA_BASE_URL}/{path}", params=params, timeout=20)
                if r.status_code == 200:
                    return r.json().get("MRData", {})
                if r.status_code == 429:
                    time.sleep(6.0 + attempt * 3.0)
            except Exception:
                time.sleep(2.0 + attempt)
        return {}

    res_data = jget(f"{year}/{round_num}/results.json", {"limit": 30})
    races_res = res_data.get("RaceTable", {}).get("Races", [])
    if not races_res:
        return pd.DataFrame()

    drv_code_map: dict[str, str] = {}
    drv_meta: dict[str, dict] = {}
    for item in races_res[0].get("Results", []):
        d_obj = item.get("Driver", {})
        did = d_obj.get("driverId", "")
        code = d_obj.get("code") or did[:3].upper()
        drv_code_map[did] = code
        st_str, is_dnf = classify_finish_status(item.get("status", "Finished"))
        drv_meta[did] = {
            "Team": normalize_team(item.get("Constructor", {}).get("name", "Unknown")),
            "OfficialFinalPos": int(item.get("position", 20)),
            "OfficialPoints": float(item.get("points", 0.0)),
            "FinishStatus": st_str,
            "IsDNF_API": is_dnf,
        }

    pit_data = jget(f"{year}/{round_num}/pitstops.json", {"limit": 100})
    races_pit = pit_data.get("RaceTable", {}).get("Races", [])
    pit_map: dict[tuple[str, int], float] = {}
    if races_pit:
        for p in races_pit[0].get("PitStops", []):
            did = p.get("driverId", "")
            ln = int(p.get("lap", 0))
            dur = parse_laptime_str(p.get("duration", ""))
            if did and ln >= 1:
                pit_map[(did, ln)] = dur if (pd.notna(dur) and 10.0 < dur < 120.0) else np.nan

    # Paginate laps cleanly
    lap_rows = []
    offset = 0
    limit = 100
    while True:
        lap_data = jget(f"{year}/{round_num}/laps.json", {"limit": limit, "offset": offset})
        total = int(lap_data.get("total", 0) or 0)
        races_lap = lap_data.get("RaceTable", {}).get("Races", [])
        if not races_lap:
            break
        count_this_page = 0
        for lap_obj in races_lap[0].get("Laps", []):
            ln = int(lap_obj.get("number", 0))
            for timing in lap_obj.get("Timings", []):
                count_this_page += 1
                did = timing.get("driverId", "")
                code = drv_code_map.get(did, did[:3].upper())
                lt = parse_laptime_str(timing.get("time", ""))
                meta = drv_meta.get(did, {})
                in_pit = 1 if (did, ln) in pit_map else 0
                lap_rows.append(
                    {
                        "Year": year,
                        "GrandPrix": gp_name,
                        "Driver": code,
                        "LapNumber": ln,
                        "Team": meta.get("Team", "Unknown"),
                        "LapTime": lt,
                        "Sector1Time": np.nan,
                        "Sector2Time": np.nan,
                        "Sector3Time": np.nan,
                        "SpeedST": np.nan,
                        "CumSessionTime": np.nan,
                        "FreshTyre": np.nan,
                        "IsPitInLapRaw": in_pit,
                        "IsPitOutLapRaw": 0,
                        "ActualPitLaneDuration": pit_map.get((did, ln), np.nan),
                        "OfficialFinalPos": meta.get("OfficialFinalPos", np.nan),
                        "OfficialPoints": meta.get("OfficialPoints", 0.0),
                        "FinishStatus": meta.get("FinishStatus", "Finished"),
                        "IsDNF_API": meta.get("IsDNF_API", 0),
                    }
                )
        offset += limit
        if offset >= total or count_this_page == 0:
            break

    if not lap_rows:
        return pd.DataFrame()

    df_out = pd.DataFrame(lap_rows).sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    df_out["CumSessionTime"] = df_out.groupby("Driver")["LapTime"].cumsum()
    df_out["IsPitOutLapRaw"] = df_out.groupby("Driver")["IsPitInLapRaw"].shift(1).fillna(0).astype(int)
    return df_out.drop_duplicates(subset=["Year", "GrandPrix", "Driver", "LapNumber"])


def fetch_fastf1_deltas(target_races: set[tuple[int, str]]) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))

    existing_keys: set[tuple[int, str]] = set()
    if FF1_DELTA_CSV.exists():
        prev = pd.read_csv(FF1_DELTA_CSV)
        if not prev.empty:
            existing_keys = set(zip(prev["Year"].astype(int), prev["GrandPrix"].astype(str)))
            print(f"[2021-2022] Loaded checkpoint with {len(existing_keys)}/{len(target_races)} races.")

    missing_targets = target_races - existing_keys
    if not missing_targets:
        return pd.read_csv(FF1_DELTA_CSV)

    first_write = not FF1_DELTA_CSV.exists() or len(existing_keys) == 0
    http_sess = requests.Session()
    fastf1_rate_limited = False

    keep_cols = [
        "Year", "GrandPrix", "Driver", "LapNumber",
        "Team", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
        "SpeedST", "CumSessionTime", "FreshTyre",
        "IsPitInLapRaw", "IsPitOutLapRaw", "ActualPitLaneDuration",
        "OfficialFinalPos", "OfficialPoints", "FinishStatus", "IsDNF_API",
    ]

    for year in [2021, 2022]:
        # Get schedule from Jolpica JSON so we never trigger FastF1 rate limits just reading the calendar
        sched_resp = http_sess.get(f"{JOLPICA_BASE_URL}/{year}.json?limit=30", timeout=15).json()
        races_sched = sched_resp.get("MRData", {}).get("RaceTable", {}).get("Races", [])
        for r_info in races_sched:
            round_num = int(r_info["round"])
            raw_name = r_info["raceName"]
            gp_name = JOLPICA_GP_MAP.get(raw_name, raw_name)
            if (year, gp_name) not in missing_targets:
                continue

            out = pd.DataFrame()
            if not fastf1_rate_limited:
                try:
                    print(f"[FastF1] Fetching {year} {gp_name} (Round {round_num})...")
                    sess = fastf1.get_session(year, round_num, "R")
                    sess.load(laps=True, telemetry=False, weather=False, messages=False)
                    laps = sess.laps.copy()
                    if not laps.empty:
                        res = sess.results[["Abbreviation", "TeamName", "Position", "Status", "Points"]].copy()
                        res = res.rename(
                            columns={
                                "Abbreviation": "Driver",
                                "TeamName": "ResTeam",
                                "Position": "OfficialFinalPos",
                                "Status": "RawStatus",
                                "Points": "OfficialPoints",
                            }
                        )
                        laps = laps.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
                        laps["NextPitOutTime"] = laps.groupby("Driver")["PitOutTime"].shift(-1)
                        pit_dur = (laps["NextPitOutTime"] - laps["PitInTime"]).dt.total_seconds()
                        laps["ActualPitLaneDuration"] = np.where((pit_dur > 10.0) & (pit_dur < 120.0), pit_dur, np.nan)

                        out = pd.DataFrame(
                            {
                                "Year": year,
                                "GrandPrix": gp_name,
                                "Driver": laps["Driver"].astype(str),
                                "LapNumber": laps["LapNumber"].astype(int),
                                "LapTime": laps["LapTime"].dt.total_seconds(),
                                "Sector1Time": laps["Sector1Time"].dt.total_seconds(),
                                "Sector2Time": laps["Sector2Time"].dt.total_seconds(),
                                "Sector3Time": laps["Sector3Time"].dt.total_seconds(),
                                "SpeedST": pd.to_numeric(laps["SpeedST"], errors="coerce"),
                                "CumSessionTime": laps["Time"].dt.total_seconds(),
                                "FreshTyre": laps["FreshTyre"].fillna(True).astype(bool).astype(int),
                                "IsPitInLapRaw": laps["PitInTime"].notna().astype(int),
                                "IsPitOutLapRaw": laps["PitOutTime"].notna().astype(int),
                                "ActualPitLaneDuration": laps["ActualPitLaneDuration"],
                                "LapTeam": laps["Team"].astype(str),
                            }
                        )
                        out = out.merge(res, on="Driver", how="left")
                        out["Team"] = out["LapTeam"].where(out["LapTeam"].notna() & (out["LapTeam"] != "nan"), out["ResTeam"]).apply(normalize_team)
                        status_parsed = out["RawStatus"].apply(lambda s: classify_finish_status(s))
                        out["FinishStatus"] = [x[0] for x in status_parsed]
                        out["IsDNF_API"] = [x[1] for x in status_parsed]
                        out = out[keep_cols].drop_duplicates(subset=["Year", "GrandPrix", "Driver", "LapNumber"])
                except RateLimitExceededError:
                    print(f"[FastF1] 500 calls/hr reached; switching to Jolpica-F1 public API for remaining 2022 races...")
                    fastf1_rate_limited = True
                except Exception as exc:
                    print(f"[FastF1] Fallback to Jolpica on {year} {gp_name}: {exc}")

            if out.empty:
                print(f"[Jolpica-F1] Fetching {year} {gp_name} (Round {round_num})...")
                out = fetch_jolpica_race(http_sess, year, round_num, gp_name)

            if not out.empty:
                out = out[keep_cols]
                out.to_csv(FF1_DELTA_CSV, mode="a", header=first_write, index=False)
                first_write = False
                existing_keys.add((year, gp_name))

    return pd.read_csv(FF1_DELTA_CSV) if FF1_DELTA_CSV.exists() else pd.DataFrame()


# ---------------------------------------------------------------------------
# 2. OpenF1 Delta & Repaired Flag Fetcher (2023-2026)
# ---------------------------------------------------------------------------
class RateLimitedOpenF1:
    def __init__(self, min_interval: float = 0.55):
        self.min_interval = min_interval
        self.lock = threading.Lock()
        self.last_call = 0.0
        self.session = requests.Session()

    def get_json(self, endpoint: str, params: dict) -> list:
        url = f"{OPENF1_BASE_URL}/{endpoint}"
        for attempt in range(12):
            with self.lock:
                wait = self.min_interval - (time.time() - self.last_call)
                if wait > 0:
                    time.sleep(wait)
                self.last_call = time.time()
            try:
                resp = self.session.get(url, params=params, timeout=25)
                if resp.status_code == 200:
                    data = resp.json()
                    return data if isinstance(data, list) else []
                if resp.status_code == 404:
                    return []
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", 0) or 0)
                    sleep_s = max(retry_after, 8.0 + attempt * 3.0)
                    time.sleep(sleep_s)
                    continue
                time.sleep(2.0 + attempt)
            except Exception:
                time.sleep(2.5 + attempt * 1.5)
        return []


def build_repaired_openf1_flags_by_lap(df_rc: pd.DataFrame, max_lap: int) -> dict[int, str]:
    if df_rc.empty or max_lap <= 0:
        return {lap: "Green" for lap in range(1, max_lap + 1)}

    df_rc = df_rc.copy()
    if "date" in df_rc.columns:
        df_rc["date"] = pd.to_datetime(df_rc["date"], format="ISO8601", utc=True, errors="coerce")
        df_rc = df_rc.sort_values("date")

    lap_worst_severity: dict[int, int] = {lap: 0 for lap in range(1, max_lap + 1)}
    sev_to_name = {0: "Green", 1: "Yellow Flag", 2: "VSC", 3: "Safety Car", 4: "Red Flag"}

    current_major = 0
    yellow_sectors: set[str] = set()

    def current_effective_sev() -> int:
        if current_major > 0:
            return current_major
        return 1 if len(yellow_sectors) > 0 else 0

    last_lap = 1
    for _, row in df_rc.iterrows():
        raw_lap = row.get("lap_number")
        lap_num = int(raw_lap) if pd.notna(raw_lap) and int(raw_lap) >= 1 else last_lap
        lap_num = min(max(1, lap_num), max_lap)

        for l_fill in range(last_lap + 1, lap_num + 1):
            lap_worst_severity[l_fill] = max(lap_worst_severity[l_fill], current_effective_sev())
        last_lap = lap_num

        msg = str(row.get("message", "") or "").upper()
        flag = str(row.get("flag", "") or "").upper()
        scope = str(row.get("scope", "") or "").upper()
        sector = str(row.get("sector", "") or "")

        if flag == "CHEQUERED" or "CHEQUERED FLAG" in msg:
            break

        if flag == "RED" or "RED FLAG" in msg:
            current_major = 4
            yellow_sectors.clear()
        elif "SAFETY CAR IN THIS LAP" in msg:
            lap_worst_severity[lap_num] = max(lap_worst_severity[lap_num], 3)
            current_major = 0
            yellow_sectors.clear()
            continue
        elif "SAFETY CAR DEPLOYED" in msg:
            current_major = 3
        elif "VIRTUAL SAFETY CAR ENDING" in msg or "VSC ENDING" in msg:
            lap_worst_severity[lap_num] = max(lap_worst_severity[lap_num], 2)
            current_major = 0
            continue
        elif "VIRTUAL SAFETY CAR DEPLOYED" in msg or "VSC DEPLOYED" in msg:
            current_major = 2
        elif (
            "TRACK CLEAR" in msg
            or (flag in ["GREEN", "CLEAR"] and scope == "TRACK")
            or "STANDING START PROCEDURE" in msg
            or "ROLLING START PROCEDURE" in msg
            or "GREEN LIGHT" in msg
        ):
            current_major = 0
            yellow_sectors.clear()
        elif flag in ["YELLOW", "DOUBLE YELLOW"]:
            sec_key = sector if sector and sector != "nan" else "TRACK"
            yellow_sectors.add(sec_key)
        elif flag == "CLEAR" and scope == "SECTOR":
            sec_key = sector if sector and sector != "nan" else "TRACK"
            yellow_sectors.discard(sec_key)

        lap_worst_severity[lap_num] = max(lap_worst_severity[lap_num], current_effective_sev())

    for l_fill in range(last_lap + 1, max_lap + 1):
        lap_worst_severity[l_fill] = max(lap_worst_severity[l_fill], current_effective_sev())

    return {lap: sev_to_name[sev] for lap, sev in lap_worst_severity.items()}


def fetch_openf1_deltas(target_races: set[tuple[int, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    client = RateLimitedOpenF1(min_interval=0.55)

    existing_keys: set[tuple[int, str]] = set()
    if OF1_DELTA_CSV.exists() and OF1_FLAGS_CSV.exists():
        prev = pd.read_csv(OF1_DELTA_CSV)
        if not prev.empty:
            existing_keys = set(zip(prev["Year"].astype(int), prev["GrandPrix"].astype(str)))
            print(f"[OpenF1] Loaded checkpoint with {len(existing_keys)}/{len(target_races)} races.")

    first_delta = not OF1_DELTA_CSV.exists() or len(existing_keys) == 0
    first_flags = not OF1_FLAGS_CSV.exists() or len(existing_keys) == 0

    for year in [2023, 2024, 2025, 2026]:
        year_targets = {gp for (y, gp) in target_races if y == year} - {gp for (y, gp) in existing_keys if y == year}
        if not year_targets:
            continue

        sessions = client.get_json("sessions", {"year": year, "session_name": "Race"})
        season_driver_map: dict[int, str] = {}
        season_team_map: dict[int, str] = {}

        for sess in sessions:
            sk = sess.get("session_key")
            loc = sess.get("location", "")
            gp_name = LOCATION_TO_GP.get(loc, loc)
            if (year, gp_name) not in target_races or (year, gp_name) in existing_keys:
                continue

            print(f"[OpenF1] Fetching {year} {gp_name} (session_key={sk})...")
            laps = client.get_json("laps", {"session_key": sk})
            if not laps:
                print(f"[OpenF1] Warning: empty laps for {year} {gp_name}, skipping.")
                continue
            drivers = client.get_json("drivers", {"session_key": sk})
            results = client.get_json("session_result", {"session_key": sk})
            rc = client.get_json("race_control", {"session_key": sk})
            pits = client.get_json("pit", {"session_key": sk}) if year >= 2024 else []

            driver_map = dict(season_driver_map)
            team_map = dict(season_team_map)
            for d in drivers:
                dn = d.get("driver_number")
                if dn is not None:
                    acr = d.get("name_acronym") or str(dn)
                    tm = normalize_team(d.get("team_name"))
                    driver_map[int(dn)] = acr
                    team_map[int(dn)] = tm
                    season_driver_map[int(dn)] = acr
                    season_team_map[int(dn)] = tm

            res_map = {}
            for r in results:
                dn = r.get("driver_number")
                if dn is None:
                    continue
                status_str, is_dnf = classify_finish_status(
                    "Finished",
                    dnf_flag=bool(r.get("dnf", False)),
                    dsq_flag=bool(r.get("dsq", False)),
                    dns_flag=bool(r.get("dns", False)),
                )
                res_map[int(dn)] = {
                    "OfficialFinalPos": r.get("position"),
                    "OfficialPoints": r.get("points", 0.0),
                    "FinishStatus": status_str,
                    "IsDNF_API": is_dnf,
                }

            pit_dur_map: dict[tuple[int, int], float] = {}
            for p in pits:
                dn = p.get("driver_number")
                ln = p.get("lap_number")
                dur = p.get("lane_duration") or p.get("pit_duration")
                if dn is not None and ln is not None and dur is not None:
                    dur_f = float(dur)
                    if 10.0 < dur_f < 120.0:
                        pit_dur_map[(int(dn), int(ln))] = dur_f

            df_laps = pd.DataFrame(laps)
            df_laps["driver_number"] = pd.to_numeric(df_laps.get("driver_number"), errors="coerce")
            df_laps["LapNumber"] = pd.to_numeric(df_laps.get("lap_number"), errors="coerce")
            df_laps = df_laps.dropna(subset=["driver_number", "LapNumber"]).copy()
            if df_laps.empty:
                continue
            df_laps["driver_number"] = df_laps["driver_number"].astype(int)
            df_laps["LapNumber"] = df_laps["LapNumber"].astype(int)
            df_laps["Driver"] = df_laps["driver_number"].map(driver_map)
            df_laps = df_laps.dropna(subset=["Driver"]).copy()
            if df_laps.empty:
                continue
            df_laps["Team"] = df_laps["driver_number"].map(team_map).fillna("Unknown")

            df_laps["date_start_dt"] = pd.to_datetime(df_laps.get("date_start"), format="ISO8601", utc=True, errors="coerce")
            df_laps["LapTime"] = pd.to_numeric(df_laps.get("lap_duration"), errors="coerce")
            df_laps["Sector1Time"] = pd.to_numeric(df_laps.get("duration_sector_1"), errors="coerce")
            df_laps["Sector2Time"] = pd.to_numeric(df_laps.get("duration_sector_2"), errors="coerce")
            df_laps["Sector3Time"] = pd.to_numeric(df_laps.get("duration_sector_3"), errors="coerce")
            df_laps["SpeedST"] = pd.to_numeric(df_laps.get("st_speed"), errors="coerce")

            sec_sum = df_laps["Sector1Time"] + df_laps["Sector2Time"] + df_laps["Sector3Time"]
            df_laps["LapTime"] = df_laps["LapTime"].fillna(sec_sum)

            t0 = df_laps["date_start_dt"].min()
            if pd.notna(t0):
                df_laps["CumSessionTime"] = (df_laps["date_start_dt"] - t0).dt.total_seconds() + df_laps["LapTime"].fillna(90.0)
            else:
                df_laps["CumSessionTime"] = df_laps.groupby("Driver")["LapTime"].cumsum()

            if "is_pit_out_lap" in df_laps.columns:
                df_laps["IsPitOutLapRaw"] = df_laps["is_pit_out_lap"].fillna(False).astype(bool).astype(int)
            else:
                df_laps["IsPitOutLapRaw"] = 0

            df_laps = df_laps.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
            df_laps["IsPitInLapRaw"] = df_laps.groupby("Driver")["IsPitOutLapRaw"].shift(-1).fillna(0).astype(int)

            pit_durs = []
            for dn_v, ln_v, in_p in zip(df_laps["driver_number"], df_laps["LapNumber"], df_laps["IsPitInLapRaw"]):
                if in_p == 1 or (dn_v, ln_v) in pit_dur_map:
                    pit_durs.append(pit_dur_map.get((dn_v, ln_v), pit_dur_map.get((dn_v, ln_v + 1), np.nan)))
                else:
                    pit_durs.append(np.nan)
            df_laps["ActualPitLaneDuration"] = pit_durs

            df_laps["OfficialFinalPos"] = df_laps["driver_number"].map(lambda dn: res_map.get(dn, {}).get("OfficialFinalPos", np.nan))
            df_laps["OfficialPoints"] = df_laps["driver_number"].map(lambda dn: res_map.get(dn, {}).get("OfficialPoints", np.nan))
            df_laps["FinishStatus"] = df_laps["driver_number"].map(lambda dn: res_map.get(dn, {}).get("FinishStatus", "Unknown"))
            df_laps["IsDNF_API"] = df_laps["driver_number"].map(lambda dn: res_map.get(dn, {}).get("IsDNF_API", np.nan))
            df_laps["Year"] = year
            df_laps["GrandPrix"] = gp_name
            df_laps["FreshTyre"] = np.nan

            keep_cols = [
                "Year", "GrandPrix", "Driver", "LapNumber",
                "Team", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time",
                "SpeedST", "CumSessionTime", "FreshTyre",
                "IsPitInLapRaw", "IsPitOutLapRaw", "ActualPitLaneDuration",
                "OfficialFinalPos", "OfficialPoints", "FinishStatus", "IsDNF_API",
            ]
            out_delta = df_laps[keep_cols].drop_duplicates(subset=["Year", "GrandPrix", "Driver", "LapNumber"])
            out_delta.to_csv(OF1_DELTA_CSV, mode="a", header=first_delta, index=False)
            first_delta = False

            max_lap = int(df_laps["LapNumber"].max())
            repaired_flags = build_repaired_openf1_flags_by_lap(pd.DataFrame(rc), max_lap)
            out_flags = pd.DataFrame(
                {
                    "Year": year,
                    "GrandPrix": gp_name,
                    "LapNumber": list(repaired_flags.keys()),
                    "RepairedIncidentStatus": list(repaired_flags.values()),
                }
            )
            out_flags.to_csv(OF1_FLAGS_CSV, mode="a", header=first_flags, index=False)
            first_flags = False

            existing_keys.add((year, gp_name))

    deltas_df = pd.read_csv(OF1_DELTA_CSV) if OF1_DELTA_CSV.exists() else pd.DataFrame()
    flags_df = pd.read_csv(OF1_FLAGS_CSV) if OF1_FLAGS_CSV.exists() else pd.DataFrame()
    return deltas_df, flags_df


# ---------------------------------------------------------------------------
# 3. Unification, Bug-Fixing & Fast Vectorized RL Feature Engineering
# ---------------------------------------------------------------------------
def parse_gap_column(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    s_str = series.astype(str).str.strip()
    is_lapped = s_str.str.contains("LAP", case=False, na=False).astype(int)
    numeric = pd.to_numeric(series, errors="coerce")
    numeric = np.where(is_lapped == 1, 90.0, numeric)
    return pd.Series(numeric, index=series.index, dtype=float), is_lapped


def build_clean_rl_dataset() -> pd.DataFrame:
    print(f"Reading original dataset (READ-ONLY): {INPUT_CSV}")
    base = pd.read_csv(INPUT_CSV, low_memory=False)
    base["Year"] = base["Year"].astype(int)
    base["LapNumber"] = base["LapNumber"].round().astype(int)
    base["Driver"] = base["Driver"].astype(str).str.strip()
    base["GrandPrix"] = base["GrandPrix"].astype(str).str.strip()

    # Bug Fix: Exclude 2021 Belgian Grand Prix (3-lap Safety Car non-race)
    race_max_laps = base.groupby(["Year", "GrandPrix"])["LapNumber"].transform("max")
    dropped_short = base[race_max_laps < 10][["Year", "GrandPrix"]].drop_duplicates()
    if not dropped_short.empty:
        print(f"Dropping non-races (<10 laps):\n{dropped_short.to_string(index=False)}")
    base = base[race_max_laps >= 10].copy()

    target_ff1 = set(zip(base[base["Year"] <= 2022]["Year"], base[base["Year"] <= 2022]["GrandPrix"]))
    target_of1 = set(zip(base[base["Year"] >= 2023]["Year"], base[base["Year"] >= 2023]["GrandPrix"]))

    print(f"Fetching/loading API deltas in parallel ({len(target_ff1)} 2021-2022 races, {len(target_of1)} 2023-2026 races)...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_ff1 = pool.submit(fetch_fastf1_deltas, target_ff1)
        fut_of1 = pool.submit(fetch_openf1_deltas, target_of1)
        df_ff1_delta = fut_ff1.result()
        df_of1_delta, df_of1_flags = fut_of1.result()

    all_deltas = pd.concat([df_ff1_delta, df_of1_delta], ignore_index=True)
    all_deltas["Year"] = all_deltas["Year"].astype(int)
    all_deltas["LapNumber"] = all_deltas["LapNumber"].astype(int)
    all_deltas = all_deltas.drop_duplicates(subset=["Year", "GrandPrix", "Driver", "LapNumber"])

    df = base.merge(all_deltas, on=["Year", "GrandPrix", "Driver", "LapNumber"], how="left")

    # Apply repaired OpenF1 flags (2023-2026):
    # - Keep original timestamp-accurate SC / VSC from OpenF1
    # - Unstick false post-restart Red Flags using RepairedIncidentStatus
    # - Add missing sector Yellow Flags recovered in RepairedIncidentStatus
    if not df_of1_flags.empty:
        df_of1_flags = df_of1_flags.drop_duplicates(subset=["Year", "GrandPrix", "LapNumber"])
        df = df.merge(df_of1_flags, on=["Year", "GrandPrix", "LapNumber"], how="left")
        orig_inc = df["IncidentStatus"].astype(str)
        rep_inc = df["RepairedIncidentStatus"].fillna("Green").astype(str)
        fixed_of1_inc = np.select(
            [
                (orig_inc == "Red Flag") & (rep_inc == "Red Flag"),
                orig_inc == "Safety Car",
                orig_inc == "VSC",
                rep_inc == "Yellow Flag",
            ],
            ["Red Flag", "Safety Car", "VSC", "Yellow Flag"],
            default="Green",
        )
        df["IncidentStatus"] = np.where(df["Year"] >= 2023, fixed_of1_inc, df["IncidentStatus"])
        df = df.drop(columns=["RepairedIncidentStatus"])

    status_norm_map = {
        "Clear": "Green",
        "Green": "Green",
        "Yellow Flag": "Yellow Flag",
        "Yellow flag": "Yellow Flag",
        "Virtual Safety Car": "VSC",
        "VSC Ending": "VSC",
        "VSC": "VSC",
        "Safety Car": "Safety Car",
        "Safety car": "Safety Car",
        "Red Flag": "Red Flag",
        "Red flag": "Red Flag",
    }
    df["IncidentStatus"] = df["IncidentStatus"].map(status_norm_map).fillna("Green")

    # Bug Fix: TyreLife off-by-1 in OpenF1 (0-based -> 1-based everywhere)
    df["TyreLife"] = pd.to_numeric(df["TyreLife"], errors="coerce")
    df.loc[df["Year"] >= 2023, "TyreLife"] = df.loc[df["Year"] >= 2023, "TyreLife"] + 1.0

    # Bug Fix: Interpolate TrackTemp == 0.0 sensor dropouts within each race
    df["TrackTemp"] = pd.to_numeric(df["TrackTemp"], errors="coerce")
    df.loc[df["TrackTemp"] <= 1.0, "TrackTemp"] = np.nan
    df["TrackTemp"] = (
        df.sort_values(["Year", "GrandPrix", "LapNumber"])
        .groupby(["Year", "GrandPrix"])["TrackTemp"]
        .transform(lambda s: s.ffill().bfill())
    )
    df["TrackTemp"] = df["TrackTemp"].fillna(df["AirTemp"] + 10.0)

    # Sort trajectories cleanly & impute Stint/Compound within contiguous stints
    df = df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)
    df["Compound"] = df["Compound"].astype(str).str.upper().str.strip()
    df.loc[~df["Compound"].isin(VALID_COMPOUNDS), "Compound"] = np.nan
    df["Stint"] = pd.to_numeric(df["Stint"], errors="coerce")

    grp_drv = df.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    df["Stint"] = grp_drv["Stint"].transform(lambda s: s.ffill().bfill()).fillna(1.0).round().astype(int)
    df["Compound"] = df.groupby(["Year", "GrandPrix", "Driver", "Stint"], sort=False)["Compound"].transform(
        lambda s: s.ffill().bfill()
    )
    df["Compound"] = grp_drv["Compound"].transform(lambda s: s.ffill().bfill())

    # Remove trajectories that still have unknown compounds or skipped laps
    lap_diff = df.groupby(["Year", "GrandPrix", "Driver"], sort=False)["LapNumber"].diff().fillna(1)
    bad_traj = df[df["Compound"].isna() | (lap_diff > 1)][["Year", "GrandPrix", "Driver"]].drop_duplicates()
    if not bad_traj.empty:
        print(f"Filtering {len(bad_traj)} driver-race trajectories with unrecoverable missing tire telemetry or skipped laps.")
        bad_keys = set(zip(bad_traj["Year"], bad_traj["GrandPrix"], bad_traj["Driver"]))
        keep_mask = [
            (y, gp, drv) not in bad_keys
            for y, gp, drv in zip(df["Year"], df["GrandPrix"], df["Driver"])
        ]
        df = df[keep_mask].copy().reset_index(drop=True)

    # Fast single-pass NumPy repair for TyreLife across sorted (Year, GrandPrix, Driver, LapNumber)
    df = df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)
    tl_arr = df["TyreLife"].to_numpy(dtype=float).copy()
    st_arr = df["Stint"].to_numpy(dtype=int)
    yr_arr = df["Year"].to_numpy()
    gp_arr = df["GrandPrix"].to_numpy()
    dr_arr = df["Driver"].to_numpy()
    for i in range(len(tl_arr)):
        same_traj = (i > 0) and (yr_arr[i] == yr_arr[i - 1]) and (gp_arr[i] == gp_arr[i - 1]) and (dr_arr[i] == dr_arr[i - 1])
        if np.isnan(tl_arr[i]) or tl_arr[i] < 1.0:
            if (not same_traj) or (st_arr[i] != st_arr[i - 1]):
                tl_arr[i] = 1.0
            else:
                tl_arr[i] = tl_arr[i - 1] + 1.0
    df["TyreLife"] = np.round(tl_arr).astype(int)

    # Infer FreshTyre where missing: TyreLife == 1 at first lap of stint
    stint_first_tl = df.groupby(["Year", "GrandPrix", "Driver", "Stint"])["TyreLife"].transform("first")
    df["FreshTyre"] = df["FreshTyre"].fillna((stint_first_tl <= 1).astype(int)).astype(int)

    # Backfill Team per (Year, Driver) if any lap missed API merge
    df["Team"] = df["Team"].replace(["nan", "Unknown"], np.nan)
    df["Team"] = df.groupby(["Year", "Driver"])["Team"].transform(lambda s: s.ffill().bfill()).fillna("Unknown")

    # Bug Fix: Unique Positions 1..N per (Year, GrandPrix, LapNumber)
    df["Position"] = pd.to_numeric(df["Position"], errors="coerce")
    df = df.sort_values(
        ["Year", "GrandPrix", "LapNumber", "Position", "CumSessionTime"],
        na_position="last",
    ).reset_index(drop=True)
    df["Position"] = df.groupby(["Year", "GrandPrix", "LapNumber"]).cumcount() + 1

    # Race-level static context: TotalLaps, FieldSize, StartingPosition == 0 fix
    df["TotalLaps"] = df.groupby(["Year", "GrandPrix"])["LapNumber"].transform("max").astype(int)
    df["LapsRemaining"] = (df["TotalLaps"] - df["LapNumber"]).astype(int)
    df["RaceProgress"] = (df["LapNumber"] / df["TotalLaps"]).round(4)
    df["EstimatedFuelKg"] = (110.0 * (1.0 - (df["LapNumber"] - 1) / df["TotalLaps"])).round(2)

    df["FieldSize"] = df.groupby(["Year", "GrandPrix"])["Driver"].transform("nunique").astype(int)
    df["StartingPosition"] = pd.to_numeric(df["StartingPosition"], errors="coerce").fillna(df["FieldSize"]).round().astype(int)
    df["PitLaneStart"] = (df["StartingPosition"] <= 0).astype(int)
    df["StartingPosition"] = np.where(df["StartingPosition"] <= 0, df["FieldSize"], df["StartingPosition"]).astype(int)
    df["NormalizedPosition"] = ((df["Position"] - 1) / np.maximum(df["FieldSize"] - 1, 1)).round(4)

    # Pirelli C1-C5 compound hardness mapping
    df["PirelliHardC"] = df["GrandPrix"].map(lambda g: CIRCUIT_PIRELLI_ALLOCATION.get(g, (2, 3, 4))[0])
    df["PirelliMediumC"] = df["GrandPrix"].map(lambda g: CIRCUIT_PIRELLI_ALLOCATION.get(g, (2, 3, 4))[1])
    df["PirelliSoftC"] = df["GrandPrix"].map(lambda g: CIRCUIT_PIRELLI_ALLOCATION.get(g, (2, 3, 4))[2])
    df["CompoundHardnessC"] = np.select(
        [
            df["Compound"] == "HARD",
            df["Compound"] == "MEDIUM",
            df["Compound"] == "SOFT",
            df["Compound"] == "INTERMEDIATE",
            df["Compound"] == "WET",
        ],
        [df["PirelliHardC"], df["PirelliMediumC"], df["PirelliSoftC"], 6, 7],
        default=3,
    ).astype(int)

    # -----------------------------------------------------------------------
    # Bug Fix: Unified Pit Action Alignment (Strictly Decision Lap = In-Lap t!)
    # -----------------------------------------------------------------------
    df = df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)
    g_drv = df.groupby(["Year", "GrandPrix", "Driver"], sort=False)

    next_stint = g_drv["Stint"].shift(-1)
    next_comp = g_drv["Compound"].shift(-1)
    next_tl = g_drv["TyreLife"].shift(-1)
    next_inc = g_drv["IncidentStatus"].shift(-1)

    stint_transition = next_stint.notna() & (
        (next_stint > df["Stint"])
        | ((next_tl < df["TyreLife"]) & (df["TyreLife"] >= 2))
    )
    ff1_orig_pit = (df["Year"] <= 2022) & (df["PittedThisLap"].astype(bool)) & next_comp.notna()
    of1_shifted_pit = (df["Year"] >= 2023) & (g_drv["PittedThisLap"].shift(-1).fillna(False).astype(bool))
    api_in_pit = df["IsPitInLapRaw"].fillna(0).astype(int) == 1

    raw_transition = stint_transition | ff1_orig_pit | of1_shifted_pit | api_in_pit
    is_red_flag_window = (df["IncidentStatus"] == "Red Flag") | (next_inc == "Red Flag")
    has_measured_pit = df["ActualPitLaneDuration"].notna()
    df["ChangedTyreUnderRedFlag"] = (raw_transition & is_red_flag_window & (~has_measured_pit) & (~api_in_pit)).astype(int)

    df["ActionPit"] = (raw_transition & (df["ChangedTyreUnderRedFlag"] == 0) & next_comp.notna()).astype(int)
    df["IsPitInLap"] = df["ActionPit"]
    df["IsPitOutLap"] = g_drv["ActionPit"].shift(1).fillna(0).astype(int)
    df["NextCompound"] = np.where(df["ActionPit"] == 1, next_comp, "STAY_OUT")
    df["ActionCode"] = df["NextCompound"].map(ACTION_MAP).fillna(0).astype(int)
    df["StopsCompleted"] = g_drv["IsPitOutLap"].cumsum().astype(int)

    # Fast NumPy pass for MandatoryCompoundSatisfied (D) and TargetNextPitLap
    n_rows = len(df)
    yr_a = df["Year"].to_numpy()
    gp_a = df["GrandPrix"].to_numpy()
    dr_a = df["Driver"].to_numpy()
    comp_a = df["Compound"].to_numpy()
    rain_a = df["Rainfall"].to_numpy(dtype=int)
    lap_a = df["LapNumber"].to_numpy(dtype=int)
    pit_a = df["ActionPit"].to_numpy(dtype=int)

    dry_cnt_out = np.zeros(n_rows, dtype=int)
    wet_used_out = np.zeros(n_rows, dtype=int)
    mand_sat_out = np.zeros(n_rows, dtype=int)
    next_pit_lap_out = np.full(n_rows, -1, dtype=int)
    laps_to_pit_out = np.full(n_rows, -1, dtype=int)

    seen_dry: set[str] = set()
    wet_flag = 0
    for i in range(n_rows):
        if i == 0 or yr_a[i] != yr_a[i - 1] or gp_a[i] != gp_a[i - 1] or dr_a[i] != dr_a[i - 1]:
            seen_dry = set()
            wet_flag = 0
        c = comp_a[i]
        if c in DRY_COMPOUNDS:
            seen_dry.add(c)
        if c in WET_COMPOUNDS or rain_a[i] == 1:
            wet_flag = 1
        dc = len(seen_dry)
        dry_cnt_out[i] = dc
        wet_used_out[i] = wet_flag
        mand_sat_out[i] = 1 if (dc >= 2 or wet_flag == 1) else 0

    upcoming_pit = -1
    for i in range(n_rows - 1, -1, -1):
        if i == n_rows - 1 or yr_a[i] != yr_a[i + 1] or gp_a[i] != gp_a[i + 1] or dr_a[i] != dr_a[i + 1]:
            upcoming_pit = -1
        if pit_a[i] == 1:
            upcoming_pit = lap_a[i]
        if upcoming_pit != -1:
            next_pit_lap_out[i] = upcoming_pit
            laps_to_pit_out[i] = upcoming_pit - lap_a[i]

    df["DistinctDryCompoundsUsed"] = dry_cnt_out
    df["WetOrInterUsed"] = wet_used_out
    df["MandatoryCompoundSatisfied"] = mand_sat_out
    df["TargetNextPitLap"] = next_pit_lap_out
    df["TargetLapsToNextPit"] = laps_to_pit_out

    # -----------------------------------------------------------------------
    # LapTime Cleaning, Empirical Pit Loss & Leak-Free Team Base Pace
    # -----------------------------------------------------------------------
    df["LapTime"] = pd.to_numeric(df["LapTime"], errors="coerce")
    race_lap_median = df.groupby(["Year", "GrandPrix", "LapNumber"])["LapTime"].transform("median")
    circuit_median = df.groupby("GrandPrix")["LapTime"].transform("median")
    df["LapTime"] = df["LapTime"].fillna(race_lap_median).fillna(circuit_median).fillna(90.0).round(3)

    g_drv = df.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    df["PrevLapTime"] = g_drv["LapTime"].shift(1).fillna(df["LapTime"]).round(3)

    is_clean_green = (
        (df["IncidentStatus"] == "Green")
        & (df["IsPitInLap"] == 0)
        & (df["IsPitOutLap"] == 0)
        & (df["LapNumber"] > 1)
        & (df["Rainfall"] == 0)
    )
    clean_laps = df[is_clean_green]
    lap_clean_med = clean_laps.groupby(["Year", "GrandPrix", "LapNumber"])["LapTime"].median().rename("LapCleanMedian")
    df = df.merge(lap_clean_med, on=["Year", "GrandPrix", "LapNumber"], how="left")
    df["LapCleanMedian"] = df.groupby(["Year", "GrandPrix"])["LapCleanMedian"].transform(lambda s: s.ffill().bfill())
    df["LapCleanMedian"] = df["LapCleanMedian"].fillna(df["LapTime"])
    df["CleanGreenPaceDelta"] = (df["LapTime"] - df["LapCleanMedian"]).clip(-15.0, 40.0).round(3)

    # Stint degradation indicator: current LapTime minus best lap in this stint so far (leak-free!)
    df = df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)
    stint_running_min = df.groupby(["Year", "GrandPrix", "Driver", "Stint"], sort=False)["LapTime"].cummin()
    df["LapTimeTrendStint"] = (df["LapTime"] - stint_running_min).clip(0.0, 30.0).round(3)

    # Actual Net Pit Time Loss vs. cars STAYING OUT on the exact same race lap (captures true SC/VSC discount!)
    stay_out_mask = (df["IsPitInLap"] == 0) & (df["IsPitOutLap"] == 0)
    same_lap_stayout_med = (
        df[stay_out_mask]
        .groupby(["Year", "GrandPrix", "LapNumber"])["LapTime"]
        .median()
        .rename("SameLapStayOutMed")
    )
    df = df.merge(same_lap_stayout_med, on=["Year", "GrandPrix", "LapNumber"], how="left")
    df["SameLapStayOutMed"] = df["SameLapStayOutMed"].fillna(df["LapCleanMedian"])

    df = df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)
    g_drv = df.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    next_lap_time = g_drv["LapTime"].shift(-1)
    next_stayout_med = g_drv["SameLapStayOutMed"].shift(-1)
    raw_net_loss = (df["LapTime"] + next_lap_time) - (df["SameLapStayOutMed"] + next_stayout_med)
    df["ActualNetPitTimeLoss"] = np.where(
        (df["ActionPit"] == 1) & raw_net_loss.between(2.0, 50.0),
        raw_net_loss.round(3),
        np.nan,
    )

    pit_samples = df[df["ActionPit"] == 1].copy()
    gp_green_loss = pit_samples[pit_samples["IncidentStatus"] == "Green"].groupby("GrandPrix")["ActualNetPitTimeLoss"].median()
    green_med_val = pit_samples[pit_samples["IncidentStatus"] == "Green"]["ActualNetPitTimeLoss"].median()
    overall_green_loss = float(green_med_val) if pd.notna(green_med_val) else 22.5
    vsc_med_val = pit_samples[pit_samples["IncidentStatus"] == "VSC"]["ActualNetPitTimeLoss"].median()
    sc_med_val = pit_samples[pit_samples["IncidentStatus"] == "Safety Car"]["ActualNetPitTimeLoss"].median()
    gp_vsc_ratio = np.clip((float(vsc_med_val) if pd.notna(vsc_med_val) else 13.5) / overall_green_loss, 0.35, 0.80)
    gp_sc_ratio = np.clip((float(sc_med_val) if pd.notna(sc_med_val) else 11.0) / overall_green_loss, 0.25, 0.75)

    df["CircuitPitLossGreen"] = df["GrandPrix"].map(gp_green_loss).fillna(overall_green_loss).round(2)
    df["CircuitPitLossVSC"] = (df["CircuitPitLossGreen"] * gp_vsc_ratio).round(2)
    df["CircuitPitLossSC"] = (df["CircuitPitLossGreen"] * gp_sc_ratio).round(2)

    pit_samples["PitDeltaVsCircuit"] = pit_samples["ActualNetPitTimeLoss"] - pit_samples["GrandPrix"].map(gp_green_loss)
    team_pit_delta = (
        pit_samples[pit_samples["IncidentStatus"] == "Green"]
        .groupby("Team")["PitDeltaVsCircuit"]
        .median()
        .clip(-1.5, 2.0)
        .fillna(0.0)
        .to_dict()
    )
    df["TeamPitDelta"] = df["Team"].map(team_pit_delta).fillna(0.0).round(2)

    base_expected_loss = np.select(
        [
            df["IncidentStatus"] == "Safety Car",
            df["IncidentStatus"] == "VSC",
            df["IncidentStatus"] == "Red Flag",
        ],
        [df["CircuitPitLossSC"], df["CircuitPitLossVSC"], 0.0],
        default=df["CircuitPitLossGreen"],
    )
    df["ExpectedPitTimeLoss"] = np.maximum(
        0.0, base_expected_loss + np.where(df["IncidentStatus"] == "Red Flag", 0.0, df["TeamPitDelta"])
    ).round(2)

    # Circuit Overtake Difficulty (0..1)
    g_drv = df.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    pos_chg = (
        (df["Position"] != g_drv["Position"].shift(1))
        & (df["LapNumber"] > 2)
        & (df["IsPitInLap"] == 0)
        & (df["IsPitOutLap"] == 0)
        & (df["IncidentStatus"] == "Green")
    )
    df["_non_pit_pass"] = pos_chg.astype(int)
    pass_rate = df.groupby("GrandPrix")["_non_pit_pass"].mean()
    min_pr = float(pass_rate.min())
    max_pr = float(pass_rate.max()) if float(pass_rate.max()) > min_pr else min_pr + 1e-6
    overtake_diff = 1.0 - ((pass_rate - min_pr) / (max_pr - min_pr))
    df["CircuitOvertakeDifficulty"] = df["GrandPrix"].map(overtake_diff).fillna(0.5).round(3)
    df = df.drop(columns=["_non_pit_pass"])

    # Leak-free TeamRollingPaceDelta (strictly from PRIOR races!)
    orig_order = base[["Year", "GrandPrix"]].drop_duplicates().reset_index(drop=True)
    orig_order["RaceSeq"] = np.arange(len(orig_order))
    df = df.merge(orig_order, on=["Year", "GrandPrix"], how="left")

    is_clean_green_now = (
        (df["IncidentStatus"] == "Green")
        & (df["IsPitInLap"] == 0)
        & (df["IsPitOutLap"] == 0)
        & (df["LapNumber"] > 1)
        & (df["Rainfall"] == 0)
    )
    race_team_pace = (
        df[is_clean_green_now]
        .groupby(["RaceSeq", "Year", "GrandPrix", "Team"])["CleanGreenPaceDelta"]
        .median()
        .reset_index()
        .sort_values(["Team", "RaceSeq"])
    )
    race_team_pace["TeamRollingPaceDelta"] = (
        race_team_pace.groupby("Team")["CleanGreenPaceDelta"]
        .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        .fillna(0.0)
        .clip(-2.5, 3.0)
        .round(3)
    )
    df = df.merge(race_team_pace[["RaceSeq", "Team", "TeamRollingPaceDelta"]], on=["RaceSeq", "Team"], how="left")
    df["TeamRollingPaceDelta"] = df["TeamRollingPaceDelta"].fillna(0.0)

    # -----------------------------------------------------------------------
    # Gaps, Gap Trends, Rival Undercut Features & Fast Traffic Rejoin Estimation
    # -----------------------------------------------------------------------
    gap_ahead_num, is_lapped_a = parse_gap_column(df["GapToCarAhead"])
    gap_behind_num, _ = parse_gap_column(df["GapToCarBehind"])
    df["IsLapped"] = is_lapped_a

    df = df.sort_values(["Year", "GrandPrix", "LapNumber", "Position"]).reset_index(drop=True)
    df["HasCarAhead"] = (df["Position"] > 1).astype(int)
    max_pos_on_lap = df.groupby(["Year", "GrandPrix", "LapNumber"])["Position"].transform("max")
    df["HasCarBehind"] = (df["Position"] < max_pos_on_lap).astype(int)

    g_lap = df.groupby(["Year", "GrandPrix", "LapNumber"], sort=False)
    cum_diff_ahead = (df["CumSessionTime"] - g_lap["CumSessionTime"].shift(1)).clip(0.0, 90.0)
    gap_ahead_clean = np.where(df["Position"] == 1, 0.0, pd.Series(gap_ahead_num, index=df.index).fillna(cum_diff_ahead).fillna(2.5))
    df["GapToCarAhead"] = np.clip(gap_ahead_clean, 0.0, 90.0).round(3)

    next_car_gap_ahead = g_lap["GapToCarAhead"].shift(-1)
    df["GapToCarBehind"] = np.where(
        df["HasCarBehind"] == 0,
        99.0,
        pd.Series(next_car_gap_ahead, index=df.index).fillna(pd.Series(gap_behind_num, index=df.index)).fillna(2.5),
    )
    df["GapToCarBehind"] = np.clip(df["GapToCarBehind"], 0.0, 99.0).round(3)
    df["GapToLeader"] = df.groupby(["Year", "GrandPrix", "LapNumber"], sort=False)["GapToCarAhead"].cumsum().round(3)

    # Fast NumPy slice loop over race-laps for pit-rejoin traffic estimation
    gaps_all = df["GapToLeader"].to_numpy(dtype=float)
    loss_all = df["ExpectedPitTimeLoss"].to_numpy(dtype=float)
    rejoin_pos_all = np.ones(len(df), dtype=int)
    cars_win_all = np.zeros(len(df), dtype=int)
    clean_air_all = np.full(len(df), 99.0, dtype=float)

    for idx_arr in df.groupby(["Year", "GrandPrix", "LapNumber"], sort=False).indices.values():
        g_slice = gaps_all[idx_arr]
        l_slice = loss_all[idx_arr]
        m = len(g_slice)
        for j in range(m):
            ng = g_slice[j] + l_slice[j]
            others = np.delete(g_slice, j)
            ahead_m = others < ng
            rejoin_pos_all[idx_arr[j]] = int(np.sum(ahead_m)) + 1
            if m > 1:
                cars_win_all[idx_arr[j]] = int(np.sum(np.abs(others - ng) <= 2.5))
                if np.any(ahead_m):
                    clean_air_all[idx_arr[j]] = min(99.0, max(0.0, round(float(ng - np.max(others[ahead_m])), 3)))

    df["EstimatedRejoinPosition"] = rejoin_pos_all
    df["CarsInPitWindow"] = cars_win_all
    df["RejoinCleanAirGap"] = clean_air_all

    # Rival Context on same lap
    df["PittedPrevLap"] = df["IsPitOutLap"]
    g_lap = df.groupby(["Year", "GrandPrix", "LapNumber"], sort=False)
    df["AheadCompound"] = g_lap["Compound"].shift(1).fillna("NONE")
    df["AheadTyreLife"] = g_lap["TyreLife"].shift(1).fillna(0).astype(int)
    df["AheadLapTime"] = g_lap["LapTime"].shift(1).fillna(df["LapTime"]).round(3)
    df["AheadPittedPrevLap"] = g_lap["PittedPrevLap"].shift(1).fillna(0).astype(int)

    df["BehindCompound"] = g_lap["Compound"].shift(-1).fillna("NONE")
    df["BehindTyreLife"] = g_lap["TyreLife"].shift(-1).fillna(0).astype(int)
    df["BehindLapTime"] = g_lap["LapTime"].shift(-1).fillna(df["LapTime"]).round(3)
    df["BehindPittedPrevLap"] = g_lap["PittedPrevLap"].shift(-1).fillna(0).astype(int)

    # Gap Trends & DRS availability
    df = df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)
    g_drv = df.groupby(["Year", "GrandPrix", "Driver"], sort=False)
    df["PrevGapToCarAhead"] = g_drv["GapToCarAhead"].shift(1).fillna(df["GapToCarAhead"]).round(3)
    df["PrevGapToCarBehind"] = g_drv["GapToCarBehind"].shift(1).fillna(df["GapToCarBehind"]).round(3)
    df["GapAheadDelta"] = (df["GapToCarAhead"] - df["PrevGapToCarAhead"]).clip(-30.0, 30.0).round(3)
    df["GapBehindDelta"] = (df["GapToCarBehind"] - df["PrevGapToCarBehind"]).clip(-30.0, 30.0).round(3)

    df["DRS_Available"] = (
        (df["Position"] > 1)
        & (df["GapToCarAhead"] <= 1.0)
        & (df["IncidentStatus"] == "Green")
        & (df["Rainfall"] == 0)
        & (df["LapNumber"] >= 3)
    ).astype(int)

    df["TrackTempDelta3"] = (df["TrackTemp"] - g_drv["TrackTemp"].shift(3).fillna(df["TrackTemp"])).round(2)
    df["HumidityDelta3"] = (df["Humidity"] - g_drv["Humidity"].shift(3).fillna(df["Humidity"])).round(2)

    # LapsSinceLastSC via compact race-lap lookup (strictly 1 row per Year, GrandPrix, LapNumber)
    sev_rank = {"Green": 0, "Yellow Flag": 1, "VSC": 2, "Safety Car": 3, "Red Flag": 4}
    inv_sev = {v: k for k, v in sev_rank.items()}
    df["_inc_sev"] = df["IncidentStatus"].map(sev_rank).fillna(0).astype(int)
    race_lap_inc = (
        df.groupby(["Year", "GrandPrix", "LapNumber"], as_index=False)["_inc_sev"]
        .max()
        .sort_values(["Year", "GrandPrix", "LapNumber"])
    )
    race_lap_inc["IncidentStatus"] = race_lap_inc["_inc_sev"].map(inv_sev)
    df = df.drop(columns=["_inc_sev"])
    lsc_vals = []
    cur_key = None
    last_sc_lap = -99
    for y_v, gp_v, ln_v, inc_v in zip(
        race_lap_inc["Year"], race_lap_inc["GrandPrix"], race_lap_inc["LapNumber"], race_lap_inc["IncidentStatus"]
    ):
        if (y_v, gp_v) != cur_key:
            cur_key = (y_v, gp_v)
            last_sc_lap = -99
        if inc_v in ("Safety Car", "VSC", "Red Flag"):
            last_sc_lap = ln_v
            lsc_vals.append(0)
        else:
            lsc_vals.append(min(99, ln_v - last_sc_lap) if last_sc_lap > 0 else 99)
    race_lap_inc["LapsSinceLastSC"] = lsc_vals
    df = df.merge(race_lap_inc[["Year", "GrandPrix", "LapNumber", "LapsSinceLastSC"]], on=["Year", "GrandPrix", "LapNumber"], how="left")
    df["LapsSinceLastSC"] = df["LapsSinceLastSC"].fillna(99).astype(int)

    # Final Outcomes: FinalPosition, PositionsGained, IsDNF, PointsScored
    df = df.sort_values(["Year", "GrandPrix", "Driver", "LapNumber"]).reset_index(drop=True)
    drv_last_lap = df.groupby(["Year", "GrandPrix", "Driver"])["LapNumber"].transform("max")
    drv_last_pos = df.groupby(["Year", "GrandPrix", "Driver"])["Position"].transform("last")

    df["FinalPosition"] = pd.to_numeric(df["OfficialFinalPos"], errors="coerce").fillna(drv_last_pos).round().astype(int)
    heuristic_dnf = (drv_last_lap < (df["TotalLaps"] - 3)).astype(int)
    df["IsDNF"] = pd.to_numeric(df["IsDNF_API"], errors="coerce").fillna(heuristic_dnf).round().astype(int)
    df["FinishStatus"] = np.where(
        df["FinishStatus"].isna() | (df["FinishStatus"] == "Unknown"),
        np.where(df["IsDNF"] == 1, "DNF", "Finished"),
        df["FinishStatus"],
    )
    df["PositionsGained"] = (df["StartingPosition"] - df["FinalPosition"]).astype(int)
    fallback_pts = pd.Series(
        np.where(df["IsDNF"] == 1, 0.0, df["FinalPosition"].map(F1_POINTS_MAP).fillna(0.0)),
        index=df.index,
    )
    df["PointsScored"] = pd.to_numeric(df["OfficialPoints"], errors="coerce").fillna(fallback_pts)

    for sec_col, frac in [("Sector1Time", 0.30), ("Sector2Time", 0.38), ("Sector3Time", 0.32)]:
        df[sec_col] = pd.to_numeric(df[sec_col], errors="coerce").fillna(df["LapTime"] * frac).round(3)
    df["SpeedST"] = pd.to_numeric(df["SpeedST"], errors="coerce")
    gp_speed_med = df.groupby("GrandPrix")["SpeedST"].transform("median")
    df["SpeedST"] = df["SpeedST"].fillna(gp_speed_med).fillna(305.0).round(1)

    # Save Circuit Metadata Lookup CSV for the RL Simulator & Streamlit App
    circuit_meta = (
        df.groupby("GrandPrix")
        .agg(
            TypicalTotalLaps=("TotalLaps", lambda s: int(s.mode().iloc[0])),
            MedianCleanLapTime=("LapCleanMedian", "median"),
            PitLossGreen=("CircuitPitLossGreen", "first"),
            PitLossVSC=("CircuitPitLossVSC", "first"),
            PitLossSC=("CircuitPitLossSC", "first"),
            OvertakeDifficulty=("CircuitOvertakeDifficulty", "first"),
            PirelliHardC=("PirelliHardC", "first"),
            PirelliMediumC=("PirelliMediumC", "first"),
            PirelliSoftC=("PirelliSoftC", "first"),
            HistoricalSCRatePerLap=("IncidentStatus", lambda s: round(float((s == "Safety Car").mean()), 4)),
            HistoricalVSCRatePerLap=("IncidentStatus", lambda s: round(float((s == "VSC").mean()), 4)),
            HistoricalRainLapShare=("Rainfall", lambda s: round(float(s.mean()), 4)),
        )
        .reset_index()
        .sort_values("GrandPrix")
    )
    circuit_meta["MedianCleanLapTime"] = circuit_meta["MedianCleanLapTime"].round(3)
    circuit_meta.to_csv(OUTPUT_CIRCUIT_CSV, index=False)

    ordered_cols = [
        "Year", "GrandPrix", "Driver", "Team",
        "TotalLaps", "FieldSize", "StartingPosition", "PitLaneStart",
        "TeamRollingPaceDelta", "TeamPitDelta",
        "CircuitPitLossGreen", "CircuitPitLossVSC", "CircuitPitLossSC", "CircuitOvertakeDifficulty",
        "PirelliHardC", "PirelliMediumC", "PirelliSoftC",
        "LapNumber", "LapsRemaining", "RaceProgress", "EstimatedFuelKg",
        "Position", "NormalizedPosition", "IsLapped",
        "Compound", "CompoundHardnessC", "TyreLife", "FreshTyre", "Stint",
        "StopsCompleted", "DistinctDryCompoundsUsed", "WetOrInterUsed", "MandatoryCompoundSatisfied",
        "LapTime", "PrevLapTime", "CleanGreenPaceDelta", "LapTimeTrendStint",
        "Sector1Time", "Sector2Time", "Sector3Time", "SpeedST",
        "GapToCarAhead", "GapToCarBehind", "HasCarAhead", "HasCarBehind", "GapToLeader",
        "PrevGapToCarAhead", "PrevGapToCarBehind", "GapAheadDelta", "GapBehindDelta", "DRS_Available",
        "AheadCompound", "AheadTyreLife", "AheadLapTime", "AheadPittedPrevLap",
        "BehindCompound", "BehindTyreLife", "BehindLapTime", "BehindPittedPrevLap",
        "ExpectedPitTimeLoss", "EstimatedRejoinPosition", "CarsInPitWindow", "RejoinCleanAirGap",
        "IncidentStatus", "LapsSinceLastSC",
        "AirTemp", "TrackTemp", "TrackTempDelta3",
        "Humidity", "HumidityDelta3", "Pressure", "Rainfall", "WindSpeed", "WindDirection",
        "ActionPit", "NextCompound", "ActionCode",
        "IsPitInLap", "IsPitOutLap", "ChangedTyreUnderRedFlag",
        "ActualPitLaneDuration", "ActualNetPitTimeLoss",
        "TargetNextPitLap", "TargetLapsToNextPit",
        "FinalPosition", "PositionsGained", "PointsScored", "FinishStatus", "IsDNF",
    ]

    df = df.sort_values(["Year", "GrandPrix", "LapNumber", "Position"]).reset_index(drop=True)
    df = df[ordered_cols]

    state_check_cols = [c for c in ordered_cols if c not in ("ActualPitLaneDuration", "ActualNetPitTimeLoss")]
    null_counts = df[state_check_cols].isna().sum()
    bad_nulls = null_counts[null_counts > 0]
    assert bad_nulls.empty, f"Unexpected NaNs in RL columns:\n{bad_nulls}"
    assert df.duplicated(subset=["Year", "GrandPrix", "Driver", "LapNumber"]).sum() == 0, "Duplicate driver-lap rows!"
    assert df.duplicated(subset=["Year", "GrandPrix", "LapNumber", "Position"]).sum() == 0, "Duplicate positions on same lap!"
    assert (df["TyreLife"] >= 1).all(), "TyreLife has values < 1!"
    assert (df["StartingPosition"] >= 1).all(), "StartingPosition has values < 1!"
    assert set(df["IncidentStatus"].unique()).issubset({"Green", "Yellow Flag", "VSC", "Safety Car", "Red Flag"}), "Invalid IncidentStatus!"
    assert set(df["Compound"].unique()).issubset(VALID_COMPOUNDS), "Invalid Compound!"

    df.to_csv(OUTPUT_RL_CSV, index=False)
    print(f"\nSUCCESS! Saved clean RL dataset to: {OUTPUT_RL_CSV}")
    print(f"Saved circuit metadata to: {OUTPUT_CIRCUIT_CSV}")
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns | Races: {df[['Year','GrandPrix']].drop_duplicates().shape[0]}")
    return df


if __name__ == "__main__":
    t_start = time.time()
    build_clean_rl_dataset()
    print(f"Total build time: {time.time() - t_start:.1f}s")
