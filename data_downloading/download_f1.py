"""Download race results from Jolpica and hourly race-day weather from Open-Meteo."""

import csv
import json
import re
import time
import unicodedata
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


JOLPICA_URL = "https://api.jolpi.ca/ergast/f1"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
RESULT_FIELDS = (
    "season",
    "round",
    "race_name",
    "race_date",
    "race_time_utc",
    "position",
    "grid",
    "driver",
    "driver_id",
    "constructor",
    "laps",
    "status",
)
PIT_FIELDS = ("season", "round", "race_name", "driver_id", "stop", "lap", "time", "duration")
WEATHER_FIELDS = (
    "season",
    "round",
    "race_name",
    "race_date",
    "observed_at",
    "timezone",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
)
HOURLY_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
)


JOLPICA_MIN_INTERVAL = 8  # seconds between Jolpica calls, to stay under its hourly limit
_last_jolpica_call = 0.0


def _get_json(url):
    global _last_jolpica_call
    if url.startswith(JOLPICA_URL):
        time.sleep(max(0.0, JOLPICA_MIN_INTERVAL - (time.monotonic() - _last_jolpica_call)))
        _last_jolpica_call = time.monotonic()
    request = Request(url, headers={"User-Agent": "f1-data-pipeline/1.0"})
    for attempt in range(6):
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
        except (URLError, TimeoutError):
            if attempt == 5:
                raise
        time.sleep(5 * 2**attempt)


def _race_slug(race_name):
    name = re.sub(r"\s+Grand Prix$", "", race_name, flags=re.IGNORECASE)
    normalized = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", normalized.lower()).strip("-")


def _write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _result_rows(race, results):
    return [
        {
            "season": race["season"],
            "round": race["round"],
            "race_name": race["raceName"],
            "race_date": race["date"],
            "race_time_utc": race.get("time", ""),
            "position": result.get("position", ""),
            "grid": result.get("grid", ""),
            "driver": " ".join(
                part
                for part in (
                    result.get("Driver", {}).get("givenName", ""),
                    result.get("Driver", {}).get("familyName", ""),
                )
                if part
            ),
            "driver_id": result.get("Driver", {}).get("driverId", ""),
            "constructor": result.get("Constructor", {}).get("name", ""),
            "laps": result.get("laps", ""),
            "status": result.get("status", ""),
        }
        for result in results
    ]


def _pit_rows(race):
    url = f"{JOLPICA_URL}/{race['season']}/{race['round']}/pitstops.json?limit=200&offset=0"
    races = _get_json(url)["MRData"]["RaceTable"]["Races"]
    stops = races[0].get("PitStops", []) if races else []
    return [
        {"season": race["season"], "round": race["round"], "race_name": race["raceName"],
         "driver_id": stop["driverId"], "stop": stop["stop"], "lap": stop["lap"],
         "time": stop.get("time", ""), "duration": stop.get("duration", "")}
        for stop in stops
    ]


def _race_start_utc(race):
    race_time = race.get("time")
    if not race_time:
        return None
    start = datetime.fromisoformat(f"{race['date']}T{race_time.replace('Z', '+00:00')}")
    return start.replace(tzinfo=timezone.utc) if start.tzinfo is None else start.astimezone(timezone.utc)


def _weather_rows(race):
    location = race["Circuit"]["Location"]
    race_start = _race_start_utc(race)
    if race_start:
        window_start = race_start.replace(minute=0, second=0, microsecond=0)
        window_end = window_start + timedelta(hours=4)
        start_date = window_start.date().isoformat()
        end_date = (window_end - timedelta(hours=1)).date().isoformat()
        weather_timezone = "UTC"
    else:
        warnings.warn(
            f"{race['season']} round {race['round']} has no start time; "
            "downloading the full local race day.",
            RuntimeWarning,
        )
        start_date = end_date = race["date"]
        weather_timezone = "auto"
    params = urlencode(
        {
            "latitude": location["lat"],
            "longitude": location["long"],
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(HOURLY_VARIABLES),
            "timezone": weather_timezone,
        }
    )
    weather = _get_json(f"{OPEN_METEO_URL}?{params}")
    hourly = weather["hourly"]
    rows = []
    for index, observed_at in enumerate(hourly["time"]):
        if race_start:
            timestamp = datetime.fromisoformat(observed_at).replace(tzinfo=timezone.utc)
            if not window_start <= timestamp < window_end:
                continue
        rows.append(
            {
                "season": race["season"],
                "round": race["round"],
                "race_name": race["raceName"],
                "race_date": race["date"],
                "observed_at": observed_at,
                "timezone": weather["timezone"],
                **{variable: hourly[variable][index] for variable in HOURLY_VARIABLES},
            }
        )
    return rows


def download_seasons(start_year=2000, end_year=2025, project_root=None):
    """Write raw results and hourly local race-day weather for each season."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[1]
    raw_root = root / "dataset" / "raw"
    weather_root = root / "dataset" / "weather"
    pit_root = root / "dataset" / "pit_stops"

    for season in range(start_year, end_year + 1):
        schedule_url = f"{JOLPICA_URL}/{season}.json?limit=1000&offset=0"
        races = _get_json(schedule_url)["MRData"]["RaceTable"]["Races"]
        for race in races:
            slug = _race_slug(race["raceName"])
            outputs = [raw_root, weather_root] + ([pit_root] if season >= 2011 else [])
            if all((root_dir / str(season) / f"{slug}.csv").exists() for root_dir in outputs):
                continue  # already downloaded; lets an interrupted run resume
            result_url = (
                f"{JOLPICA_URL}/{season}/{race['round']}/results.json"
                "?limit=200&offset=0"
            )
            race_data = _get_json(result_url)["MRData"]["RaceTable"]["Races"]
            results = race_data[0].get("Results", []) if race_data else []
            _write_csv(
                raw_root / str(season) / f"{slug}.csv",
                RESULT_FIELDS,
                _result_rows(race, results),
            )
            _write_csv(
                weather_root / str(season) / f"{slug}.csv",
                WEATHER_FIELDS,
                _weather_rows(race),
            )
            if season >= 2011:  # Jolpica has no pit-stop data before 2011
                _write_csv(pit_root / str(season) / f"{slug}.csv", PIT_FIELDS, _pit_rows(race))
            print(f"Downloaded {season} {race['raceName']}")


if __name__ == "__main__":
    download_seasons()