# F1 Strategy Dataset Overview

A short, practical guide to **which file contains what**, **what each column means**, and **how to use the values safely** for Reinforcement Learning (RL), Case-Based Reasoning (CBR), and the Streamlit UI.

---

## 1. Which File Should I Use?

All new RL files live inside the dedicated **`rl/`** folder. **Original files in `notebooks/` were never modified.**

| File | Size (Rows × Cols) | Purpose | Who should use it? |
|---|---:|---|---|
| **`rl/data/f1_race_states_rl_2021_2026.csv`** | 147,792 × 89 (55.4 MB) | **Main clean RL dataset (2021–2026, 133 races).** All bugs fixed, missing API data added, RL states/actions/outcomes aligned. | **RL team, Evaluator, Streamlit RL page** |
| **`rl/data/f1_circuit_metadata_rl.csv`** | 31 × 13 (<0.1 MB) | **Circuit lookup table** (1 row per track): typical race length, clean lap time, Green/VSC/SC pit loss, overtake difficulty, Pirelli C1–C5, SC/rain rates. | **RL Simulator & Streamlit dropdown defaults** |
| `notebooks/f1_race_states_combined_2021_2026.csv` | 148,211 × 20 (16.2 MB) | Original combined dataset (untouched). | **Legacy / existing CBR notebook** |
| `notebooks/f1_race_states_2021_2022.csv` | 47,267 × 21 (5.3 MB) | Original raw FastF1 export (2021–2022). | Archive only |
| `notebooks/f1_race_states_2023_2026_2.csv` | 100,944 × 20 (9.3 MB) | Original raw OpenF1 export (2023–2026). | Archive only |
| `rl/data/cache/rl_deltas_ff1_2021_2022.csv`<br>`rl/data/cache/rl_deltas_of1_2023_2026.csv`<br>`rl/data/cache/rl_flags_of1_2023_2026.csv` | 47k / 101k / 5.5k rows | Internal API cache files created by `rl/build_rl_dataset.py` so rebuilding takes ~10 seconds instead of re-fetching APIs. | **Internal cache — do not load directly** |

---

## 2. How to Read One Row of `f1_race_states_rl_2021_2026.csv`

> **1 row = 1 driver at the END of 1 lap** (the exact moment the team decides: *stay out, or pit now?*).

**Concrete example (a pit stop from `SOFT` → `HARD` at the end of Lap 13):**

| Lap | `Compound` | `TyreLife` | `Stint` | `MandatoryCompoundSatisfied` ($D$) | `ActionPit` | `NextCompound` | `IsPitOutLap` | Meaning |
|---:|---|---:|---:|---:|---:|---|---:|---|
| **13** | `SOFT` | `16` | `1` | `0` *(only 1 dry compound)* | **`1`** | **`HARD`** | `0` | Worn tires → team decides to **pit now for HARD** |
| **14** | `HARD` | `1` | `2` | **`1`** *(2 dry compounds used!)* | `0` | `STAY_OUT` | **`1`** | Out-lap on fresh `HARD` tires; rule $D$ now satisfied |

---

## 3. Column Guide: `f1_race_states_rl_2021_2026.csv` (89 Columns)

### A. Identifiers & Static Race Context *(known before Lap 1)*

| Column(s) | Meaning | Values / Units |
|---|---|---|
| `Year`, `GrandPrix`, `Driver`, `Team` | Race season, track name, 3-letter driver code (`VER`, `HAM`), normalized constructor (`Red Bull Racing`, `Ferrari`, `Sauber`, `Racing Bulls`, `Cadillac`, etc.). | `2021–2026`, 31 tracks, 11 teams |
| `TotalLaps`, `FieldSize` | Total laps in this race; number of cars on the grid. | `28–78` laps; `20` cars (2021–2025) or `22` (2026) |
| `StartingPosition`, `PitLaneStart` | Grid position at start (`1` = Pole). Pit-lane starters are fixed to `FieldSize` (`20`/`22`) with `PitLaneStart = 1`. | `1..22`; `0` or `1` |
| `TeamRollingPaceDelta` | **Leak-free** car speed from the team's *previous* 5 races vs. field median (negative = faster car, positive = slower car). | `-1.57` to `+2.62` sec/lap |
| `TeamPitDelta` | How much faster/slower this team's pit crew is compared to the circuit median. | `-1.50` to `+2.00` sec |
| `CircuitPitLossGreen`, `CircuitPitLossVSC`, `CircuitPitLossSC` | Typical net time lost by pitting on this track under Green, VSC, or Safety Car (vs. staying out on that same lap). | Green: `18.9–30.6s`, VSC: `15.2–24.5s`, SC: `14.2–23.0s` |
| `CircuitOvertakeDifficulty` | How hard it is to overtake on this track (derived from historical non-pit passes). | `0.0` (easy, e.g. Spa/Bahrain) to `1.0` (very hard, e.g. Monaco) |
| `PirelliHardC`, `PirelliMediumC`, `PirelliSoftC` | Pirelli tire hardness nominated for this track (`C1` = hardest/most durable, `C5` = softest/fastest). | Integers `1..5` (e.g. Bahrain `1,2,3`; Monaco `3,4,5`) |

---

### B. Live State: Lap, Position, Tires & FIA Rule $D$ *(safe RL Inputs)*

| Column(s) | Meaning | Values / Units |
|---|---|---|
| `LapNumber`, `LapsRemaining`, `RaceProgress` | Current lap, laps left until finish, and fraction completed (`LapNumber / TotalLaps`). | `1..78`, `0..77`, `0.01..1.0` |
| `EstimatedFuelKg` | Approximate fuel left in the tank (cars start ~110 kg and get faster as fuel burns). | `110.0` → `1.4` kg |
| `Position`, `NormalizedPosition`, `IsLapped` | Unique race position on this lap (`1..FieldSize`), scaled `0.0` (P1) to `1.0` (last), and whether the car is ≥1 lap down. | `1..22`; `0.0..1.0`; `0`/`1` |
| `Compound`, `CompoundHardnessC` | Current tire on the car and its numeric hardness scale. | `SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET`; `1..5` (dry), `6` (Inter), `7` (Wet) |
| `TyreLife`, `FreshTyre` | Laps driven on this tire set (**always ≥ 1**; `1` = first lap on set). `FreshTyre = 1` if brand new at stint start, `0` if scrubbed/used in qualifying. | `1..78`; `0`/`1` |
| `Stint`, `StopsCompleted` | Current stint number (`1, 2, 3...`) and real pit stops already completed *before* this lap ends. | `1..7`; `0..6` |
| `DistinctDryCompoundsUsed`, `WetOrInterUsed`, `MandatoryCompoundSatisfied` | **FIA 2-Compound Rule ($D$):** Dry compounds used so far (`0..3`), whether wet tires/rain occurred (`0`/`1`), and **`1` if the driver is legally allowed to finish without another stop** (else `0` → DSQ penalty!). | `0..3`; `0`/`1`; `0`/`1` |

---

### C. Live State: Pace, Gaps, Rivals (Undercut) & Pit-Exit Traffic *(safe RL Inputs)*

| Column(s) | Meaning | Values / Units |
|---|---|---|
| `LapTime`, `PrevLapTime` | Time taken to complete this lap and the previous lap. *(Note: Red Flag stoppages can produce very large values up to ~2600s.)* | Seconds (median `89.8s`) |
| `CleanGreenPaceDelta`, `LapTimeTrendStint` | How much slower/faster this lap is vs. the field median on this lap; and vs. this driver's fastest lap in the current stint (live tire-wear drop-off). | `-15..+40s`; `0..30s` |
| `Sector1Time`, `Sector2Time`, `Sector3Time`, `SpeedST` | Individual sector times and straight-line speed trap. | Seconds; `38–364` km/h (med `300`) |
| `GapToCarAhead`, `GapToCarBehind`, `HasCarAhead`, `HasCarBehind`, `GapToLeader` | Time gaps to the car directly ahead/behind and to P1. **`HasCarAhead = 0` for P1** (`GapToCarAhead = 0.0`); **`HasCarBehind = 0` for last car** (`GapToCarBehind = 99.0`). Lapped cars capped at `90.0s`. | `0..90s`; `0..99s`; `0`/`1`; `0..1678s` |
| `PrevGapToCarAhead`, `PrevGapToCarBehind`, `GapAheadDelta`, `GapBehindDelta` | Previous-lap gaps and 1-lap change (`Gap(t) - Gap(t-1)`). Negative `GapAheadDelta` = closing in on car ahead; negative `GapBehindDelta` = rival behind is catching you. | `-30..+30s` |
| `DRS_Available` | `1` if within `1.0s` of car ahead under Green, dry, Lap ≥ 3. | `0` or `1` |
| `AheadCompound`, `AheadTyreLife`, `AheadLapTime`, `AheadPittedPrevLap` | Tire, age, pace, and whether the car **directly ahead** just pitted (overcut/cover signal). | `NONE` if P1; `0`/`1` |
| `BehindCompound`, `BehindTyreLife`, `BehindLapTime`, `BehindPittedPrevLap` | Tire, age, pace, and whether the car **directly behind** just pitted (**Undercut alert!**). | `NONE` if last; `0`/`1` |
| `ExpectedPitTimeLoss`, `EstimatedRejoinPosition`, `CarsInPitWindow`, `RejoinCleanAirGap` | Expected pit loss *right now* (track + flag + team), predicted position after rejoining, how many cars are within `±2.5s` of pit exit (traffic risk), and predicted gap to car ahead after exit (`99.0` = clean air / P1). | `0..32s`; `1..22`; `0..10` cars; `0..99s` |

---

### D. Live State: Track Status & Weather *(safe RL Inputs)*

| Column(s) | Meaning | Values / Units |
|---|---|---|
| `IncidentStatus`, `LapsSinceLastSC` | Unified track flag state (repaired across 2021–2026) and laps since last SC/VSC/Red Flag (`99` = none yet). | `Green`, `Yellow Flag`, `VSC`, `Safety Car`, `Red Flag`; `0..99` |
| `AirTemp`, `TrackTemp`, `TrackTempDelta3` | Air & asphalt temperature and 3-lap track temp change (cooling often precedes rain). | °C (`TrackTemp` `13.8–57.5°C`) |
| `Humidity`, `HumidityDelta3`, `Pressure`, `Rainfall`, `WindSpeed`, `WindDirection` | Weather sensors (`Rainfall`: `0` = dry, `1` = raining). *Tip: drop `WindDirection` and raw `Pressure` from the RL neural network to avoid memorizing specific circuits.* | `%`, `hPa`, `0`/`1`, `m/s`, `0–360°` |

---

### E. Actions, Pit Measurements & Outcomes *(⚠️ DO NOT FEED AS LIVE INPUTS!)*

> **⚠️ Data Leakage Warning:** Columns in this section describe **what the driver chose** or **what happened later in the race**. Use them only as **RL actions, simulator calibration data, rewards, or evaluation targets** — never as live state inputs!

| Column(s) | Role | Meaning & Values |
|---|---|---|
| `ActionPit`, `NextCompound`, `ActionCode` | **RL Action** | Decision at end of Lap $t$: `ActionPit` (`0`/`1`), chosen compound (`STAY_OUT`, `SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET`), and integer code **`0=Stay, 1=Soft, 2=Medium, 3=Hard, 4=Inter, 5=Wet`**. |
| `IsPitInLap`, `IsPitOutLap`, `ChangedTyreUnderRedFlag` | **Pit Flags** | `IsPitInLap` = `ActionPit` (decision at end of Lap $t$); `IsPitOutLap = 1` on Lap $t+1$ (already known live on the out-lap); `ChangedTyreUnderRedFlag = 1` for free Red-Flag tire swaps (excluded from `ActionPit`). |
| `ActualPitLaneDuration`, `ActualNetPitTimeLoss` | **Simulator Calibration** | Measured pit-lane transit time (`12–93s`) and net 2-lap time lost vs. cars staying out (`2–50s`). **Populated only when `ActionPit == 1`; `NaN` on non-pit laps** (the only columns with `NaN`s). |
| `TargetNextPitLap`, `TargetLapsToNextPit` | **Evaluation Target (Mode 1)** | Lap number of this driver's next pit stop and laps remaining until that stop (**`-1`** if no more stops in the race). |
| `FinalPosition`, `PositionsGained`, `PointsScored`, `FinishStatus`, `IsDNF` | **Reward / Outcome** | Official finishing position (`1..22`), `StartingPosition - FinalPosition` (`-20..+19`), F1 points (`0..25`), status (`Finished`, `Lapped`, `DNF`, `DSQ`, `DNS`), and **`IsDNF = 1` for crashes/mechanical retirements** (filter or handle separately so RL isn't punished for engine failures!). |

---

## 4. Columns in `f1_circuit_metadata_rl.csv` (31 Circuits × 13 Columns)

Quick lookup table used by the RL simulator and Streamlit UI when initializing a race on any circuit:

- `GrandPrix`, `TypicalTotalLaps`, `MedianCleanLapTime` (s)
- `PitLossGreen`, `PitLossVSC`, `PitLossSC` (expected net pit loss in seconds)
- `OvertakeDifficulty` (`0.0` easy → `1.0` Monaco-hard)
- `PirelliHardC`, `PirelliMediumC`, `PirelliSoftC` (`1..5`)
- `HistoricalSCRatePerLap`, `HistoricalVSCRatePerLap`, `HistoricalRainLapShare` (empirical per-lap event probabilities)

---

## 5. Quick Cheat Sheet: Special Values & Gotchas

- **Zero `NaN`s in state features:** Every column except `ActualPitLaneDuration` and `ActualNetPitTimeLoss` (which only exist on pit laps) has **0 missing values**.
- **Boundary sentinels:** `P1` has `GapToCarAhead = 0.0` + `HasCarAhead = 0`; the last car has `GapToCarBehind = 99.0` + `HasCarBehind = 0`; lapped cars have `IsLapped = 1` and gaps capped at `90.0s`.
- **No future pit stop:** `TargetNextPitLap == -1` and `TargetLapsToNextPit == -1`.
- **Rebuilding the dataset:** Run `python rl/build_rl_dataset.py` (~10 seconds using local checkpoints in `rl/data/cache/`; never touches `notebooks/`).
