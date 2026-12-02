# Phase A: can a neural-network simulator replace the Random Forest in Victor's env?

Date: 2026-11-28. Everything is in `dqn_sim/phase_a_dropin/`; no existing file of the repository was modified.
Python: `~/.venvs/f1nn/bin/python` (torch, stable-baselines3, sklearn).

## Short verdict

- **Yes, technically the NN plugs in without touching the DQN**: same dict `{'pos','ahead','behind'}`, same `.predict(X (n,23)) -> (n,)`, `n_jobs` attribute accepted, same 23 columns in the same order. 3 DQN seeds of 30,000 steps run without errors.
- **It is ~250 times faster** (0.029 ms against 7.3 ms per simulator step): 30,000 DQN steps in 7 s (~4,200 steps/s) against 310 s (~97 steps/s) with the RF.
- **Prediction quality: equivalent to slightly better than the RF in generalisation (split by race), but neither is good.** On position outside pit laps, both are *worse* than the naive baseline "t+1 = t". The models only have an advantage on pit laps. The NN/RF differences are modest and the DQNs are dominated by seed noise; **we cannot conclude that the NN gives better strategies**, only that it is an equally credible simulator, and a faster one.
- The factor limiting strategy quality is not the NN/RF choice but the structure of the env/simulator (see "Structural limitations").

## Data and protocol

- Florian's CSV `rl/data/f1_race_states_rl_2021_2026.csv` (147,792 rows), transitions row(t) -> targets (Position, GapToCarAhead, GapToCarBehind) of lap t+1 of the same (Year, GrandPrix, Driver). No missing laps (checked: consecutive numbering), 2,655 driver-races.
- Input = exactly the 23 columns of `rf_feature_columns.pkl` (list read with `pickletools`, without unpickling, and compared with the list in the script: identical). `PittedThisLap = IsPitInLap`; `Compound_UNKNOWN`, `IncidentStatus_Clear`, `_VSC Ending`, `_Virtual Safety Car` = 0 everywhere (absent from this CSV).
- Split by race with `race_splits.csv`: train 111,515 transitions (103 races), val 12,784 (12), test 20,838 (18). Pit laps (IsPitInLap=1): 4,400 / 311 / 748.
- Same transitions and same split for the NN and the RF. No filter on `IsDNF` (like Victor).

## Simulators

| | NN (`sim_nn.pkl`) | NN-resid (`sim_nn_resid.pkl`) | RF (`sim_rf_local.pkl`) |
|---|---|---|---|
| Model | 3 MLPs 23-128-128-1, ReLU | same, but the target is the delta (t+1 − t) | 3 RandomForests, 100 trees, depth 15 (like Victor) |
| Training | Adam 1e-3, batch 512, Huber(δ=1) on standardised targets, standardised inputs, early stopping (patience 12) on val, LR plateau | same | MSE (sklearn), no val |
| Inference | plain numpy (extracted weights), 29 µs / 3 predictions | same | sklearn n_jobs=1, 7.3 ms / 3 predictions |
| File size | 239 KB | 239 KB | 36.8 MB (compress=3) |
| Training time | ~12 s | ~12 s | 26 s (8 cores) |

`NN-resid` is a variant that was not requested; we added it because the "direct" NN has to relearn the identity (position/gaps of the current lap) with some noise. It exposes the same interface (the delta is added back in `.predict`).

## MAE (transition t -> t+1): details in `eval_sims.txt`

"rounded pos" is the MAE on the position rounded and clipped as in the env; "pit" = rows with `IsPitInLap=1`.

**Test (18 unseen races, n=20,838, of which 748 pit laps)**

| Model | pos (all) | rounded pos (all) | pos pit | ahead (all) | behind (all) | behind pit |
|---|---|---|---|---|---|---|
| NN | 0.359 | 0.281 | 1.327 | **4.113** | 5.852 | 13.95 |
| NN-resid | **0.314** | 0.266 | **1.262** | 4.206 | **5.728** | **13.75** |
| RF | 0.358 | 0.291 | 1.412 | 4.572 | 6.551 | 16.95 |
| naive (t+1=t) | 0.318 | 0.318 | 2.643 | 5.341 | 6.572 | 14.79 |

Outside pit laps (pos, test): naive 0.231 < NN-resid 0.278 < RF 0.319 ≈ NN 0.323. **No model matches "stay the same" when nothing happens.**

**Val (12 races, n=12,784, of which 311 pit laps)**: same ranking. pos pit: NN 1.18, NN-resid 1.13, RF 1.29, naive 2.27. ahead: NN 4.73, RF 5.25, naive 6.25. behind pit: NN 15.2, RF 18.4, naive 15.7.

**Train (the RF overfits)**: RF pos pit 0.59 against 1.41 on test; ahead 3.51 against 4.57; NN: 1.21 against 1.33 (small train/test gap). The RF memorises, the NN generalises better across races.

Points to note:
- The gaps have heavy tails (caps at 90/99 s, lapped cars): MAE of 4 to 6 s even for the best model, only ~20 % better than the naive baseline. The gap simulator is weak whatever the model.
- **Mean effect of a stop on GapToCarBehind** (test): real +9.9 s; RF +9.6 (good), NN +3.5, NN-resid +1.8. The NN (Huber loss, close to a median) strongly underestimates that a stop makes the driver "rejoin in a pack" in large-gap cases; the RF (MSE, mean) recovers the mean. For GapToCarAhead: real +1.3; RF +1.3; NN −0.6; NN-resid +0.4. If these gaps counted in the reward, this would be a weak point of the NN; today they are only part of the agent's observation.
- The numbers of pit laps in val/test (311/748) are small: differences of 0.1 in pos pit MAE are not significant, and no statistical test was run.

## Integration into Victor's env (`f1_env_fixed.py`)

Only change: the incident column mapping, as requested (`NONE->IncidentStatus_Green`, `SC->IncidentStatus_Safety Car`, `VSC->IncidentStatus_VSC`). `diff` with the original: 3 blocks (comment, `INCIDENT_COL` dict, one line). `m.n_jobs = 1` is kept; the logic, the reward and the observation space are identical.

Verified effect (`probe_sims.txt`): with the fix, the track status does reach the models. From the same state (P8, gaps 1.5 s, MEDIUM, lap 20), a stop under Safety Car costs less than under Green (NN: P8 -> P9.4 against P13.8; RF: P10.1 against P12.9), consistent with reality. Without the fix (original), the agent would never see this distinction.

### Interface problems encountered

1. **NN pickle and module**: `sim_nn.pkl` references the class `sim_nn_lib.NumpyMLPRegressor`. `joblib.load` only works if `sim_nn_lib.py` is importable (same folder as the script, or PYTHONPATH). To plug it into `RF+RL/`, `sim_nn_lib.py` has to be copied next to the env. This is the only real constraint of the "drop-in". Alternative if Victor does not want an extra file: save the weights as `.npz` and put the class in the env.
2. **Old pickles**: a pickle created before `residual_idx` was added crashed; fixed with a class default and retraining.
3. **Original env: incident bug** (already known), fixed in the copy. Victor's RF `sim_rf.pkl` (trained on the old CSV with its own columns) was not reloaded here (third-party .pkl files are not unpickled): every comparison is against **our local RF**, trained on Florian's CSV.
4. **Semantics of `PittedThisLap`**: we took `IsPitInLap` (the driver pits at the end of lap t), which matches the env usage (`pitted = action > 0` on the current lap). If the `PittedThisLap` of Victor's old CSV had another meaning (e.g. out-lap), his RF would not be comparable; not checked.
5. `predict` returns float64 `(n,)`; the env does `[0]` then `float()`: no issue.

## DQN (30,000 steps, Victor's hyperparameters, fixed env): `logs_dqn_*/`

Deterministic policy, 20 episodes starting P8 SOFT (unless stated otherwise); `ep_rew_mean` under exploration (final ε 0.05), mean of the last 10 points; full evolution in `logs_dqn_*/ep_rew_mean.txt` (and `progress.csv`).

| Run | steps/s (training) | final ep_rew_mean | Report episode (P8 SOFT) | 20 episodes: reward / final pos / stops |
|---|---|---|---|---|
| NN seed 0 | 4,117 | 25.6 | stop L5 HARD -> P12, 45.5 | 45.9 ± 3.6 / 11.75 / 1.0 |
| NN seed 1 | 3,839 | 25.9 | stop L5 HARD -> P12, 45.5 | 46.8 ± 2.6 / 11.80 / 1.0 |
| NN seed 2 | 4,319 | 29.5 | stop L4 HARD -> P12, 21.0 | 22.4 ± 3.3 / 11.80 / 1.0 |
| NN-resid s0 | 4,243 | 17.5 | stops L5 MEDIUM, L39 SOFT -> P15, 33.5 | 35.5 ± 6.3 / 14.55 / 2.0 |
| NN-resid s1 | 4,311 | 14.5 | stop L4 HARD -> P12, 21.0 | 22.1 ± 4.3 / 11.85 / 1.0 |
| NN-resid s2 | 4,333 | 19.5 | stop L4 HARD -> P12, 21.0 | 22.1 ± 4.3 / 11.85 / 1.0 |
| RF seed 0 | 96.7 | 29.5 | stops L8 HARD (under SC), L50 HARD -> P11, 62.5 | 55.3 ± 2.4 / 11.90 / 2.0 |
| RF seed 1 | 95.8 | 20.0 | stop L4 HARD -> P10, 34.0 | 34.5 ± 1.5 / 9.95 / 1.0 |

(The two RF runs were running in parallel on 8 cores. The "~26 steps/s" quoted in the brief is not what we measure: 96 steps/s, with a compressed RF and n_jobs=1.)

Observations:
- All runs converge (ep_rew_mean goes from ≈ −90 to +15/+30 in ~12,000 steps) and produce a legal strategy (≥ 2 compounds): the NN works in the env without adapting the DQN.
- **The final reward is dominated by the seed**: NN seeds 0/1/2 → 45.9 / 46.8 / 22.4; RF seeds 0/1 → 55.3 / 34.5. The intervals overlap; with 2–3 seeds we cannot say that one simulator gives better results. Comparing rewards between simulators has no direct meaning anyway (each has its own dynamics).
- Almost all policies stop on laps 4–5. Cause: Victor's reward gives +20 the first time the two-compound rule is satisfied after lap 5, and the simulator barely penalises an early stop. This is an artefact of the reward function/simulator, identical with the RF (Victor's original run in `logs_dqn_rf/` also stops on lap 5, then 37), not of the NN.
- The 20 deterministic episodes have a low standard deviation: only the env seed varies (initial gaps, SC/VSC at 3 %/lap) and the simulators are almost insensitive to incidents except at the stop.

## Structural limitations (apply to both NN and RF, to discuss with Victor)

Fixed-policy probes (`probe_sims.txt`, 10 episodes, start P8):
- Without a stop, the position stays P8 for all 55 laps (no wear, no overtaking): the simulator does not model tyre degradation; only the −1.5/lap penalty of the reward represents it.
- A stop loses 5 to 6 places at once (P8 -> P13/14 on lap 15), then the position never recovers (the next prediction ≈ the current position). A late stop (lap 25–35) costs much less, hence an artificial preference for stopping late or right away (+20) depending on the simulator. A simulator with a one-step memory, without tyre freshness or history, cannot reproduce the multi-lap undercut/recovery effect. A version with several laps of history or a pace model (lap time) is the obvious next step.
- The env state (initial gaps of 0.5–3 s drawn at random, no opposing driven cars) is out of distribution compared with the real bimodal gaps (isolated cars at 90/99).
- The direct NN (Huber) underestimates the effect of a stop on the gap behind (see above); an MSE loss, or predicting (gap, "pack" probability), would be more faithful.

## What is not verified

- Victor's original `sim_rf.pkl` was not loaded (comparison with our local RF only).
- No significance test; only 2 to 3 DQN seeds.
- No hyperparameter tuning of the NN (a single 2×128 setting, two target variants).
- No calibration on real races end to end (multi-lap rollout of the simulator vs real race): only the one-step prediction is evaluated.
- The NN `.pkl` files only load from a folder where `sim_nn_lib.py` is importable.

## Files

- Code: `common.py`, `sim_nn_lib.py`, `train_nn_sim_dropin.py` (`--residual` for the variant), `train_rf_sim_baseline.py`, `eval_sims.py`, `f1_env_fixed.py`, `train_dqn_generic.py`, `probe_sims_in_env.py`.
- Models: `sim_nn.pkl`, `sim_nn_resid.pkl`, `sim_rf_local.pkl` (36.8 MB), `rf_feature_columns.pkl`.
- Results: `eval_sims.txt`, `probe_sims.txt`, `logs_dqn_{nn,nnresid,rf}_s*/` (`resultado_simulacion.txt`, `ep_rew_mean.txt`, `progress.csv`, `log.txt`, `dqn_model.zip`), `run_*.out`.
- Reproduction (from `dqn_sim/phase_a_dropin/`):
  `python train_nn_sim_dropin.py && python train_nn_sim_dropin.py --residual --out sim_nn_resid.pkl && python train_rf_sim_baseline.py && python eval_sims.py && python train_dqn_generic.py --sim sim_nn.pkl --log-dir logs_dqn_nn_s0 --steps 30000 --seed 0`
