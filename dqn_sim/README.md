# dqn_sim: DQN + learned simulators (neural network and Random Forest)

Benjamin's part. The DQN learns in a simulator whose **pace model** is either a neural network or a Random Forest;
the other cars replay their real race.

## Run the Streamlit page
From the repository root (`idss-f1-strategy-support/`):
```bash
~/.venvs/f1nn/bin/streamlit run app/app.py
```
Page "DQN approach" in the left menu (registered in `app/app.py`). It loads from `app/models/`:
`dqn_nn.zip`, `dqn_rf.zip` (the two selected DQNs), `dqn_<sim>_seed<k>.zip` (all seeds, they vote for the confidence), `confidence_card.json` (temperature and reference state of `explain.py`), `pace_nn.npz`, `pace_rf.pkl` (the two pace simulators),
`races.pkl` (replayable races), `pace_report.json`, `model_card.json` (which training run was selected, with its scores).

## Reproduce end to end (from `dqn_sim/`)
```bash
PY=~/.venvs/f1nn/bin/python
$PY simdata.py                      # Florian's CSV + 70/15/15 race split -> app/models/races.pkl (cleaning + checks)
$PY pace_models.py                  # trains and evaluates the two pace models -> app/models/pace_*
$PY train_dqn_v2.py --sim nn --tag _rj_s0 --seed 0 --steps 1200000 --time_w 0.08 --lr 2.5e-4 --batch 256 \
                    --target_update 2000 --explore_frac 0.4 --val_full
$PY train_dqn_v2.py --sim rf --tag _rj_s0 --seed 0 --steps 600000  --time_w 0.08 --lr 2.5e-4 --batch 256 \
                    --target_update 2000 --explore_frac 0.4 --val_full
# repeat for seeds 1..3 (NN) and 1 (RF), then:
$PY evaluate_v2.py --split val --runs dqn_nn_rj_s0_s0 dqn_rf_rj_s0_s0 --out val     # comparison on validation
$PY promote_models.py --nn dqn_nn_rj_s0_s0 dqn_nn_rj_s1_s1 dqn_nn_rj_s2_s2 dqn_nn_rj_s3_s3 \
                      --rf dqn_rf_rj_s0_s0 dqn_rf_rj_s1_s1                          # all seeds + best one into app/models/
$PY explain.py --sim nn --runs dqn_nn_rj_s0_s0 dqn_nn_rj_s1_s1 dqn_nn_rj_s2_s2 dqn_nn_rj_s3_s3   # confidence calibration
$PY explain.py --sim rf --runs dqn_rf_rj_s0_s0 dqn_rf_rj_s1_s1
$PY evaluate_v2.py --split test --runs <selected nn run> <selected rf run> --out test   # ONCE, at the very end
$PY podium_analysis.py --split test --nn <selected nn run> --rf <selected rf run> --out podium_test
$PY plot_report_figures.py --nn_run <selected nn run> --rf_run <selected rf run> --results test
```

## Files
| File | Role |
|---|---|
| `paths.py` | all paths (models, races, runs, results) |
| `simdata.py` | cleans Florian's CSV (`rl/data/f1_race_states_rl_2021_2026.csv`), builds the replayable races |
| `pace_models.py` | neural network and Random Forest: the driver's pace gap to the field |
| `env_v2.py` | gymnasium environment: 44-value observation, reward, two-compound rule (dry races only) |
| `train_dqn_v2.py` | DQN training (stable-baselines3), best checkpoint selected on validation |
| `evaluate_v2.py` | evaluation with per-race bootstrap CIs, compared with the replay and the "1 stop" heuristic |
| `advisor.py` | report outputs: "pit now or in N laps", roadmap, re-planning |
| `oracle_bound.py` | bound with knowledge of the future (best fixed strategy per driver-race) |
| `explain.py` | model confidence (softmax of Q + seed vote) and two-line explanation (counterfactual rollouts + occlusion) |
| `podium_analysis.py` | change in final position by group of drivers (near-podium vs the rest) |
| `plot_report_figures.py`, `plot_val_curves.py` | figures of the report |
| `ensemble_eval.py` | consensus of several DQNs (mean of the Q-values) |
| `check_env.py`, `check_fidelity.py` | quick checks of the environment and of the replay fidelity |
| `loader.py`, `promote_models.py` | model loading for the app, and copy of the selected models into `app/models/` |
| `phase_a_dropin/` | test of the neural network under Victor's current DQN, without adapting it |
| `experiments/` | training runs (`runs/`), logs (`logs/`), results (`results/`) |

## Known limitations (see also the Streamlit page)
- Tyre degradation learned from the data is small (~0.015 s/lap per lap of tyre age): the simulator favours a single stop.
- Opponents do not react; rain is poorly modelled; validation/test circuits also appear in training (random whole-race split), so results say nothing about unseen circuits.
- The agent changes little for drivers close to the podium (see the report, limits of the DQN approach).
- The best checkpoint of each training run is selected on validation (slightly optimistic); the test set is used once.
