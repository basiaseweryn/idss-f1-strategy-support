# dqn_sim : DQN + simulateurs appris (réseau de neurones et Random Forest)

Partie de Benjamin. Le DQN apprend dans un simulateur dont le **modèle de rythme** est soit un réseau de neurones,
soit un Random Forest ; les autres voitures rejouent leur course réelle.

## Lancer la page Streamlit
Depuis la racine du dépôt (`idss-f1-strategy-support/`) :
```bash
~/.venvs/f1nn/bin/streamlit run app/app.py
```
Page « DQN approach » dans le menu de gauche (enregistrée dans `app/app.py`). Elle charge, depuis `app/models/` :
`dqn_nn.zip`, `dqn_rf.zip` (les deux DQN retenus), `pace_nn.npz`, `pace_rf.pkl` (les deux simulateurs de rythme),
`races.pkl` (courses rejouables), `pace_report.json`, `model_card.json` (quel entraînement a été retenu, avec ses scores).

## Reproduire de bout en bout (depuis `dqn_sim/`)
```bash
PY=~/.venvs/f1nn/bin/python
$PY simdata.py                      # CSV de Florian -> app/models/races.pkl (nettoyage + vérifications)
$PY pace_models.py                  # entraîne et évalue les deux modèles de rythme -> app/models/pace_*
$PY train_dqn_v2.py --sim nn --tag _rj_s0 --seed 0 --steps 1200000 --time_w 0.08 --lr 2.5e-4 --batch 256 \
                    --target_update 2000 --explore_frac 0.4 --val_full
$PY train_dqn_v2.py --sim rf --tag _rj_s0 --seed 0 --steps 600000  --time_w 0.08 --lr 2.5e-4 --batch 256 \
                    --target_update 2000 --explore_frac 0.4 --val_full
$PY evaluate_v2.py --split val --runs dqn_nn_rj_s0_s0 dqn_rf_rj_s0_s0 --out val     # comparaison sur la validation
$PY promote_models.py --nn dqn_nn_rj_s0_s0 --rf dqn_rf_rj_s0_s0                     # copie dans app/models/
$PY evaluate_v2.py --split test --runs dqn_nn_rj_s0_s0 dqn_rf_rj_s0_s0 --out test   # UNE seule fois, à la fin
```

## Fichiers
| Fichier | Rôle |
|---|---|
| `paths.py` | tous les chemins (modèles, courses, runs, résultats) |
| `simdata.py` | nettoie le CSV de Florian (`rl/data/f1_race_states_rl_2021_2026.csv`), construit les courses rejouables |
| `pace_models.py` | réseau de neurones et Random Forest : écart de rythme du pilote par rapport au peloton |
| `env_v2.py` | environnement gymnasium : observation de 44 valeurs, récompense, règle des deux gommes (seulement en course sèche) |
| `train_dqn_v2.py` | entraînement DQN (stable-baselines3), sélection du meilleur point sur la validation |
| `evaluate_v2.py` | évaluation avec IC bootstrap par course, comparaison au rejeu et à l'heuristique « 1 arrêt » |
| `advisor.py` | sorties du rapport : « rentrer maintenant ou dans N tours », feuille de route, replanification |
| `oracle_bound.py` | borne avec connaissance du futur (meilleure stratégie fixe par pilote-course) |
| `ensemble_eval.py` | consensus de plusieurs DQN (moyenne des Q-valeurs) |
| `check_env.py`, `check_fidelity.py` | vérifications rapides de l'environnement et de la fidélité du rejeu |
| `loader.py`, `promote_models.py` | chargement des modèles pour l'app, et copie des modèles retenus dans `app/models/` |
| `phase_a_dropin/` | test du réseau de neurones sous le DQN actuel de Victor, sans l'adapter |
| `experiments/` | entraînements (`runs/`), journaux (`logs/`), résultats (`results/`) |

## Limites connues (voir aussi la page Streamlit)
- La dégradation des pneus apprise des données est faible (~0,015 s/tour par tour d'âge) : le simulateur favorise un seul arrêt.
- Les adversaires ne réagissent pas ; la pluie est mal modélisée ; circuits de validation/test presque tous absents de l'entraînement.
- Le meilleur point de chaque entraînement est choisi sur la validation (légèrement optimiste) ; le test sert une seule fois.
