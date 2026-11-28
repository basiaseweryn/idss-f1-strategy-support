# Phase A : un simulateur réseau de neurones peut-il remplacer le Random Forest dans l'env de Victor ?

Date : 2026-11-28. Tout est dans `dqn_sim/phase_a_dropin/` ; aucun fichier existant du dépôt n'a été modifié.
Python : `~/.venvs/f1nn/bin/python` (torch, stable-baselines3, sklearn).

## Verdict court

- **Oui, techniquement le NN se branche sans toucher au DQN** : même dict `{'pos','ahead','behind'}`, même `.predict(X (n,23)) -> (n,)`, attribut `n_jobs` accepté, mêmes 23 colonnes dans le même ordre. 3 seeds de DQN sur 30 000 pas tournent sans erreur.
- **Il est ~250 fois plus rapide** (0,029 ms contre 7,3 ms par pas de simulateur) : 30 000 pas de DQN en 7 s (~4 200 pas/s) contre 310 s (~97 pas/s) avec le RF.
- **Qualité de prédiction : équivalente à légèrement meilleure que le RF en généralisation (split par course), mais aucun des deux n'est bon.** Sur la position hors arrêts, les deux sont *moins bons* que la baseline triviale « t+1 = t ». L'avantage des modèles n'existe que sur les tours d'arrêt. Les écarts NN/RF sont modestes et les DQN sont dominés par le bruit de seed ; **je ne peux pas conclure que le NN donne de meilleures stratégies**, seulement qu'il est un simulateur aussi crédible, plus rapide.
- Le facteur qui limite la qualité de la stratégie n'est pas le choix NN/RF mais la structure de l'env/du simulateur (voir « Limites structurelles »).

## Données et protocole

- CSV de Florian `rl/data/f1_race_states_rl_2021_2026.csv` (147 792 lignes), transitions ligne(t) -> cibles (Position, GapToCarAhead, GapToCarBehind) du tour t+1 du même (Year, GrandPrix, Driver). Aucun trou de tours (vérifié : numérotation consécutive), 2 655 pilote-courses.
- Entrée = exactement les 23 colonnes de `rf_feature_columns.pkl` (liste lue avec `pickletools`, sans désérialiser, et comparée à la liste du script : identique). `PittedThisLap = IsPitInLap` ; `Compound_UNKNOWN`, `IncidentStatus_Clear`, `_VSC Ending`, `_Virtual Safety Car` = 0 partout (absentes de ce CSV).
- Split par course avec `race_splits.csv` : train 111 515 transitions (103 courses), val 12 784 (12), test 20 838 (18). Tours d'arrêt (IsPitInLap=1) : 4 400 / 311 / 748.
- Mêmes transitions et même split pour le NN et le RF. Pas de filtre sur `IsDNF` (comme Victor).

## Simulateurs

| | NN (`sim_nn.pkl`) | NN-resid (`sim_nn_resid.pkl`) | RF (`sim_rf_local.pkl`) |
|---|---|---|---|
| Modèle | 3 MLP 23-128-128-1, ReLU | idem, mais la cible est le delta (t+1 − t) | 3 RandomForest, 100 arbres, depth 15 (comme Victor) |
| Entraînement | Adam 1e-3, batch 512, Huber(δ=1) sur cibles standardisées, entrées standardisées, early stopping (patience 12) sur val, plateau LR | idem | MSE (sklearn), pas de val |
| Inférence | numpy pur (poids extraits), 29 µs / 3 prédictions | idem | sklearn n_jobs=1, 7,3 ms / 3 prédictions |
| Taille fichier | 239 Ko | 239 Ko | 36,8 Mo (compress=3) |
| Temps d'entraînement | ~12 s | ~12 s | 26 s (8 cœurs) |

`NN-resid` est une variante non demandée que j'ai ajoutée parce que le NN « direct » doit réapprendre l'identité (position/gaps du tour courant) avec du bruit ; elle expose la même interface (le delta est ré-ajouté dans `.predict`).

## MAE (transition t -> t+1) — détail dans `eval_sims.txt`

MAE sur la position arrondie et bornée comme dans l'env, entre parenthèses ; « pit » = lignes `IsPitInLap=1`.

**Test (18 courses jamais vues, n=20 838, dont 748 arrêts)**

| Modèle | pos (tout) | pos arrondie (tout) | pos pit | ahead (tout) | behind (tout) | behind pit |
|---|---|---|---|---|---|---|
| NN | 0,359 | 0,281 | 1,327 | **4,113** | 5,852 | 13,95 |
| NN-resid | **0,314** | 0,266 | **1,262** | 4,206 | **5,728** | **13,75** |
| RF | 0,358 | 0,291 | 1,412 | 4,572 | 6,551 | 16,95 |
| triviale (t+1=t) | 0,318 | 0,318 | 2,643 | 5,341 | 6,572 | 14,79 |

Hors arrêts (pos, test) : triviale 0,231 < NN-resid 0,278 < RF 0,319 ≈ NN 0,323. **Aucun modèle n'égale « rester pareil » quand il ne se passe rien.**

**Val (12 courses, n=12 784, dont 311 arrêts)** : même classement. pos pit : NN 1,18, NN-resid 1,13, RF 1,29, triviale 2,27. ahead : NN 4,73, RF 5,25, triviale 6,25. behind pit : NN 15,2, RF 18,4, triviale 15,7.

**Train (RF surapprend)** : RF pos pit 0,59 contre 1,41 en test ; ahead 3,51 contre 4,57 ; NN : 1,21 contre 1,33 (écart train/test petit). Le RF mémorise, le NN généralise mieux entre courses.

Points d'attention :
- Les gaps sont à queue lourde (plafonds 90/99 s, voitures doublées) : MAE de 4 à 6 s même pour le meilleur modèle, seulement ~20 % mieux que la triviale. Le simulateur de gaps est faible quel que soit le modèle.
- **Effet moyen d'un arrêt sur GapToCarBehind** (test) : réel +9,9 s ; RF +9,6 (bon), NN +3,5, NN-resid +1,8. Le NN (perte Huber, proche d'une médiane) sous-estime fortement le fait que l'arrêt fait « rentrer dans un paquet » dans les cas à gros gap ; le RF (MSE, moyenne) restitue la moyenne. Pour GapToCarAhead : réel +1,3 ; RF +1,3 ; NN −0,6 ; NN-resid +0,4. Si ces gaps comptaient pour la récompense, ce serait un point faible du NN ; aujourd'hui ils ne servent qu'à l'observation de l'agent.
- Les effectifs d'arrêts en val/test (311/748) sont petits : les écarts de 0,1 en MAE pos pit ne sont pas significatifs, aucun test statistique n'a été fait.

## Intégration dans l'env de Victor (`f1_env_fixed.py`)

Seul changement : le mapping des colonnes d'incident, comme demandé (`NONE->IncidentStatus_Green`, `SC->IncidentStatus_Safety Car`, `VSC->IncidentStatus_VSC`). `diff` avec l'original : 3 blocs (commentaire, dict `INCIDENT_COL`, une ligne). Le `m.n_jobs = 1` est conservé, la logique, la récompense et l'espace d'observation sont identiques.

Effet vérifié (`probe_sims.txt`) : avec le correctif, le statut de piste atteint bien les modèles. À même état (P8, gaps 1,5 s, MEDIUM, tour 20), un arrêt sous Safety Car coûte moins qu'en Green (NN : P8 -> P9,4 contre P13,8 ; RF : P10,1 contre P12,9), cohérent avec la réalité. Sans le correctif (original), l'agent ne verrait jamais cette distinction.

### Problèmes d'interface rencontrés

1. **Pickle du NN et module** : `sim_nn.pkl` référence la classe `sim_nn_lib.NumpyMLPRegressor`. `joblib.load` ne marche que si `sim_nn_lib.py` est importable (même dossier que le script, ou PYTHONPATH). Pour le brancher dans `RF+RL/` il faudra copier `sim_nn_lib.py` à côté de l'env. Seule vraie contrainte du « drop-in ». Alternative si Victor ne veut pas de fichier en plus : sauver les poids en `.npz` et mettre la classe dans l'env.
2. **Anciens pickles** : un pickle créé avant l'ajout de `residual_idx` plantait ; corrigé par un défaut de classe et réentraînement.
3. **Env d'origine : bug d'incident** (déjà connu) corrigé dans la copie. Le RF de Victor `sim_rf.pkl` (entraîné sur l'ancien CSV avec ses propres colonnes) n'a pas été rechargé ici (les .pkl d'un tiers ne sont pas désérialisés) : toute comparaison est avec **mon RF local**, entraîné sur le CSV de Florian.
4. **Sémantique de `PittedThisLap`** : j'ai pris `IsPitInLap` (le pilote rentre à la fin du tour t), ce qui correspond à l'usage de l'env (`pitted = action > 0` au tour courant). Si le `PittedThisLap` du CSV ancien de Victor avait un autre sens (ex. tour de sortie), son RF ne serait pas comparable ; non vérifié.
5. `predict` renvoie float64 `(n,)` ; l'env fait `[0]` puis `float()` : aucun souci.

## DQN (30 000 pas, hyperparamètres de Victor, env corrigé) — `logs_dqn_*/`

Politique déterministe, 20 épisodes départ P8 SOFT (sauf mention) ; `ep_rew_mean` sous exploration (ε final 0,05), moyenne des 10 derniers points ; évolution complète dans `logs_dqn_*/ep_rew_mean.txt` (et `progress.csv`).

| Run | pas/s (entraînement) | ep_rew_mean fin | Épisode du rapport (P8 SOFT) | 20 épisodes : récompense / pos finale / arrêts |
|---|---|---|---|---|
| NN seed 0 | 4 117 | 25,6 | arrêt t5 HARD -> P12, 45,5 | 45,9 ± 3,6 / 11,75 / 1,0 |
| NN seed 1 | 3 839 | 25,9 | arrêt t5 HARD -> P12, 45,5 | 46,8 ± 2,6 / 11,80 / 1,0 |
| NN seed 2 | 4 319 | 29,5 | arrêt t4 HARD -> P12, 21,0 | 22,4 ± 3,3 / 11,80 / 1,0 |
| NN-resid s0 | 4 243 | 17,5 | arrêts t5 MEDIUM, t39 SOFT -> P15, 33,5 | 35,5 ± 6,3 / 14,55 / 2,0 |
| NN-resid s1 | 4 311 | 14,5 | arrêt t4 HARD -> P12, 21,0 | 22,1 ± 4,3 / 11,85 / 1,0 |
| NN-resid s2 | 4 333 | 19,5 | arrêt t4 HARD -> P12, 21,0 | 22,1 ± 4,3 / 11,85 / 1,0 |
| RF seed 0 | 96,7 | 29,5 | arrêts t8 HARD (sous SC), t50 HARD -> P11, 62,5 | 55,3 ± 2,4 / 11,90 / 2,0 |
| RF seed 1 | 95,8 | 20,0 | arrêt t4 HARD -> P10, 34,0 | 34,5 ± 1,5 / 9,95 / 1,0 |

(Les deux runs RF tournaient en parallèle sur 8 cœurs. Le « ~26 pas/s » annoncé dans la consigne n'est pas ce que je mesure : 96 pas/s, avec un RF compressé et n_jobs=1.)

Observations :
- Tous les runs convergent (ep_rew_mean passe de ≈ −90 à +15/+30 en ~12 000 pas) et produisent une stratégie légale (≥ 2 gommes) : le NN fonctionne dans l'env sans adaptation du DQN.
- **La récompense finale est dominée par la graine** : NN seeds 0/1/2 → 45,9 / 46,8 / 22,4 ; RF seeds 0/1 → 55,3 / 34,5. Les intervalles se recouvrent ; avec 2–3 seeds on ne peut pas dire qu'un simulateur donne de meilleurs résultats. Comparer les récompenses entre simulateurs n'a de toute façon pas de sens direct (chacun a sa propre dynamique).
- Presque toutes les politiques arrêtent aux tours 4–5. Cause : la récompense de Victor donne +20 la première fois que la règle des deux gommes est satisfaite après le tour 5, et le simulateur punit peu un arrêt précoce. C'est un artefact de la fonction de récompense/du simulateur, identique avec le RF (le run original de Victor dans `logs_dqn_rf/` arrête aussi au tour 5 puis 37), pas du NN.
- Les 20 épisodes déterministes ont un écart-type faible : seule la graine de l'env varie (gaps initiaux, SC/VSC à 3 %/tour) et les simulateurs sont presque insensibles aux incidents sauf à l'arrêt.

## Limites structurelles (valent pour NN et RF, à discuter avec Victor)

Sondes à politique fixe (`probe_sims.txt`, 10 épisodes, départ P8) :
- Sans arrêt, la position reste P8 pendant les 55 tours (aucune usure, aucun dépassement) : le simulateur ne modélise pas la dégradation des pneus ; seule la pénalité −1,5/tour de la récompense la représente.
- Un arrêt fait perdre 5 à 6 places d'un coup (P8 -> P13/14 au tour 15), puis la position ne se rétablit jamais (la prédiction suivante ≈ la position courante). Un arrêt tardif (tour 25–35) coûte beaucoup moins, d'où une préférence artificielle pour arrêter tard ou tout de suite (+20) selon le simulateur. Un simulateur à un pas de mémoire, sans « fraîcheur du pneu » ni historique, ne peut pas rendre l'effet « undercut/recovery sur plusieurs tours ». Une version à plusieurs tours d'historique ou un modèle de rythme (temps au tour) est la piste évidente pour la suite.
- L'état de l'env (gaps initiaux 0,5–3 s tirés au hasard, pas de voiture pilotée adverses) est hors distribution par rapport aux gaps réels bimodaux (voitures isolées à 90/99).
- Le NN direct (Huber) sous-estime l'effet d'un arrêt sur le gap derrière (voir plus haut) ; une perte MSE, ou prédire (gap, proba « paquet ») serait plus fidèle.

## Ce qui n'est pas vérifié

- Le `sim_rf.pkl` original de Victor n'a pas été chargé (comparaison avec mon RF local uniquement).
- Aucun test de significativité ; 2 à 3 seeds de DQN seulement.
- Pas de réglage d'hyperparamètres du NN (un seul réglage 2×128, deux variantes de cible).
- Pas de calibration sur des courses réelles de bout en bout (rollout multi-tours du simulateur vs course réelle) : seule la prédiction à un pas est évaluée.
- Les `.pkl` du NN ne se chargent que depuis un dossier où `sim_nn_lib.py` est importable.

## Fichiers

- Code : `common.py`, `sim_nn_lib.py`, `train_nn_sim_dropin.py` (`--residual` pour la variante), `train_rf_sim_baseline.py`, `eval_sims.py`, `f1_env_fixed.py`, `train_dqn_generic.py`, `probe_sims_in_env.py`.
- Modèles : `sim_nn.pkl`, `sim_nn_resid.pkl`, `sim_rf_local.pkl` (36,8 Mo), `rf_feature_columns.pkl`.
- Résultats : `eval_sims.txt`, `probe_sims.txt`, `logs_dqn_{nn,nnresid,rf}_s*/` (`resultado_simulacion.txt`, `ep_rew_mean.txt`, `progress.csv`, `log.txt`, `dqn_model.zip`), `run_*.out`.
- Reproduction (depuis `dqn_sim/phase_a_dropin/`) :
  `python train_nn_sim_dropin.py && python train_nn_sim_dropin.py --residual --out sim_nn_resid.pkl && python train_rf_sim_baseline.py && python eval_sims.py && python train_dqn_generic.py --sim sim_nn.pkl --log-dir logs_dqn_nn_s0 --steps 30000 --seed 0`
