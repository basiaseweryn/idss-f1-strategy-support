# Resultats test (N = 315 pilotes-courses), degradation x1.0


## Evalue dans le simulateur NN  (rejeu de la vraie strategie : position moyenne -0.84 vs reelle, MAE 2.92, corr 0.72)

| politique | pos finale | gain/grille | points | arrets | arrets sous SC/VSC % | viol. D % | delta pos vs rejeu [IC95 par course] | delta pos vs 1 arret [IC95 par course] |
|---|---|---|---|---|---|---|---|---|
| replay | 8.54 | +1.71 | 8.26 | 2.17 | 14 | 0.0 | +0.00 [+0.00, +0.00] | +1.23 [+0.80, +1.67] |
| one_stop | 7.31 | +2.94 | 9.88 | 0.99 | 5 | 0.0 | -1.23 [-1.67, -0.80] | +0.00 [+0.00, +0.00] |
| one_stop_sc | 7.37 | +2.88 | 9.77 | 0.99 | 17 | 0.0 | -1.17 [-1.59, -0.75] | +0.06 [+0.00, +0.13] |
| dqn_nn_rj_s0_s0 | 7.15 | +3.10 | 10.05 | 1.10 | 14 | 0.0 | -1.39 [-1.85, -0.93] | -0.16 [-0.42, +0.06] |
| dqn_rf_rj_s0_s0 | 7.27 | +2.98 | 9.95 | 1.05 | 4 | 0.0 | -1.27 [-1.76, -0.76] | -0.04 [-0.35, +0.24] |

## Evalue dans le simulateur RF  (rejeu de la vraie strategie : position moyenne -0.28 vs reelle, MAE 2.99, corr 0.71)

| politique | pos finale | gain/grille | points | arrets | arrets sous SC/VSC % | viol. D % | delta pos vs rejeu [IC95 par course] | delta pos vs 1 arret [IC95 par course] |
|---|---|---|---|---|---|---|---|---|
| replay | 9.10 | +1.15 | 7.26 | 2.17 | 14 | 0.0 | +0.00 [+0.00, +0.00] | +1.24 [+0.81, +1.69] |
| one_stop | 7.86 | +2.40 | 8.89 | 0.99 | 5 | 0.0 | -1.24 [-1.69, -0.81] | +0.00 [+0.00, +0.00] |
| one_stop_sc | 7.88 | +2.38 | 8.81 | 0.99 | 17 | 0.0 | -1.23 [-1.65, -0.80] | +0.02 [-0.01, +0.05] |
| dqn_nn_rj_s0_s0 | 7.77 | +2.49 | 8.97 | 1.12 | 12 | 0.0 | -1.34 [-1.77, -0.89] | -0.09 [-0.36, +0.13] |
| dqn_rf_rj_s0_s0 | 7.87 | +2.38 | 8.85 | 1.14 | 5 | 0.0 | -1.23 [-1.63, -0.82] | +0.01 [-0.29, +0.27] |
