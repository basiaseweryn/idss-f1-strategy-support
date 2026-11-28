# Resultats val (N = 202 pilotes-courses, 12 courses)


## Evalue dans le simulateur NN  (fidelite : rejeu de la vraie strategie -> position moyenne +0.03 vs reelle, MAE 1.76, corr 0.87)

| politique | pos finale | gain/grille | points | arrets | violations D % | delta pos vs rejeu [IC95] | mieux % | pire % |
|---|---|---|---|---|---|---|---|---|
| replay | 9.12 | +0.95 | 5.10 | 1.36 | 0.0 | +0.00 [+0.00, +0.00] | 0 | 0 |
| one_stop | 8.85 | +1.21 | 5.50 | 1.00 | 0.0 | -0.27 [-0.48, -0.05] | 27 | 9 |
| dqn_nn_s0 | 9.10 | +0.97 | 5.43 | 2.07 | 0.0 | -0.02 [-0.25, +0.21] | 25 | 23 |
| dqn_nn_s1 | 9.16 | +0.90 | 5.35 | 1.99 | 0.0 | +0.04 [-0.20, +0.30] | 26 | 22 |
| dqn_nn_s2 | 9.12 | +0.94 | 5.31 | 2.22 | 0.0 | +0.00 [-0.22, +0.23] | 22 | 22 |
| dqn_rf_s0 | 9.34 | +0.72 | 5.27 | 2.38 | 0.0 | +0.22 [-0.02, +0.48] | 24 | 30 |
| dqn_rf_s1 | 9.10 | +0.97 | 5.09 | 2.28 | 0.0 | -0.02 [-0.25, +0.21] | 25 | 27 |

## Evalue dans le simulateur RF  (fidelite : rejeu de la vraie strategie -> position moyenne +0.29 vs reelle, MAE 1.84, corr 0.86)

| politique | pos finale | gain/grille | points | arrets | violations D % | delta pos vs rejeu [IC95] | mieux % | pire % |
|---|---|---|---|---|---|---|---|---|
| replay | 9.38 | +0.69 | 4.50 | 1.36 | 0.0 | +0.00 [+0.00, +0.00] | 0 | 0 |
| one_stop | 9.23 | +0.84 | 4.88 | 1.00 | 0.0 | -0.15 [-0.35, +0.06] | 28 | 15 |
| dqn_nn_s0 | 9.37 | +0.70 | 4.73 | 2.04 | 0.0 | -0.01 [-0.22, +0.20] | 24 | 22 |
| dqn_nn_s1 | 9.39 | +0.67 | 4.57 | 1.37 | 0.0 | +0.01 [-0.21, +0.24] | 26 | 18 |
| dqn_nn_s2 | 9.48 | +0.58 | 4.57 | 2.07 | 0.0 | +0.10 [-0.10, +0.31] | 21 | 23 |
| dqn_rf_s0 | 9.46 | +0.61 | 4.63 | 2.34 | 0.0 | +0.08 [-0.13, +0.29] | 22 | 23 |
| dqn_rf_s1 | 9.47 | +0.60 | 4.35 | 2.47 | 0.0 | +0.09 [-0.12, +0.30] | 21 | 25 |
