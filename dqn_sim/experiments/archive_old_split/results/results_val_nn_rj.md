# Resultats val (N = 202 pilotes-courses), degradation x1.0


## Evalue dans le simulateur NN  (rejeu de la vraie strategie : position moyenne +0.03 vs reelle, MAE 1.76, corr 0.87)

| politique | pos finale | gain/grille | points | arrets | arrets sous SC/VSC % | viol. D % | delta pos vs rejeu [IC95 par course] | delta pos vs 1 arret [IC95 par course] |
|---|---|---|---|---|---|---|---|---|
| replay | 9.12 | +0.95 | 5.10 | 1.36 | 23 | 0.0 | +0.00 [+0.00, +0.00] | +0.27 [-0.04, +0.61] |
| one_stop | 8.85 | +1.21 | 5.50 | 1.00 | 7 | 0.0 | -0.27 [-0.61, +0.04] | +0.00 [+0.00, +0.00] |
| one_stop_sc | 8.66 | +1.40 | 5.65 | 1.00 | 29 | 0.0 | -0.46 [-0.78, -0.15] | -0.19 [-0.42, -0.02] |
| dqn_nn_rj_s0_s0 | 8.70 | +1.37 | 5.64 | 1.03 | 15 | 0.0 | -0.42 [-0.67, -0.20] | -0.15 [-0.31, -0.01] |
| dqn_nn_rj_s1_s1 | 8.88 | +1.19 | 5.25 | 1.01 | 10 | 0.0 | -0.24 [-0.55, +0.04] | +0.02 [-0.19, +0.24] |
| dqn_nn_rj_s2_s2 | 8.96 | +1.10 | 5.25 | 1.12 | 7 | 0.0 | -0.16 [-0.48, +0.17] | +0.11 [-0.07, +0.29] |
| dqn_nn_rj_s3_s3 | 8.74 | +1.33 | 5.67 | 1.00 | 7 | 0.0 | -0.38 [-0.67, -0.15] | -0.11 [-0.29, +0.05] |
