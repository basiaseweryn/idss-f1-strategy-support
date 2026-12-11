# Results test (N = 322 driver-races), degradation x1.0


## Evaluated in the NN simulator  (replay of the real strategy: mean position -0.14 vs real, MAE 2.45, corr 0.76)

| policy | final pos | gain/grid | points | stops | stops under SC/VSC % | D viol. % | delta pos vs replay [95% CI per race] | delta pos vs 1 stop [95% CI per race] |
|---|---|---|---|---|---|---|---|---|
| replay | 8.97 | +1.16 | 6.10 | 2.03 | 12 | 0.0 | +0.00 [+0.00, +0.00] | +1.22 [+0.71, +1.73] |
| one_stop | 7.75 | +2.38 | 7.85 | 0.95 | 6 | 0.0 | -1.22 [-1.73, -0.71] | +0.00 [+0.00, +0.00] |
| one_stop_sc | 7.75 | +2.39 | 7.93 | 0.95 | 24 | 0.0 | -1.23 [-1.74, -0.73] | -0.00 [-0.08, +0.07] |
| dqn_nn_rj_s0_s0 | 7.65 | +2.48 | 8.15 | 1.14 | 6 | 0.0 | -1.32 [-1.92, -0.79] | -0.10 [-0.31, +0.12] |
| dqn_rf_rj_s1_s1 | 7.64 | +2.49 | 8.27 | 1.07 | 3 | 0.0 | -1.33 [-1.89, -0.81] | -0.11 [-0.38, +0.20] |

## Evaluated in the RF simulator  (replay of the real strategy: mean position -0.08 vs real, MAE 2.59, corr 0.75)

| policy | final pos | gain/grid | points | stops | stops under SC/VSC % | D viol. % | delta pos vs replay [95% CI per race] | delta pos vs 1 stop [95% CI per race] |
|---|---|---|---|---|---|---|---|---|
| replay | 9.03 | +1.10 | 6.23 | 2.03 | 12 | 0.0 | +0.00 [+0.00, +0.00] | +1.07 [+0.54, +1.62] |
| one_stop | 7.96 | +2.17 | 7.62 | 0.95 | 6 | 0.0 | -1.07 [-1.62, -0.54] | +0.00 [+0.00, +0.00] |
| one_stop_sc | 7.91 | +2.22 | 7.71 | 0.95 | 24 | 0.0 | -1.12 [-1.68, -0.58] | -0.05 [-0.12, +0.00] |
| dqn_nn_rj_s0_s0 | 7.70 | +2.43 | 8.20 | 1.15 | 4 | 0.0 | -1.33 [-1.87, -0.81] | -0.25 [-0.50, -0.01] |
| dqn_rf_rj_s1_s1 | 7.76 | +2.37 | 8.21 | 1.06 | 4 | 0.0 | -1.28 [-1.84, -0.74] | -0.20 [-0.52, +0.17] |
