# Results val (N = 331 driver-races), degradation x1.0


## Evaluated in the NN simulator  (replay of the real strategy: mean position +0.53 vs real, MAE 2.75, corr 0.71)

| policy | final pos | gain/grid | points | stops | stops under SC/VSC % | D viol. % | delta pos vs replay [95% CI per race] | delta pos vs 1 stop [95% CI per race] |
|---|---|---|---|---|---|---|---|---|
| replay | 9.82 | +0.36 | 5.40 | 2.10 | 23 | 0.0 | +0.00 [+0.00, +0.00] | +1.37 [+0.80, +2.02] |
| one_stop | 8.44 | +1.73 | 7.21 | 0.98 | 3 | 0.0 | -1.37 [-2.02, -0.80] | +0.00 [+0.00, +0.00] |
| one_stop_sc | 8.61 | +1.56 | 7.08 | 0.98 | 19 | 0.0 | -1.21 [-1.84, -0.65] | +0.17 [-0.01, +0.46] |
| dqn_rf_rj_s0_s0 | 8.45 | +1.72 | 7.07 | 1.20 | 4 | 0.0 | -1.37 [-2.02, -0.83] | +0.01 [-0.22, +0.20] |
| dqn_rf_rj_s1_s1 | 8.57 | +1.60 | 7.03 | 1.14 | 7 | 0.0 | -1.25 [-1.92, -0.67] | +0.12 [-0.22, +0.40] |

## Evaluated in the RF simulator  (replay of the real strategy: mean position +0.60 vs real, MAE 2.74, corr 0.72)

| policy | final pos | gain/grid | points | stops | stops under SC/VSC % | D viol. % | delta pos vs replay [95% CI per race] | delta pos vs 1 stop [95% CI per race] |
|---|---|---|---|---|---|---|---|---|
| replay | 9.89 | +0.28 | 5.18 | 2.10 | 23 | 0.0 | +0.00 [+0.00, +0.00] | +1.33 [+0.73, +1.99] |
| one_stop | 8.56 | +1.62 | 7.11 | 0.98 | 3 | 0.0 | -1.33 [-1.99, -0.73] | +0.00 [+0.00, +0.00] |
| one_stop_sc | 8.74 | +1.43 | 6.90 | 0.98 | 19 | 0.0 | -1.15 [-1.82, -0.53] | +0.19 [+0.00, +0.49] |
| dqn_rf_rj_s0_s0 | 8.50 | +1.67 | 7.17 | 1.23 | 4 | 0.0 | -1.38 [-2.01, -0.85] | -0.05 [-0.28, +0.13] |
| dqn_rf_rj_s1_s1 | 8.44 | +1.73 | 7.08 | 1.16 | 6 | 0.0 | -1.44 [-2.13, -0.81] | -0.11 [-0.44, +0.10] |
