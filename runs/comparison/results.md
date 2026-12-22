| test run | method | step trans err mean [cm] | median [cm] | ATE w/ GT rot [m] | ATE [% path] | ATE w/ gyro rot [m] | ATE [% path] | end error w/ gyro rot [m] |
|---|---|---|---|---|---|---|---|---|
| 12_21_2020_ec_hallways_run4 | zero | 23.9 | 24.9 | 11.51 | 11.2 | 11.51 | 11.2 | 0.19 |
| 12_21_2020_ec_hallways_run4 | constant | 13.1 | 12.8 | 4.52 | 4.4 | 4.51 | 4.4 | 6.33 |
| 12_21_2020_ec_hallways_run4 | CNN (stacked pair 3D CNN) | 11.1 | 11.5 | 4.73 | 4.6 | 4.74 | 4.6 | 5.91 |
| 12_21_2020_ec_hallways_run4 | Doppler least squares (no learning) | 7.6 | 6.5 | 1.47 | 1.4 | 1.38 | 1.4 | 4.35 |
| 12_21_2020_ec_hallways_run4 | learned Doppler (proposed) | 7.3 | 6.6 | 1.86 | 1.8 | 1.80 | 1.8 | 5.98 |
| 12_21_2020_arpg_lab_run4 | zero | 13.8 | 14.3 | 8.13 | 8.5 | 8.13 | 8.5 | 0.12 |
| 12_21_2020_arpg_lab_run4 | constant | 16.7 | 16.4 | 13.29 | 14.0 | 13.25 | 13.9 | 49.28 |
| 12_21_2020_arpg_lab_run4 | CNN (stacked pair 3D CNN) | 8.7 | 8.4 | 2.67 | 2.8 | 2.66 | 2.8 | 5.66 |
| 12_21_2020_arpg_lab_run4 | Doppler least squares (no learning) | 7.0 | 6.4 | 1.34 | 1.4 | 1.33 | 1.4 | 3.67 |
| 12_21_2020_arpg_lab_run4 | learned Doppler (proposed) | 5.9 | 5.5 | 1.20 | 1.3 | 1.17 | 1.2 | 2.62 |

| test run | rotation err per step [deg]: gyro | CNN | zero | constant | chained orientation err max [deg]: gyro | CNN | CNN own-rotation ATE [m] |
|---|---|---|---|---|---|---|---|
| 12_21_2020_ec_hallways_run4 | 0.41 | 3.69 | 3.67 | 3.68 | 3.7 | 179.9 | 14.42 |
| 12_21_2020_arpg_lab_run4 | 0.31 | 4.05 | 3.74 | 3.74 | 2.6 | 179.5 | 5.87 |
