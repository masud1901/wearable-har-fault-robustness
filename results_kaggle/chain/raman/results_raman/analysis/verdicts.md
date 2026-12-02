Seeds: 3. Composition-matched classes (N1): ['quartz', 'albite', 'biotite', 'forsterite', 'augite', 'microcline', 'calcite'].

| Prediction | Verdict | Detail |
|---|---|---|
| R0 | supported | Delta(none) = 25.64 (>= 5 required) |
| R1 | supported | Delta(aug w/o bg) = 31.68 vs 0.7 x Delta(none) = 17.95 |
| R2 | not supported | Delta(full aug) = 24.90 vs 0.5 x Delta(none) = 12.82 |
| R3 | not supported | Delta(ALS) = 29.08 vs 0.5 x Delta(none) = 12.82; dusty ALS - aug w/o bg = -8.39 [-8.86, -7.92] pts |
| R4 | not supported | dusty ALS 38.44 vs best Kalman 45.66 |
| R11 | supported | Delta(aug w/o bg + ALS) = 27.47 vs min(ALS 29.08, aug w/o bg 31.68) + 1 |
| R0 (Delta_m) | supported | Delta(none) = 27.45 (>= 5 required) |
| R1 (Delta_m) | supported | Delta(aug w/o bg) = 27.68 vs 0.7 x Delta(none) = 19.21 |
| R2 (Delta_m) | not supported | Delta(full aug) = 24.54 vs 0.5 x Delta(none) = 13.72 |
| R3 (Delta_m) | not supported | Delta(ALS) = 27.08 vs 0.5 x Delta(none) = 13.72; dusty ALS - aug w/o bg = -8.39 [-8.86, -7.92] pts |
| R4 (Delta_m) | not supported | dusty ALS 38.44 vs best Kalman 45.66 |
| R11 (Delta_m) | supported | Delta(aug w/o bg + ALS) = 26.17 vs min(ALS 27.08, aug w/o bg 27.68) + 1 |
| R5 | not supported | highest - lowest cosmic-ray quintile, clean test: als -8.1, aug_full -4.0, aug_wobg +9.7, aug_wobg_als +3.9, chain -7.9, despike -0.7, kf_adaptive -3.1, kf_fixed -5.2, kf_rts -4.2, none +0.8, savgol +4.3 |
| R6 | supported | accuracy fall from highest to lowest SNR quintile: none 13.39, savgol 8.85, kf_rts 5.34 |
| R7 | not supported | clean ALS 67.52 vs none 70.32 |
| R8 | supported | Spearman rho = 0.753 over 110 cells (variant x test set x background quintile) |
| R9 | not supported | failure quintile (6 = never): none 3, aug_wobg 1, als 3, aug_full 1 |
| R10 | not run yet | published Raman models not yet evaluated |
