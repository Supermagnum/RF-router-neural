# v22 final gate check

Campaign PID 4117394 was stopped before this check. Complete openems-embed-v2.2 samples: 5285. Cascade fails left out of scoring: 16. Scored rows with 145 and 435 MHz labels: 5269. The 1296 MHz targets use the 3475 rows that have a 1296 MHz label.

Model: LightGBM, `n_estimators=120`, `max_depth=5`, `learning_rate=0.07`. Gate = 0.3 x label std. Direct dS11 and dS21 are sample dB minus the family anchor dB. Complex dS11 is excluded from the gates and the FLAT check. Fold split: shuffled GroupKFold by source board, gen-v2.2 by topology. The seed shuffles group order. Five seeds: 7, 19, 41, 73, 101. Board bootstrap: 200 resamples of the seed-mean out-of-fold predictions.

Features are the baseline geometry keys plus design-band flags, band-level ideal |S11| at 145 and 870 MHz, `width_mm`, `Z_proxy_min`, and `Z_proxy_max`. Ideal |S11| was computed with cascade only.

Rows with |S11| > 1 are kept and flagged as mesh artefacts. Counts: 145 MHz 0, 435 MHz 435, 870 MHz 453, 1296 MHz 228.

## Decision rule

Accept if every point MAE is under its gate. dS21_1296 and dS11_870 may miss MAE plus one bootstrap standard deviation. Those two misses are known weak spots.

| Target | n | MAE | Gate | Bootstrap std | Point | MAE + std |
|---|---:|---:|---:|---:|---|---:|
| dS21_145 | 5269 | 0.0407 | 0.0567 | 0.0096 | pass | 0.0503 pass |
| dS11_145 | 5269 | 0.0051 | 0.0202 | 0.0015 | pass | 0.0067 pass |
| dS21_435 | 5269 | 0.0466 | 0.0826 | 0.0075 | pass | 0.0541 pass |
| dS11_435 | 5269 | 0.0558 | 0.1100 | 0.0115 | pass | 0.0672 pass |
| dS21_870 | 5269 | 0.2044 | 0.2925 | 0.0580 | pass | 0.2624 pass |
| dS11_870 | 5269 | 0.0375 | 0.0464 | 0.0107 | pass | 0.0482 fail |
| dS21_1296 | 3475 | 0.2238 | 0.2534 | 0.0424 | pass | 0.2662 fail |
| dS11_1296 | 3475 | 0.0330 | 0.0476 | 0.0037 | pass | 0.0367 pass |

All eight point MAEs are under their gates.

dS11_870 MAE is 0.0375, under the point gate 0.0464. MAE + bootstrap std is 0.0482, which is 0.0017 above the gate.

dS21_1296 MAE is 0.2238, under the point gate 0.2534. MAE + bootstrap std is 0.2662, which is 0.0127 above the gate.

Plot: `out/v22_final/mae_vs_gate.png`.

## Decision

ACCEPT. Every point MAE is under its gate. dS11_870 and dS21_1296 remain known weak spots because MAE plus one bootstrap standard deviation is above the gate.
