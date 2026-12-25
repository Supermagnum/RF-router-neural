# v22 fixed component features

The failed 89-feature models in `models/v22_comp` and the report in `out/v22_comp` were left unchanged. New models are in `models/v22_comp_fixed`. Existing `models/v22_final` and `models/v22_mlp` were not modified. Labels, Touchstone files, and `splits.json` were not changed.

## Feature vector

The original 43 geometry features are unchanged.

The stored component columns replace raw board-identity counts and raw placement magnitudes with transferable fields:

- missingness flags `comp_board_missing` and `comp_place_missing`, with undefined values stored as null rather than 0
- clipped `log1p` counts `comp_n_log1p` and `comp_rf_n_log1p`, with counts clipped at 512 before `log1p`
- kind fractions and RF-path fractions
- RF-path log values, plus `comp_rf_C_known`, `comp_rf_L_known`, and `comp_rf_R_known` so unknown values are not filled with 0
- normalized placement summaries and nearest-neighbor distances
- `log1p` move counts and move displacements

Exact duplicate columns were removed: `comp_rf_path_missing` and `comp_rf_n_capacitor`. The nearest-neighbor naming bug is fixed: `comp_nn_mean_mm` is now the mean nearest-neighbor distance. `comp_rf_nn_mean_mm` remains the RF-path nearest-neighbor mean. S-parameter labels are not inputs.

The gated models use 47 inputs: the original 43 geometry features plus `comp_board_missing`, `comp_place_missing`, `comp_moves_n_log1p`, and `comp_move_disp_log1p`. Full-board fractions, clipped counts, and RF-path values stay in `features.json` and `data/train.parquet`. Under shuffled GroupKFold those board-level columns still identify the held-out board, and the MLP misses point gates when they are model inputs. Missing model values are imputed with the train-fold median. Missingness flags stay separate from true zeros.

## LimeRFE held-out z-scores

GroupKFold standardization is fit on the train fold only. The table is the maximum absolute z-score on held-out LimeRFE rows.

| Seed | Failed 89-feature max \|z\| | Feature | Fixed model max \|z\| | Feature |
|---:|---:|---|---:|---|
| 7 | 179.176 | `comp_n_mechanical` | 2.339 | `n_vias` |
| 19 | 197.739 | `comp_n_mechanical` | 2.349 | `n_vias` |
| 41 | 194.152 | `comp_n_mechanical` | 2.291 | `n_vias` |
| 73 | 241.010 | `comp_n_mechanical` | 2.197 | `n_vias` |
| 101 | 176.945 | `comp_n_mechanical` | 2.266 | `n_vias` |

Held-out LimeRFE z-scores are no longer extreme. The worst failed-vector value was 241.010. The worst fixed-model value is 2.349.

## Gate protocol

Same v22 protocol: direct dB deltas, shuffled GroupKFold, seeds 7/19/41/73/101, 1296 MHz only where covered. Scored rows: 5269 at 145/435/870 MHz, 3475 at 1296 MHz. Gate = 0.3 x label std. The 43-feature and failed 89-feature MAE values are the stored results from `out/v22_comp/gate_check.json`.

## MAE comparison

Lower MAE is better.

| Target | n | Gate | LightGBM 43 | LightGBM 89 failed | LightGBM fixed | MLP 43 | MLP 89 failed | MLP fixed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dS21_145 | 5269 | 0.0567 | 0.0407 | 0.0415 | 0.0409 | 0.0468 | 0.0641 | 0.0477 |
| dS11_145 | 5269 | 0.0202 | 0.0051 | 0.0056 | 0.0052 | 0.0062 | 0.0099 | 0.0067 |
| dS21_435 | 5269 | 0.0826 | 0.0466 | 0.0472 | 0.0475 | 0.0459 | 0.0675 | 0.0488 |
| dS11_435 | 5269 | 0.1100 | 0.0558 | 0.0572 | 0.0556 | 0.0641 | 0.0970 | 0.0671 |
| dS21_870 | 5269 | 0.2925 | 0.2044 | 0.2091 | 0.2046 | 0.2621 | 0.3669 | 0.2646 |
| dS11_870 | 5269 | 0.0464 | 0.0375 | 0.0388 | 0.0378 | 0.0455 | 0.0653 | 0.0461 |
| dS21_1296 | 3475 | 0.2534 | 0.2238 | 0.2485 | 0.2256 | 0.2344 | 0.3004 | 0.2463 |
| dS11_1296 | 3475 | 0.0476 | 0.0330 | 0.0340 | 0.0332 | 0.0383 | 0.0528 | 0.0392 |

## Gate result

PASS. Every LightGBM fixed point MAE and every MLP fixed point MAE is under its gate.

The failed 89-feature MLP missed dS21_145, dS21_870, dS11_870, dS21_1296, and dS11_1296. The fixed MLP passes those targets. Fixed MLP dS21_870 MAE is 0.2646 against gate 0.2925. Fixed MLP dS11_870 MAE is 0.0461 against gate 0.0464.

LightGBM fixed dS11_870 and dS21_1296 pass the point gate. MAE plus one bootstrap standard deviation is above the gate on those two targets, the same known weak spots as the 43-feature LightGBM gate.

Gate details: `out/v22_comp_fixed/gate_check.json`.
