# MLP comparison on the v22 final set

Same dataset and protocol as the v22 final LightGBM gate check. Complete openems-embed-v2.2 samples: 5285. Cascade fails left out: 16. Scored rows: 5269 at 145, 435, and 870 MHz, and 3475 at 1296 MHz. Features are the v22 fixed set, including band-level ideal |S11| and the design-band flags. Rows with |S11| > 1 stay in the set and are flagged.

PyTorch is not installed. sklearn MLPRegressor cannot apply dropout, AdamW, or a mask for missing 1296 MHz labels. The MLP is a NumPy network: standardized inputs, hidden layers 128-128-64, ReLU, dropout 0.1, AdamW, and early stopping on an inner validation split. One multi-output net predicts all 8 direct targets. Missing 1296 MHz labels are masked out of the loss. A second run trained one net per target.

Evaluation: seed-shuffled GroupKFold by board, gen-v2.2 by topology, seeds 7, 19, 41, 73, 101. The scaler is fit inside each fold only. Gate = 0.3 x label std. Spread is the standard deviation of 200 board-bootstrap resamples of the seed-mean out-of-fold predictions. The ensemble is the mean of the LightGBM and multi-output MLP predictions.

The tables below use the multi-output MLP. Every LightGBM, multi-output MLP, and ensemble point MAE is under its gate. The per-target MLP misses the dS11_870 point gate (MAE 0.0490, gate 0.0464), so the multi-output net is the MLP result used for the recommendation.

## dS21_145

| Model | MAE | Gate | Bootstrap std | Point |
|---|---:|---:|---:|---|
| LightGBM | 0.0407 | 0.0567 | 0.0096 | pass |
| MLP | 0.0468 | 0.0567 | 0.0091 | pass |
| Ensemble | 0.0392 | 0.0567 | 0.0091 | pass |

Recommend the ensemble.

## dS11_145

| Model | MAE | Gate | Bootstrap std | Point |
|---|---:|---:|---:|---|
| LightGBM | 0.0051 | 0.0202 | 0.0015 | pass |
| MLP | 0.0062 | 0.0202 | 0.0016 | pass |
| Ensemble | 0.0051 | 0.0202 | 0.0015 | pass |

Recommend the ensemble.

## dS21_435

| Model | MAE | Gate | Bootstrap std | Point |
|---|---:|---:|---:|---|
| LightGBM | 0.0466 | 0.0826 | 0.0075 | pass |
| MLP | 0.0459 | 0.0826 | 0.0069 | pass |
| Ensemble | 0.0423 | 0.0826 | 0.0065 | pass |

Recommend the ensemble.

## dS11_435

| Model | MAE | Gate | Bootstrap std | Point |
|---|---:|---:|---:|---|
| LightGBM | 0.0558 | 0.1100 | 0.0115 | pass |
| MLP | 0.0641 | 0.1100 | 0.0119 | pass |
| Ensemble | 0.0554 | 0.1100 | 0.0115 | pass |

Recommend the ensemble.

## dS21_870

| Model | MAE | Gate | Bootstrap std | Point |
|---|---:|---:|---:|---|
| LightGBM | 0.2044 | 0.2925 | 0.0580 | pass |
| MLP | 0.2621 | 0.2925 | 0.0556 | pass |
| Ensemble | 0.2094 | 0.2925 | 0.0553 | pass |

Recommend LightGBM.

## dS11_870

| Model | MAE | Gate | Bootstrap std | Point |
|---|---:|---:|---:|---|
| LightGBM | 0.0375 | 0.0464 | 0.0107 | pass |
| MLP | 0.0455 | 0.0464 | 0.0100 | pass |
| Ensemble | 0.0373 | 0.0464 | 0.0099 | pass |

Recommend the ensemble. This target sits close to its gate. The MLP margin is 0.0009.

## dS21_1296

| Model | MAE | Gate | Bootstrap std | Point |
|---|---:|---:|---:|---|
| LightGBM | 0.2238 | 0.2534 | 0.0424 | pass |
| MLP | 0.2344 | 0.2534 | 0.0362 | pass |
| Ensemble | 0.2135 | 0.2534 | 0.0394 | pass |

Recommend the ensemble. 1296 MHz is the weakest band. Average error is under the gate, and the board-to-board spread is large.

## dS11_1296

| Model | MAE | Gate | Bootstrap std | Point |
|---|---:|---:|---:|---|
| LightGBM | 0.0330 | 0.0476 | 0.0037 | pass |
| MLP | 0.0383 | 0.0476 | 0.0032 | pass |
| Ensemble | 0.0329 | 0.0476 | 0.0033 | pass |

Recommend the ensemble.

## Recommendation

Use the LightGBM and MLP ensemble for every target except dS21_870, where LightGBM alone has the lower MAE. Keep the existing `models/v22_final/` LightGBM models. The final multi-output MLP is in `models/v22_mlp/`.

Plots: `out/mlp_v22/mlp_network.png` and `out/mlp_v22/mlp_learning_curve.png`.
