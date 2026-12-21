# Direct dS11_145 and dS11_870 gate investigation

Read-only investigation. Campaign PID 4117394 was left running. Labels were copied into `out/dS11_remaining_debug/label_copy/` and scored from that copy. Complex dS11 is out of scope.

Snapshot: 2026-12-21T00:20Z. Complete openems-embed-v2.2 samples copied: 4160. In-flight skipped: 4. Cascade fails left out: 14. Scored rows: 4146.

Model: LightGBM, `n_estimators=120`, `max_depth=5`, `learning_rate=0.07`, GroupKFold by source board, gen-v2.2 grouped by topology. Gate = 0.3 x label std. Direct dS11 = sample S11_dB minus the family anchor S11_dB. Five seeds were run. GroupKFold does not use the seed, so the five MAE values are identical. Spread is the board-bootstrap standard deviation of MAE, 200 resamples.

## Verdict

| Target | MAE | Gate | Point result | Verdict |
|---|---:|---:|---|---|
| dS11_145 | 0.0239 | 0.0212 | fail | needs a fix |
| dS11_870 | 0.0462 | 0.0467 | pass | will pass with more data |

dS11_145 stays above its gate, and the learning curve does not reach the gate by about 6900 samples. The miss comes from the three VHF boards at 145 MHz. Adding band-matching and ideal-|S11| features, tested below and left unapplied, brings the same CV to MAE 0.0050.

dS11_870 was above its gate at the 2026-12-20 check (n=3525, MAE 0.0568, gate 0.0480). On this snapshot the point MAE is 0.0006 under the gate. The board-bootstrap standard deviation is 0.0100, so that margin is smaller than the spread. The slope from n=2000 to n=4146 still falls, and the linear extrapolation to 6900 samples is MAE 0.0433, under the current gate 0.0467.

## 1. Current scores

| Target | n | MAE | Label std | Gate | Bootstrap MAE | Bootstrap std | 95% CI | Median \|S11\| | Fraction \|S11\|>0.98 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| dS11_145 | 4146 | 0.0239 | 0.0707 | 0.0212 | 0.0241 | 0.0056 | 0.0141 to 0.0349 | 0.9896 | 0.908 |
| dS11_870 | 4146 | 0.0462 | 0.1558 | 0.0467 | 0.0464 | 0.0100 | 0.0316 to 0.0710 | 0.9079 | 0.092 |

Seed MAE values, all five seeds: dS11_145 0.023864, dS11_870 0.046167.

Ideal-parts |S11| from the cascade network used by the v2.2 labeler, computed without openEMS:

| Design band | \|S11\| at 145 MHz | \|S11\| at 870 MHz |
|---|---:|---:|
| VHF | 0.683 | 1.000 |
| UHF | 0.990 | 0.873 |
| VHF+UHF | 0.990 | 0.873 |

VHF+UHF uses the UHF ideal match, same rule as the labeler.

## 2. Error breakdown

### dS11_145

By kind:

| Kind | n | MAE |
|---|---:|---:|
| old | 2110 | 0.0398 |
| new_board | 1044 | 0.0112 |
| gen_v22 | 992 | 0.0033 |

By design band:

| Band | n | MAE | Label std | Median \|S11\| | Share of absolute error |
|---|---:|---:|---:|---:|---:|
| VHF | 381 | 0.1177 | 0.2005 | 0.666 | 0.453 |
| UHF | 2928 | 0.0136 | 0.0055 | 0.990 | 0.403 |
| VHF+UHF | 837 | 0.0170 | 0.0060 | 0.990 | 0.144 |

All 381 VHF rows have |S11| between 0.591 and 0.673. All 3765 UHF and VHF+UHF rows have |S11| > 0.98. The VHF rows are 9.2% of the set and 45.3% of the absolute error.

Five worst boards:

| Board | n | MAE | Share of absolute error |
|---|---:|---:|---:|
| Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | 149 | 0.1217 | 0.183 |
| WA1CYB/SDR_Gen2 | 153 | 0.1162 | 0.180 |
| wa1hco/Synthesizer-VHF | 79 | 0.1131 | 0.090 |
| tejeez/rf-frontends | 160 | 0.0569 | 0.092 |
| maelh/radio-frequency-prototype-boards | 163 | 0.0317 | 0.052 |

The first three are the VHF boards. tejeez is a UHF board: median |S11| at 145 MHz is 0.990, label std of dS11 is 0.0068, and the held-out MAE is 0.0569. That error is a board-holdout miss on a near-reflection label.

Five worst gen-v2.2 topologies, all already under the overall gate:

| Topology | n | MAE |
|---|---:|---:|
| wilkinson_divider | 129 | 0.0068 |
| diplexer | 106 | 0.0046 |
| directional_coupler | 124 | 0.0037 |
| balun | 138 | 0.0027 |
| cm23_lna_chain | 108 | 0.0026 |

Rank quintiles of true |S11|. Each bin is non-empty. The first quintile contains every matched VHF sample, which is why its MAE is 0.088.

| Quintile | n | \|S11\| range | Median \|S11\| | MAE |
|---|---:|---|---:|---:|
| 1 | 829 | 0.591 to 0.989 | 0.987 | 0.0882 |
| 2 | 829 | 0.989 to 0.989 | 0.989 | 0.0218 |
| 3 | 829 | 0.989 to 0.990 | 0.990 | 0.0058 |
| 4 | 829 | 0.990 to 0.990 | 0.990 | 0.0003 |
| 5 | 830 | 0.990 to 0.990 | 0.990 | 0.0032 |

Equal-mass quantile edges collapse onto the |S11| spike near 0.990. The useful split is matched VHF versus near-total reflection: MAE 0.118 on |S11| < 0.80, and MAE 0.014 on |S11| > 0.98.

### dS11_870

By kind:

| Kind | n | MAE |
|---|---:|---:|
| gen_v22 | 992 | 0.0834 |
| old | 2110 | 0.0423 |
| new_board | 1044 | 0.0186 |

By design band:

| Band | n | MAE | Label std | Median \|S11\| | Share of absolute error |
|---|---:|---:|---:|---:|---:|
| VHF | 381 | 0.1021 | 0.0232 | 1.004 | 0.203 |
| UHF | 2928 | 0.0445 | 0.1644 | 0.906 | 0.681 |
| VHF+UHF | 837 | 0.0266 | 0.1499 | 0.906 | 0.116 |

Five worst boards:

| Board | n | MAE | Share of absolute error |
|---|---:|---:|---:|
| gen-v2.2/wilkinson_divider | 129 | 0.3261 | 0.220 |
| Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | 149 | 0.1055 | 0.082 |
| wa1hco/Synthesizer-VHF | 79 | 0.1013 | 0.042 |
| WA1CYB/SDR_Gen2 | 153 | 0.0992 | 0.079 |
| gen-v2.2/lna_filter_switch | 112 | 0.0760 | 0.044 |

Five worst gen-v2.2 topologies:

| Topology | n | MAE |
|---|---:|---:|
| wilkinson_divider | 129 | 0.3261 |
| lna_filter_switch | 112 | 0.0760 |
| saw_lc_hybrid | 144 | 0.0659 |
| pa_match_harmonic | 131 | 0.0553 |
| balun | 138 | 0.0418 |

wilkinson_divider labels at 870 MHz: mean dS11 -0.290 dB, std 0.102, median |dS11| 0.304, |S11| from 0.887 to 0.938. The topology is one GroupKFold group, so every wilkinson sample is scored by a model that never trained on that topology. The held-out predictions sit near 0 while the labels sit near -0.3 dB.

Rank quintiles of true |S11|:

| Quintile | n | \|S11\| range | Median \|S11\| | MAE |
|---|---:|---|---:|---:|
| 1 | 829 | 0.886 to 0.906 | 0.900 | 0.0582 |
| 2 | 829 | 0.906 to 0.906 | 0.906 | 0.0005 |
| 3 | 829 | 0.906 to 0.917 | 0.908 | 0.0355 |
| 4 | 829 | 0.917 to 0.937 | 0.926 | 0.0502 |
| 5 | 830 | 0.937 to 1.014 | 0.957 | 0.0863 |

The highest quintile holds the VHF rows with |S11| > 1 and the upper tail of the UHF match.

Plot: `out/dS11_remaining_debug/ds11_remaining.png`. Per-board MAE bars and absolute error versus |S11| for both targets.

## 3. Outliers

No scored row has open_trace_gap set. Ideal |S11| is 0.683, 0.990, 0.873, or 1.000. None of the ideal values is below 0.05, so the delta is not inflated by a near-zero ideal S11.

### dS11_145, 20 worst

Nineteen of the twenty are VHF boards with |S11| from 0.591 to 0.629. Those ports are matched at 145 MHz. Anchor |S11| is 0.666. True dS11 is about -0.5 to -1.0 dB. The model predicts about -0.01 to -0.28 dB. One row is tejeez at |S11| 0.9865, a UHF design at 145 MHz, with true dS11 -0.028 and prediction -0.534.

| abs err | true | pred | \|S11\| | board | topology | id |
|---:|---:|---:|---:|---|---|---|
| 0.863 | -1.015 | -0.152 | 0.593 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_bad_3__065625d0 |
| 0.814 | -0.842 | -0.029 | 0.604 | WA1CYB/SDR_Gen2 | WA1CYB/SDR_Gen2 | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__54af5825 |
| 0.792 | -0.826 | -0.034 | 0.606 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__64b87125 |
| 0.779 | -0.798 | -0.019 | 0.608 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_bad_0__e3b5c17f |
| 0.765 | -1.044 | -0.278 | 0.591 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_bad_0__dae5fda5 |
| 0.736 | -0.913 | -0.177 | 0.600 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_6__de590b85 |
| 0.720 | -0.765 | -0.045 | 0.610 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__a042ef51 |
| 0.692 | -0.717 | -0.025 | 0.613 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__46eca431 |
| 0.659 | -0.667 | -0.009 | 0.617 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__1f0c4aed |
| 0.564 | -0.696 | -0.132 | 0.615 | wa1hco/Synthesizer-VHF | vhf_synth | wa1hco_Synthesizer-VHF__vhf_synth__v21_bad_0__3f340e26 |
| 0.563 | -0.596 | -0.034 | 0.622 | WA1CYB/SDR_Gen2 | WA1CYB/SDR_Gen2 | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__6d3c31a1 |
| 0.554 | -0.581 | -0.027 | 0.623 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__234a2083 |
| 0.540 | -0.574 | -0.034 | 0.624 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__26a6b97e |
| 0.527 | -0.582 | -0.056 | 0.623 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__797600c6 |
| 0.526 | -0.561 | -0.035 | 0.624 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__7e8145a4 |
| 0.521 | -0.545 | -0.025 | 0.626 | wa1hco/Synthesizer-VHF | vhf_synth | wa1hco_Synthesizer-VHF__vhf_synth__v21_wide_4__fb6c9123 |
| 0.506 | -0.028 | -0.534 | 0.986 | tejeez/rf-frontends | uhf_pa | tejeez_rf-frontends__uhf_pa__v21_wide_5__62b76b2f |
| 0.497 | -0.529 | -0.032 | 0.627 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__76557827 |
| 0.490 | -0.501 | -0.011 | 0.629 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__ecc8ab50 |
| 0.487 | -0.515 | -0.027 | 0.628 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__0376c00e |

These VHF labels are stable matched-port deltas. The current feature list has electrical length at 145 MHz and no design-band flag, so a held-out VHF board is scored like the unmatched majority and the prediction collapses toward 0.

### dS11_870, 20 worst

Fourteen of the twenty are VHF boards. At 870 MHz every VHF sample and every VHF anchor has |S11| > 1: sample range 1.0026 to 1.0141, anchor |S11| 1.0038. That is a passive-label artefact, mesh or port. The delta itself stays small: median |dS11| 0.0027, std 0.023. The model still predicts about +0.40 to +0.50 dB, so the error is the prediction. The other six are wilkinson_divider rows. Their |S11| is 0.890 to 0.913, true dS11 is -0.23 to -0.45 dB, and the held-out prediction is near 0.

| abs err | true | pred | \|S11\| | board | topology | id |
|---:|---:|---:|---:|---|---|---|
| 0.489 | 0.010 | 0.498 | 1.005 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__64b87125 |
| 0.454 | 0.007 | 0.460 | 1.005 | WA1CYB/SDR_Gen2 | WA1CYB/SDR_Gen2 | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__54af5825 |
| 0.446 | 0.014 | 0.460 | 1.005 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__a042ef51 |
| 0.441 | 0.012 | 0.453 | 1.005 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__46eca431 |
| 0.436 | 0.014 | 0.449 | 1.005 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__1f0c4aed |
| 0.426 | 0.021 | 0.446 | 1.006 | wa1hco/Synthesizer-VHF | vhf_synth | wa1hco_Synthesizer-VHF__vhf_synth__v21_bad_0__3f340e26 |
| 0.414 | -0.006 | 0.408 | 1.003 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_bad_3__065625d0 |
| 0.411 | -0.254 | 0.157 | 0.911 | gen-v2.2/wilkinson_divider | wilkinson_divider | genv22_wilkinson_divider__v22_10210__b5719653 |
| 0.405 | 0.010 | 0.415 | 1.005 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_bad_0__e3b5c17f |
| 0.402 | -0.007 | 0.395 | 1.003 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__49607323 |
| 0.395 | -0.276 | 0.119 | 0.908 | gen-v2.2/wilkinson_divider | wilkinson_divider | genv22_wilkinson_divider__v22_2506__86a6cfb2 |
| 0.394 | -0.449 | -0.055 | 0.890 | gen-v2.2/wilkinson_divider | wilkinson_divider | genv22_wilkinson_divider__v22_2101__5bf4a02e |
| 0.393 | -0.344 | 0.049 | 0.901 | gen-v2.2/wilkinson_divider | wilkinson_divider | genv22_wilkinson_divider__v22_6510__246d91d8 |
| 0.389 | -0.234 | 0.155 | 0.913 | gen-v2.2/wilkinson_divider | wilkinson_divider | genv22_wilkinson_divider__v22_3610__7ff3105d |
| 0.388 | 0.018 | 0.406 | 1.006 | wa1hco/Synthesizer-VHF | vhf_synth | wa1hco_Synthesizer-VHF__vhf_synth__v21_wide_4__fb6c9123 |
| 0.385 | 0.018 | 0.404 | 1.006 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__797600c6 |
| 0.384 | 0.029 | 0.413 | 1.007 | WA1CYB/SDR_Gen2 | vhf_sdr | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__fbdf2484 |
| 0.384 | 0.017 | 0.401 | 1.006 | WA1CYB/SDR_Gen2 | WA1CYB/SDR_Gen2 | WA1CYB_SDR_Gen2__vhf_sdr__v21_wide_0__6d3c31a1 |
| 0.383 | 0.035 | 0.418 | 1.008 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__00924b95 |
| 0.382 | 0.024 | 0.406 | 1.007 | Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | vhf_rx | Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__0376c00e |

381 samples have |S11| > 1 at 870 MHz, and all 381 are the VHF rows. Their anchors are also above 1. The delta label remains usable. The |S11| > 1 values are the label artefact.

## 4. Fixes tested, not applied

Same GroupKFold, seed 7, scored on all 4146 rows unless noted. Baseline MAE: dS11_145 0.02386, dS11_870 0.04617.

| Fix | dS11_145 MAE | Change | dS11_870 MAE | Change |
|---|---:|---:|---:|---:|
| baseline | 0.02386 | 0 | 0.04617 | 0 |
| drop \|S11\|>0.98 from training, score all rows | 0.13289 | +0.10902 | 0.04136 | -0.00481 |
| drop \|S11\|>0.98, score kept rows only | 0.03635 | +0.01249 | 0.03405 | -0.01212 |
| down-weight \|S11\|>0.98 by 0.2 | 0.03774 | +0.01387 | 0.04233 | -0.00383 |
| add \|S11_ideal\|, band-cover flags, width, Z min/max | 0.00498 | -0.01888 | 0.03387 | -0.01230 |
| Huber objective | 0.02377 | -0.00009 | 0.04617 | 0 |
| L1 objective | 0.01457 | -0.00929 | 0.04558 | -0.00058 |
| best per-band hyperparameters | 0.02376 | -0.00010 | 0.04536 | -0.00081 |

Hyperparameter grid:

| Setting | dS11_145 MAE | dS11_870 MAE |
|---|---:|---:|
| 200 trees, depth 5, lr 0.05 | 0.02396 | 0.04637 |
| 160 trees, depth 7, lr 0.05 | 0.02395 | 0.04536 |
| 120 trees, depth 4, lr 0.07 | 0.02376 | 0.04723 |
| 240 trees, depth 6, lr 0.04 | 0.02412 | 0.04585 |

Dropping |S11|>0.98 removes 90.8% of the dS11_145 training rows and raises MAE. On dS11_870 the same cut removes the VHF rows whose |S11| is above 1, and MAE falls.

The extra-feature test uses band-level ideal |S11| and design-band coverage. It does not use the sample S11 label. On dS11_145 it lowers VHF-board MAE from about 0.11 to 0.031-0.040 and overall MAE to 0.00498, under the gate 0.0212. On dS11_870 it lowers the three VHF boards from about 0.10 to 0.018-0.025 and overall MAE to 0.03387. wilkinson_divider MAE stays 0.330.

L1 puts dS11_145 under the numeric gate, MAE 0.01457, by shrinking error on the near-reflection majority. VHF-band MAE stays 0.130. L1 meets the gate and leaves the VHF holdout error in place.

Huber and the hyperparameter grid do not close the dS11_145 gap.

## 5. Learning curve

Subsample seeds differ at n=2000 and n=3000. At max n the full set is used, so the five seeds match.

| n | dS11_145 MAE | dS11_145 gate | dS11_870 MAE | dS11_870 gate |
|---:|---:|---:|---:|---:|
| 2000 | 0.0242 +/- 0.0013 | 0.0206 | 0.0483 +/- 0.0018 | 0.0470 |
| 3000 | 0.0226 +/- 0.0012 | 0.0208 | 0.0474 +/- 0.0020 | 0.0470 |
| 4146 | 0.0239 | 0.0212 | 0.0462 | 0.0467 |

Linear extrapolation to 6900 samples, holding the max-n gate fixed:

| Target | Slope per sample, 3000 to max | MAE at 6900, last slope | MAE at 6900, slope from 2000 | Reaches gate |
|---|---:|---:|---:|---|
| dS11_145 | +1.12e-6 | 0.0270 | 0.0234 | no |
| dS11_870 | -1.04e-6 | 0.0433 | 0.0434 | yes |

dS11_145 MAE fell from 2000 to 3000 and rose from 3000 to 4146. Neither slope reaches 0.0212 by 6900 samples. The run end near 2026-12-22T10:10Z does not clear this gate on the current features.

dS11_870 is already 0.0006 under the gate, and both slopes project about 0.0433 at 6900 samples.

## Recommended fix, unapplied

Add design-band coverage and the band-level ideal |S11| to the dS11 feature vector. This is the tested extra-feature set. Leave the campaign files, the running process, and the labels unchanged.

The gate scorer and `tools/campaign_v22_retrain.py` both take `FEATURE_KEYS` from `tools/run_goahead9.py`. The diff below is the change that would apply there. It was not applied.

```diff
--- a/tools/run_goahead9.py
+++ b/tools/run_goahead9.py
@@
 FEATURE_KEYS = BASE_FEATURE_KEYS + REFLECTION_FEATURE_KEYS
+DS11_EXTRA_KEYS = [
+    "band_covers_145",
+    "band_covers_870",
+    "abs_S11_ideal_145",
+    "abs_S11_ideal_870",
+    "width_mm",
+    "Z_proxy_min",
+    "Z_proxy_max",
+]
 DELTA_KEYS = ["dS21_dB", "dS11_dB", "dH2_rej_dB", "dH3_rej_dB"]
@@
 def _feat_vec(feat: dict) -> list[float]:
     out = []
     for k in FEATURE_KEYS:
         v = feat.get(k)
         out.append(0.0 if v is None else float(v))
     return out
+
+
+def _band_key(band: str) -> str:
+    b = (band or "").upper()
+    if "VHF" in b and "UHF" not in b:
+        return "VHF"
+    if "VHF" in b and "UHF" in b:
+        return "VHF+UHF"
+    return "UHF"
+
+
+def _ds11_feat_vec(feat: dict, band: str, ideal_abs: dict) -> list[float]:
+    """Feature vector used only for direct dS11. ideal_abs is band-level, from cascade."""
+    bk = _band_key(band or feat.get("band") or "")
+    extra = {
+        "band_covers_145": 1.0 if bk in ("VHF", "VHF+UHF") else 0.0,
+        "band_covers_870": 1.0 if bk in ("UHF", "VHF+UHF") else 0.0,
+        "abs_S11_ideal_145": float(ideal_abs[bk]["145"]),
+        "abs_S11_ideal_870": float(ideal_abs[bk]["870"]),
+        "width_mm": feat.get("width_mm"),
+        "Z_proxy_min": feat.get("Z_proxy_min"),
+        "Z_proxy_max": feat.get("Z_proxy_max"),
+    }
+    out = _feat_vec(feat)
+    for k in DS11_EXTRA_KEYS:
+        v = extra.get(k)
+        out.append(0.0 if v is None else float(v))
+    return out
```

`ideal_abs` is the cascade table already computed in this investigation: VHF 0.683 / 1.000, UHF and VHF+UHF 0.990 / 0.873 at 145 / 870 MHz. Build that table with `cascade` and `models`. Do not import the openEMS labeler.

Do not drop |S11|>0.98 rows from dS11_145 training. Do not switch the dS11_145 objective to L1 if the VHF board error is part of the gate.

wilkinson_divider at 870 MHz remains a topology-holdout miss after the feature change. The overall dS11_870 gate can still pass with that miss included. A later topology feature would be a separate change.

## Files

- `out/dS11_remaining_debug/analysis.json`
- `out/dS11_remaining_debug/slices.json`
- `out/dS11_remaining_debug/rank_bins.json`
- `out/dS11_remaining_debug/ds11_remaining.png`
- `out/dS11_remaining_debug/copy_manifest.json`
- `out/dS11_remaining_debug/label_copy/`

## Campaign confirmation

Checked at 2026-12-21T00:22:58Z, after the analysis. PID 4117394 is alive, state S, elapsed 1-14:12:19, command `bash tools/run_campaign_v22.sh`. Campaign state at that check: status running, batches_done 114, samples_labeled_campaign_v22 2875. The campaign continued on its own during the investigation.

SHA-256 values, unchanged from `start.json`:

| File | SHA-256 |
|---|---|
| tools/run_campaign_v22.sh | 9df9e9906a357544ed8920569f16ee6452e2ef9f9a44d9bac55652ed6d5a5a39 |
| tools/campaign_v22_batch.py | 96917d5f07bea05e54ee91a58386c02e4603aea8ae9faf099c13e1f2ea0b4d3e |
| tools/label_campaign_v22.py | a08cc1c73a855549ea04cb1f71768b30a6ff8a52b71ac0c9325928ce5645ace1 |
| tools/campaign_v22_retrain.py | 38ca657c46e81300fc2296614171df3bdc09ba7e117c2e80249c3ec20d6364a1 |
| tools/label_openems_embed_v22.py | dedc31d73fb17862be08c21ddbe789daaee4e4df54946ad847137cc8f4de1130 |
| gen/generate_v2.py | a77c03b45927965d95de5539ab4b9def6f4d8f1ac4f4c38f9127b9626ab3e173 |
| gen/generate_v22.py | 03fbf282c387fdb8ad6bea904801b8207b7123c6abb3d56db087c04b7e206cde |
| data/sources_v2.json | 6b0fe93e1fcf50f9651b7f810317163b5b1e6b14bfbc60515d973581832ed43d |
| out/campaign_v22/start.json | d683b0c2dea342e4d2b025774207a5df1054e35c1598dc92a38684c598046136 |
| out/campaign_v22/campaign.pid | 13fea900baab4a6f111e4fd8e0e8b16e1fa9f1c4b6e24002837ea228e935c7b4 |

No campaign file was written.
