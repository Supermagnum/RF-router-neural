# v22 component features

Board component records were recovered from local KiCad files and written onto the training-tree samples and the local packaged samples. Ideal cascade parts remain in `components.json`. S-parameter labels were not used as model inputs.

Existing models in `models/v22_final` and `models/v22_mlp` were left unchanged. New models are in `models/v22_comp`.

## What was added

Each sample `placement.json` now stores:

- `components`: RF-path placed parts, with existing geometry kept, plus `value`, `kind`, and `type` where the source board provides them
- `board_components`: full board BOM with place, orientation, kind, type, and value
- `board_component_source` and, when needed, `board_component_note`

`features.json` keeps the original geometry keys and adds the component feature keys listed below. Local `out/hf_stage/data/train.parquet` gained the same `feat_comp_*` columns. Label columns and `splits.json` were not changed.

## Coverage

Training-tree samples: 5285. Packaged samples: 5269.

| Field | Samples complete | Parts recovered |
|---|---:|---:|
| Board parts present | 3911 / 5285 | 929326 |
| Place (`x_mm`, `y_mm`) | 3743 / 5285 | 927982 / 929326 |
| Orientation (`rotation_deg`) | 3743 / 5285 | 927982 / 929326 |
| Value | 2945 / 5285 | 921700 / 929326 |
| Kind | 3625 / 5285 | 927942 / 929326 |

Sources:

-  Sample board footprints, including KiCad 4/5 `(module ...)` boards
-  Source PCB plus `moves_mm_deg` when the sample board is a copper stub
-  Zachnad0 schematic, because the local source PCB has no footprints

## Unavailable fields

- 1374 gen-v2.2 samples have no placed components. Those completed samples were written when the generator stored synthetic copper only. Records are empty, with missingness flags set. The current generator writes synthetic placed parts, values, orientation, and a ground zone for future gen-v2.2 samples. Existing labels were not regenerated.
- 168 Zachnad0 samples have schematic values and kinds, but place and orientation are null. The local PCB file contains no footprints, and the schematic has no board coordinates.
- 966 samples have at least one part whose Value or Reference is empty on the source board. Those fields are stored as null with a short reason. Examples: tejeez, maelh, PocketSDR, SDR_Gen2, kv4p-ht, satnogs.
- Some schematic capacitor and resistor values are the unfilled defaults `C` and `R_US`. Those strings are kept; numeric SI values are null.

## Feature list

The new models use the original 43 geometry features plus 46 component features, 89 in total.

Original 43:

`rf_path_length_mm`, `bend_count`, `shuntC_via_min_mm`, `shuntC_via_mean_mm`, `return_via_count_along_path`, `return_via_min_mm`, `return_via_mean_mm`, `ground_pour_gap_under_rf`, `closest_LL_spacing_mm`, `stub_length_total_mm`, `stub_count`, `Z_proxy_mean`, `Z_proxy_std`, `inout_separation_mm`, `inductor_pair_min_mm`, `inductor_pair_min_angle_deg`, `pa_to_match_mm`, `pour_gap_proxy`, `z50_width_rel_error`, `n_segments`, `n_vias`, `n_footprints`, `Z_step_count`, `Z_step_largest_ohm`, `Z_step_sum_abs_ohm`, `Gamma_step_sum_abs`, `Gamma_step_max_abs`, `beta_l_145MHz`, `beta_l_435MHz`, `Z_step_pos_beta_l_145_mean`, `Z_step_pos_beta_l_435_mean`, `stub_beta_l_145MHz`, `stub_beta_l_435MHz`, `pad_Z_step_count`, `via_Z_step_count`, `width_Z_step_count`, `band_covers_145`, `band_covers_870`, `abs_S11_ideal_145`, `abs_S11_ideal_870`, `width_mm`, `Z_proxy_min`, `Z_proxy_max`

Added 46:

`comp_board_missing`, `comp_place_missing`, `comp_value_missing_frac`, `comp_kind_missing_frac`, `comp_rf_path_missing`, `comp_n`, `comp_n_capacitor`, `comp_n_inductor`, `comp_n_resistor`, `comp_n_ferrite`, `comp_n_ic`, `comp_n_transistor`, `comp_n_diode`, `comp_n_connector`, `comp_n_filter`, `comp_n_crystal`, `comp_n_switch`, `comp_n_mechanical`, `comp_n_other`, `comp_rf_n`, `comp_rf_n_capacitor`, `comp_rf_n_inductor`, `comp_rf_n_resistor`, `comp_rf_C_log_mean`, `comp_rf_C_log_min`, `comp_rf_C_log_max`, `comp_rf_L_log_mean`, `comp_rf_L_log_min`, `comp_rf_L_log_max`, `comp_rf_R_log_mean`, `comp_rf_R_log_min`, `comp_rf_R_log_max`, `comp_rf_value_known_frac`, `comp_x_mean`, `comp_y_mean`, `comp_x_std`, `comp_y_std`, `comp_span_x`, `comp_span_y`, `comp_rot_abs_mean`, `comp_rot_nonzero_frac`, `comp_bottom_frac`, `comp_nn_mean_mm`, `comp_rf_nn_mean_mm`, `comp_moves_n`, `comp_move_disp_mean_mm`

## Gate protocol

Same v22 protocol: direct dB deltas, shuffled GroupKFold, seeds 7/19/41/73/101, 1296 MHz only where covered. Scored rows: 5269 at 145/435/870 MHz, 3475 at 1296 MHz.

The 43-feature rerun matched the stored v22 final LightGBM and MLP MAEs.

## MAE comparison

Lower MAE is better. Delta is expanded minus 43-feature.

| Target | n | LightGBM 43 | LightGBM 89 | Delta | MLP 43 | MLP 89 | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| dS21_145 | 5269 | 0.0407 | 0.0415 | +0.0008 | 0.0468 | 0.0641 | +0.0173 |
| dS11_145 | 5269 | 0.0051 | 0.0056 | +0.0004 | 0.0062 | 0.0099 | +0.0037 |
| dS21_435 | 5269 | 0.0466 | 0.0472 | +0.0006 | 0.0459 | 0.0675 | +0.0216 |
| dS11_435 | 5269 | 0.0558 | 0.0572 | +0.0015 | 0.0641 | 0.0970 | +0.0328 |
| dS21_870 | 5269 | 0.2044 | 0.2091 | +0.0047 | 0.2621 | 0.3669 | +0.1048 |
| dS11_870 | 5269 | 0.0375 | 0.0388 | +0.0013 | 0.0455 | 0.0653 | +0.0198 |
| dS21_1296 | 3475 | 0.2238 | 0.2485 | +0.0247 | 0.2344 | 0.3004 | +0.0660 |
| dS11_1296 | 3475 | 0.0330 | 0.0340 | +0.0009 | 0.0383 | 0.0528 | +0.0145 |

The expanded-feature LightGBM and MLP models did not beat the current 43-feature models on any gated target. LightGBM with 89 features still passed every point MAE gate. The MLP with 89 features was worse than the 43-feature MLP on every target; dS21_870 MLP MAE 0.3669 is above the 0.2925 gate.

The component fields are now in the local dataset and usable by a newly trained model. On this split they did not improve the direct-dB surrogate.

Gate details: `out/v22_comp/gate_check.json`. Coverage details: `out/v22_comp/coverage.json`.
