# v24 netlist placement report

This report keeps all 360 manifest boards. It records copy grouping, design weights, a group split check, a LinHT-held-out test model, and a final model trained on every usable graph. Source board repositories stayed read only. LinHT-hw source SHA256 stayed `3adee8d33a6d16298175e39082eec9d8d1b826c91e29d530b7d17d3759a6726b`. The LinHT side PCB source SHA256 stayed `8d9ce3964abd0d8d55fb01031448d24312b408f41206f27a8eba1288c160f30a`. SDR-repeater source SHA256 stayed `15371efbedc075ce49d1c15aaebf0bad16c561bc766984aae63103853505681d`.

PyTorch is not installed. The placer is a NumPy message-passing network. No large dependency was added.

`models/v24_netplace/gnn_place.json` was not overwritten. Sibling models `gnn_no_linht.json` and `gnn_with_linht.json` were left in place. They are not the models for this report.

Manifest backup: `out/v24_netplace/backups/board_manifest.json.bak_20261231T084455Z`.
Train-report backup: `out/v24_netplace/backups/train_report.json.bak_20261231T084455Z`.
Protected model backup: `models/v24_netplace/_preserve/gnn_place.json.bak_20261231T084455Z`.

## Board count, groups and designs

The manifest still lists 360 files. No board was removed. Fields added: `group_id`, `design_id`, `design_weight`, `train_weight`.

Grouping used content, not filename. Boards share a group when the file hash is identical, the footprint Jaccard is at least 0.75 and the pad-net Jaccard is at least 0.70, or they are same-repo revisions with footprint Jaccard at least 0.85 and pad-net Jaccard at least 0.60. Near-identical boards with footprint Jaccard at least 0.92 and pad-net Jaccard at least 0.90 share a `design_id`. All meshsat boards share one split group.

| Item | Count |
| --- | ---: |
| Files | 360 |
| Distinct designs | 246 |
| Groups | 203 |
| Graphs usable for training (outline area at least 20 mm^2 and at least 3 nets) | 339 |
| Graphs skipped by the existing graph loader | 21 |

Ten largest groups:

| Group | Files | Designs | Notes |
| --- | ---: | ---: | --- |
| g_meshsat | 112 | 26 | All meshsat boards |
| g0193 | 15 | 4 | PA300ONE / PlasmaBridge variants |
| g0172 | 6 | 4 | PA300 hardware copies |
| g0013 | 4 | 1 | skywave LPF copies |
| g0031 | 3 | 3 | pen-mixer revisions |
| g0160 | 3 | 3 | kv4p-ht revisions |
| g0164 | 3 | 3 | PA300 guard variants |
| g0008 | 2 | 1 | RF proto board copies |
| g0014 | 2 | 1 | RF proto extended copies |
| g0029 | 2 | 2 | LNA915 / LNA1109 |

LinHT groups from content:

- `g0192` / `d0229`: `refs/M17-Project__LinHT-hw/linht-hw.kicad_pcb`
- `g0105` / `d0111`: `refs/M17-Project__LinHT-hw/side-pcb/side-pcb.kicad_pcb`

The two LinHT boards were not placed in the same group. Their netlists and footprints are different.

SDR-repeater and OpenHT-hw stayed out of both training runs. A content check against `target/sdr-repeater.kicad_pcb` and `refs/new_sources/openht_hw/OpenHT-RF/OpenHT-RF.kicad_pcb` found no copies in the 360-file manifest.

Grouping details: `out/v24_netplace/group_report.json`. Manifest: `out/v24_netplace/board_manifest.json`.

## Weights

Each `design_id` has total training weight 1, shared among its copies. Any group is capped at 10 percent of total weight.

Meshsat file share is 112/360 = 31.11 percent. Design-weight share before the cap is 26/246 = 10.569 percent. After the cap the meshsat share is 10.000 percent. Meshsat weight before the cap is 26.0. After the cap it is 24.444. Total weight before the cap is 246.0. After the cap it is 244.444.

## Split check

Train and validation are split by `group_id`. An automatic check fails the run if any group appears on both sides.

Test-model split:

| Item | Value |
| --- | --- |
| Split check | ok |
| Leaked groups | none |
| Train groups | 132 |
| Held groups | 57 |
| Train files | 269 |
| Held files | 68 |

The meshsat group stayed in training. The split code keeps one large copy group from taking over validation.

## Test model

Path: `models/v24_netplace/test_no_linht/gnn_place.json`.
Report: `out/v24_netplace/test_no_linht/train_report.json`.

Excluded LinHT files, including their groups:

- `refs/M17-Project__LinHT-hw/side-pcb/side-pcb.kicad_pcb`
- `refs/M17-Project__LinHT-hw/linht-hw.kicad_pcb`

LinHT was not used for training, validation, early stopping, or checkpoint selection.

Settings: hidden 48, 4 message-passing steps, lr 0.002, 3 repeats, design and group weights, seed 24. Usable graphs after exclusion: 337. Training ran 40 epochs in 3674 s. Best checkpoint is epoch 5, chosen by validation loss. Rotation classes are 0/90/180/270.

Held-out validation scores from this test model are the expected scores on new boards:

| Split | Loss | Position MAE | Rotation accuracy |
| --- | ---: | ---: | ---: |
| Train | 76.08 | 67.01 mm | 0.746 |
| Held-out | 82.39 | 47.72 mm | 0.515 |

Held-out position error remains tens of millimetres. The model is weak as a placer.

## Final model

Path: `models/v24_netplace/final_all/gnn_place.json`.
Report: `out/v24_netplace/final_all/train_report.json`.

The final model used the same settings as the test model. Epoch count is 6, from the test-model best epoch 5 plus 1. All 360 manifest boards were eligible. 339 graphs were usable, including both LinHT boards. Training took 560 s.

| Split | Loss | Position MAE | Rotation accuracy |
| --- | ---: | ---: | ---: |
| Train | 98.87 | 64.55 mm | 0.084 |

The final model has no held-out split. The first training write of the report failed because `out/v24_netplace/final_all/` did not exist. The model file was already saved. The report was then recovered from the saved model metadata. That metadata flag `linht_in_training` is false in the saved file, but the final run trained on all remaining graphs, including LinHT.

The final model was not run on LinHT-hw. If it were run, the result would be labelled "seen in training, not evidence".

## LinHT-hw comparison, test model only

This is a held-out comparison. The test model never saw LinHT. Output: `out/v24_netplace/linht_compare_test_no_linht/`. Model: `models/v24_netplace/test_no_linht/gnn_place.json`.

Lock config: J1, J4. Movable parts: 49 unlocked RF parts. Search time was 12 s per seed. Seeds: 11, 22, 33, 44, 55. No placement was hand-adjusted. Pass rules were not relaxed.

Mean RF hop is the same 17-hop RX/TX pad list that gives 2.315 mm on the original board. The pass limit is 1.5 x 2.315 = 3.4725 mm.

After moving parts, RF-related tracks of moved parts were removed before DRC.

### Method summary

| Method | Seeds | Courtyard overlaps | Pads outside | Mean RF hop mm | U11-U2 hop mm | Chain-order errors | Runtime s | DRC courtyard | Unconnected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 1 | 0 | 0 | 2.315 | 2.838 | 0 | 0.0 | 0 | 0 |
| v22_layout | 1 | 0 checker / 199 DRC | 31 | 8.788 | 11.347 | 11 | 14.3 | 199 | 116 |
| random + search | 5 | 0 | 0 | 24.175 | 14.528 | 10.0 | 22.6 | 1 to 5 | 119 to 124 |
| GNN alone | 5 | 0 checker / 83 DRC | 71 | 12.684 | 4.046 | 10 | 6.4 | 83 | 130 |
| GNN + search | 5 | 0 checker | 0 | 29.712 | 24.257 | 12.8 | 24.7 | 0 to 2 | 121 to 125 |

GNN-alone results were the same on all 5 seeds. GNN + search repaired 45 of 49 movable parts on every seed. The search therefore started mostly from legal repairs of illegal GNN poses.

### Per-seed search results

| Method | Seed | Overlaps | Pads outside | Cutout parts | Mean hop | Max hop | U11-U2 | U11 next | Order errors | Non-90 | Runtime s | DRC courtyard | DRC violations | Unconnected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| random + search | 11 | 0 | 0 | 0 | 27.219 | 66.415 | 12.295 | yes | 14 | 4 | 22.83 | 3 | 791 | 119 |
| random + search | 22 | 0 | 0 | 0 | 29.754 | 73.740 | 11.892 | yes | 11 | 4 | 22.05 | 1 | 746 | 122 |
| random + search | 33 | 0 | 0 | 0 | 24.056 | 48.665 | 13.702 | yes | 10 | 1 | 21.53 | 3 | 791 | 121 |
| random + search | 44 | 0 | 0 | 0 | 22.175 | 61.311 | 5.485 | yes | 8 | 2 | 23.75 | 1 | 740 | 124 |
| random + search | 55 | 0 | 0 | 0 | 17.670 | 41.807 | 29.268 | yes | 7 | 3 | 22.71 | 5 | 756 | 123 |
| GNN + search | 11 | 0 | 0 | 0 | 24.158 | 64.971 | 19.845 | yes | 13 | 4 | 24.56 | 1 | 778 | 121 |
| GNN + search | 22 | 0 | 0 | 0 | 35.135 | 64.019 | 30.275 | no | 13 | 3 | 23.98 | 2 | 772 | 125 |
| GNN + search | 33 | 0 | 0 | 0 | 23.704 | 65.264 | 29.243 | no | 12 | 4 | 26.06 | 2 | 767 | 123 |
| GNN + search | 44 | 0 | 0 | 0 | 29.531 | 80.267 | 11.841 | no | 13 | 2 | 24.02 | 2 | 773 | 122 |
| GNN + search | 55 | 0 | 0 | 0 | 36.031 | 74.400 | 30.081 | no | 13 | 5 | 25.05 | 0 | 779 | 123 |

Best GNN + search by legality then mean hop: seed 33. Mean RF hop 23.704 mm. U11-U2 hop 29.243 mm. The corridor check found IC1 between U11 and U2. The PNG shows U11 and U2 far apart.

Original DRC on the unmodified copy: 199 warnings, 0 unconnected. Those 199 are library footprint warnings.

### PNGs

RF-area renders:

- `out/v24_netplace/linht_compare_test_no_linht/png/original_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/v22_layout_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/random_search_s11_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/random_search_s22_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/random_search_s33_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/random_search_s44_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/random_search_s55_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_s11_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_s22_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_s33_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_s44_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_s55_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_search_s11_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_search_s22_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_search_s33_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_search_s44_rf.png`
- `out/v24_netplace/linht_compare_test_no_linht/png/gnn_search_s55_rf.png`

Full numbers: `out/v24_netplace/linht_compare_test_no_linht/compare.json`. Previous compare directories were left unchanged.

### Pass / fail for GNN + search

Checked on the best GNN + search result, seed 33, with the existing `tools/compare_linht_v24.py` rules.

| Rule | Result |
| --- | --- |
| 0 courtyard overlaps | PASS on the placement checker. KiCad DRC on seed 33 reports 2 courtyard overlaps. |
| 0 pads outside the outline | PASS |
| 0 parts in cutouts | PASS |
| Locked parts have not moved | PASS |
| U11 next to U2, no other chain part between them | FAIL. The corridor check found IC1 between U11 and U2. The U11-U2 hop is 29.243 mm against 2.838 mm on the original board. |
| Mean RF hop no more than 1.5x original (3.4725 mm) | FAIL. Mean hop is 23.704 mm. |
| Better than search from a random start | FAIL. Mean GNN + search hop is 29.712 mm. Mean random-search hop is 24.175 mm. |

Phase 5 result: FAIL.

## SDR-repeater, final model

The final model plus search was run on a working copy. Source: `target/sdr-repeater.kicad_pcb`. Copy: `out/v24_netplace/sdr_repeater_final/source_copy/sdr-repeater.kicad_pcb`. This result was not used for tuning.

KiCad lock flags are present. 13 locked parts stayed fixed: FB8, FB4, SH1, FB9, FB6, FB5, J3, J1, SH3, SH2, SH4, FB7, J2. 80 unlocked RF parts moved. 101 parts stayed fixed. Search time was 12 s, seed 24.

The first eval run placed the parts and wrote before/after PNGs, then stopped during DRC strip because KiCad SWIG lost the board after `Remove`. The strip path was changed to the same `Delete` sequence already used by `compare_linht_v24.py`, and the eval was rerun. Recorded numbers below are from the completed rerun.

Chain order: J1, U3, C33, C31, C29, C28, L11, C30, L12, C32, L13, C34, FL1, C40, R18, R20, D1, C42, FB1, R22, U9, C59, R38, C58, R37, TH1, C61, R40, C60, R39, TH2, FB2, C43, R23, D2, R19, C41, R21, J2, R1, Q1, R2, U1, C3, C4, R5, Q3, R3, Q2, C6, C7, L3, L4, C10, C13, C14, L2, R6, Q4, R7, U2, C16, R9, R10, C18, Q6, R8, Q5, C17, C15, L5, C20, C21, L7, L6, L8, C24, L10, C26, C27, L9, L22.

| Stage | Checker overlaps | Pads outside | Cutout parts | Mean RF hop mm | Max RF hop mm | Chain-order errors | Locked moved | DRC courtyard | DRC violations | Unconnected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| original | 9 | 0 | 0 | 15.108 | 118.782 | 61 | none | 9 | 597 | 499 |
| GNN alone | 3 | 63 | 0 | 13.763 | 66.753 | 65 | none | 77 | 963 | 499 |
| GNN + search | 3 | 0 | 0 | 72.039 | 160.674 | 78 | none | 6 | 539 | 499 |

GNN + search repaired 78 of 80 GNN poses. Mean RF hop after search is longer than the original copy. The original copy already has 9 courtyard overlaps and 499 unconnected items. After search, KiCad DRC reports 6 courtyard overlaps and 499 unconnected items. The after PNG shows unlocked RF parts spread across the board. Locked connectors J1 and J2 stayed in place.

PNGs:

- before: `out/v24_netplace/sdr_repeater_final/png/before_rf.png`
- GNN: `out/v24_netplace/sdr_repeater_final/png/gnn_rf.png`
- after: `out/v24_netplace/sdr_repeater_final/png/after_rf.png`

Full numbers: `out/v24_netplace/sdr_repeater_final/compare.json`.

## Failed or skipped

- LinHT-hw comparison with the test model: FAIL.
- Final-model LinHT comparison: skipped. LinHT was in final training, so that run would be seen in training, not evidence.
- Phase 6 RF routing, v23_measured scoring, and openEMS were not started.
- 21 of 360 graphs were skipped by the existing loader: 2 with outline area below 20 mm^2 and 19 with fewer than 3 nets.
- Held-out position error remains 47.72 mm.
- Raw GNN LinHT placements had 71 pads outside the outline and 83 KiCad courtyard overlaps.
- On every LinHT GNN + search seed, 45 of 49 GNN poses were illegal and were replaced before annealing.
- SDR-repeater GNN + search repaired 78 of 80 GNN poses. Mean RF hop rose from 15.108 mm to 72.039 mm.
- The first SDR DRC strip crashed. After the strip fix, the eval completed.
- The final-model train report write failed once after the model was saved, then was recovered.
- 45-degree rotation classes were not trained.
- Nothing was pushed or merged.
