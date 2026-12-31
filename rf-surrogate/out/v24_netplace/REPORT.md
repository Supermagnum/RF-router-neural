# v24 netlist placement report

LinHT-hw was included in training because the user required it. This LinHT comparison is not a held-out test. SDR-repeater was not used for training or tuning. Source board repositories were read only. LinHT-hw source SHA256 stayed `3adee8d33a6d16298175e39082eec9d8d1b826c91e29d530b7d17d3759a6726b`. The LinHT side PCB source SHA256 stayed `8d9ce3964abd0d8d55fb01031448d24312b408f41206f27a8eba1288c160f30a`.

PyTorch is not installed. The placer is a NumPy message-passing network. No large dependency was added.

A previous run excluded LinHT and saved `models/v24_netplace/gnn_no_linht.json`. That model and `models/v24_netplace/gnn_place.json` were not overwritten. The model for this report is `models/v24_netplace/gnn_with_linht.json`.

## Board count

Training used distinct finished boards with an open license, at least 4 parts, and at most 400 parts, plus the original finished LinHT-hw board and the finished LinHT side PCB.

| Item | Count |
| --- | ---: |
| Distinct training boards after exclusion and dedup | 244 |
| Graphs usable for training (outline and nets present) | 229 |
| Train graphs | 201 |
| Held-out graphs | 28 |
| Repo families on usable graphs | 72 |
| RF-name hint boards | 97 |

Included because the user required LinHT in training:

- `refs/M17-Project__LinHT-hw/linht-hw.kicad_pcb` (258 parts, original finished main board)
- `refs/M17-Project__LinHT-hw/side-pcb/side-pcb.kicad_pcb` (7 parts, distinct finished accessory board with outline, nets, tracks and vias)

Excluded from training and tuning: SDR-repeater, OpenHT-hw, KiCad QA fixtures, release/superseded copies, and generated placement variants. Meshtastic release copies were not counted as new distinct boards.

The raw harvest also contained a 360-file inventory that counted LinHT-hw and many Meshtastic release copies. That inventory was not used as the training set. 244 is above the 200-board aim.

Licenses recorded on the 244 boards: MIT 115 (including 2 stored as MIT License), GPL-3.0 64, CERN-OHL 28, BSD-3-Clause 11, CERN-OHL-S 7, BSD-2-Clause 5, Apache-2.0 5, CC-BY-NC-SA-4.0 4, GPL-2.0 3, CC-BY-SA-4.0 1, CC-BY-4.0 1.

Manifest: `out/v24_netplace/board_manifest_train_with_linht.json`.

## Phase 1: board graphs

Graphs are read from `.kicad_pcb` files. Pads carry nets. Each part stores kind, value, courtyard size, side, lock flag, pad offsets and pad nets. The board outline includes cutouts.

Pad check on LinHT-hw: 974 pads, 799 on rotated footprints, 210 on the bottom side, 0 mismatches against KiCad, including the round-trip copy. Outline area 4248.1 mm^2, 10 cutouts.

GND nets with fanout above 8 are not fully connected. High-fanout nets are down-weighted. RF parts are traced from the RF connectors through series parts, switches, filters and attenuators. On LinHT-hw this marks 51 RF parts, including J1, J4, FL1, U9, U11, U2, U7, IC1 and U13. The MCU U1 is not marked RF. LinHT-hw has no KiCad lock flags, so the lock config is J1 and J4.

## Phase 4: held-out scores

Split by repo family. LinHT graphs were forced into the training split and were not used as held-out boards. Held-out scores below are on families that are not LinHT. Train error is listed next to them.

Rotation classes are 0/90/180/270. Only 1.3% of training parts sit near 45 degrees, so 45-degree classes were not used.

Best checkpoint: epoch 14 of 24. Training took 1463 s.

| Split | Position MAE | Rotation accuracy |
| --- | ---: | ---: |
| Train | 62.95 mm | 0.510 |
| Held-out | 25.29 mm | 0.668 |

Held-out families: JAICHANGPARK, Kubranur-code, PRIETOsara, Selim-Jrad, Viniciusom13, Vira5413, maelh, pd0wm, plansf, robbsabolovic, sergimarsol, tejeez, uzzambutt, wa1hco.

Held-out position error is still tens of millimetres. The model is weak as a placer. Details: `out/v24_netplace/train_report_with_linht.json`. Model: `models/v24_netplace/gnn_with_linht.json`.

## Phase 5: LinHT-hw comparison

This comparison is not a held-out test. LinHT-hw was in the training set. The same 5-method comparison was still run on a copy of LinHT-hw.

Lock config printed by the compare run: J1, J4. Movable parts: 49 unlocked RF parts. Non-RF parts stayed as obstacles. Search time was 12 s per seed for both search methods. Seeds: 11, 22, 33, 44, 55.

Original movable positions were used only for the original-board baseline. v22_layout output was applied raw, with no cleanup. No placement was hand-adjusted.

Mean RF hop is the same 17-hop RX/TX pad list that gives 2.315 mm on the original board. The pass limit is 1.5 x 2.315 = 3.4725 mm.

After moving parts, RF-related tracks of moved parts were removed before DRC. Unconnected items are listed separately from placement errors. The stripped net list also included GNSS and control nets attached to moved RF parts.

### Method summary

| Method | Seeds | Courtyard overlaps | Pads outside | Mean RF hop mm | Max RF hop mm | U11-U2 hop mm | Chain-order errors | Runtime s | DRC courtyard | Unconnected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 1 | 0 | 0 | 2.315 | 5.188 | 2.838 | 0 | 0.0 | 0 | 0 |
| v22_layout | 1 | 0 checker / 199 DRC | 31 | 8.788 | 23.791 | 11.347 | 11 | 16.5 | 199 | 116 |
| random + search | 5 | 0 | 0 | 24.454 | see seeds | 14.015 | 9.2 | 24.4 | 0 to 4 | 120 to 125 |
| GNN alone | 5 | 0 checker / 117 DRC | 75 | 11.538 | 24.294 | 4.149 | 9 | 7.5 | 117 | 139 |
| GNN + search | 5 | 0 checker | 0 | 29.727 | see seeds | 27.051 | 12.0 | 26.6 | 2 to 5 | 118 to 127 |

GNN-alone results were identical on all 5 seeds. The network does not use the seed except for part-order shuffle, and the message passing is permutation-stable.

GNN + search repaired 47 of 49 movable parts on every seed because the raw GNN poses were illegal. The search therefore started mostly from random legal repairs, not from the GNN layout.

v22_layout left 31 pads outside the outline and 47 non-90-degree rotations. The placement checker reported 0 courtyard overlaps for v22_layout, while KiCad DRC reported 199 courtyard overlaps. The DRC count is the KiCad result.

### Per-seed search results

| Method | Seed | Overlaps | Pads outside | Cutout parts | Mean hop | Max hop | U11-U2 | Order errors | Non-90 | Runtime s | DRC courtyard | DRC violations | Unconnected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random + search | 11 | 0 | 0 | 0 | 28.423 | 70.354 | 13.130 | 13 | 2 | 24.77 | 0 | 765 | 120 |
| random + search | 22 | 0 | 0 | 0 | 35.101 | 87.503 | 9.892 | 11 | 1 | 24.02 | 2 | 731 | 121 |
| random + search | 33 | 0 | 0 | 0 | 25.729 | 54.323 | 13.801 | 9 | 3 | 23.47 | 3 | 813 | 125 |
| random + search | 44 | 0 | 0 | 0 | 11.983 | 25.483 | 6.427 | 6 | 1 | 25.22 | 4 | 726 | 122 |
| random + search | 55 | 0 | 0 | 0 | 21.035 | 63.174 | 26.824 | 7 | 3 | 24.65 | 3 | 747 | 121 |
| GNN + search | 11 | 0 | 0 | 0 | 24.218 | 61.463 | 22.931 | 12 | 4 | 26.42 | 5 | 735 | 125 |
| GNN + search | 22 | 0 | 0 | 0 | 33.658 | 63.645 | 24.254 | 10 | 0 | 26.67 | 2 | 739 | 126 |
| GNN + search | 33 | 0 | 0 | 0 | 32.393 | 70.255 | 64.548 | 12 | 1 | 26.19 | 3 | 765 | 127 |
| GNN + search | 44 | 0 | 0 | 0 | 30.890 | 79.346 | 21.682 | 13 | 2 | 26.96 | 2 | 760 | 118 |
| GNN + search | 55 | 0 | 0 | 0 | 27.476 | 70.471 | 1.839 | 13 | 8 | 26.97 | 2 | 813 | 120 |

Best GNN + search by legality then mean hop: seed 11. Mean RF hop 24.218 mm. U11-U2 hop 22.931 mm. The PNG shows U11 near the top of the board and U2 lower on the right. They are not next to each other.

Original DRC on the unmodified copy: 199 warnings, 0 unconnected. Those 199 are library footprint warnings, not placement errors.

### PNGs

RF-area renders:

- `out/v24_netplace/linht_compare_with_linht/png/original_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/v22_layout_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/random_search_s11_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/random_search_s22_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/random_search_s33_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/random_search_s44_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/random_search_s55_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_s11_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_s22_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_s33_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_s44_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_s55_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_search_s11_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_search_s22_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_search_s33_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_search_s44_rf.png`
- `out/v24_netplace/linht_compare_with_linht/png/gnn_search_s55_rf.png`

Full numbers: `out/v24_netplace/linht_compare_with_linht/compare.json`. The previous comparison in `out/v24_netplace/linht_compare/` was left unchanged.

## Pass / fail for GNN + search

Checked on the best GNN + search result, seed 11, with no hand adjustment. Pass rules were not relaxed.

| Rule | Result |
| --- | --- |
| 0 courtyard overlaps | FAIL. The checker reported 0, but KiCad DRC reported 5 courtyard overlaps. |
| 0 pads outside the outline | PASS |
| 0 parts in cutouts | PASS |
| Locked parts have not moved | PASS |
| U11 next to U2, no other chain part between them | FAIL. The corridor check found no RX part between U11 and U2, but the U11-U2 hop is 22.931 mm against 2.838 mm on the original board. They are not next to each other. |
| Mean RF hop no more than 1.5x original (3.4725 mm) | FAIL. Mean hop is 24.218 mm. |
| Better than search from a random start | FAIL. Mean GNN + search hop is 29.727 mm. Mean random-search hop is 24.454 mm. |

Phase 5 result: FAIL.

## Phase 6

Skipped. Phase 5 did not pass. No RF routing, no v23_measured scoring, and no openEMS run.

## Skipped or not working

- PyTorch was not installed, so the GNN is NumPy message passing.
- Held-out position error remains 25.3 mm. The GNN does not yet place parts tightly next to their nets.
- Raw GNN LinHT placements had 75 pads outside the outline and 117 KiCad courtyard overlaps.
- On every GNN + search seed, 47 of 49 GNN poses were illegal and were replaced by random legal poses before annealing.
- Search from a random start also missed the 3.4725 mm hop limit. The best random seed mean hop was 11.983 mm.
- v22_layout was not tuned. Its LinHT placement remains illegal: 31 pads outside the outline.
- 45-degree rotation classes were not trained.
- Phase 6 was not started.
- openEMS was not started.
- The 360-file harvest inventory was not used as training data.
- Nothing was pushed or merged.
