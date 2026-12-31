# v24 netlist placement report

LinHT-hw was the held-out test board. SDR-repeater was not used for training or tuning. Source board repositories were read only. LinHT-hw source SHA256 stayed `3adee8d33a6d16298175e39082eec9d8d1b826c91e29d530b7d17d3759a6726b`.

PyTorch is not installed. The placer is a NumPy message-passing network. No large dependency was added.

## Board count

Training used distinct finished boards with an open license, at least 4 parts, and at most 400 parts.

| Item | Count |
| --- | ---: |
| Distinct training boards after exclusion and dedup | 242 |
| Graphs usable for training (outline and nets present) | 227 |
| Train graphs | 186 |
| Held-out graphs | 41 |
| Repo families | 71 |
| RF-name hint boards | 97 |

Excluded from training and tuning: LinHT-hw, the LinHT-hw side PCB, SDR-repeater, OpenHT-hw, KiCad QA fixtures, release/superseded copies, and generated placement variants.

The raw harvest also contained a 360-file inventory that counted LinHT-hw and many Meshtastic release copies. That inventory was not used for the model in this report. 242 is above the 200-board aim.

Licenses recorded on the 242 boards: MIT 115, GPL-3.0 64, CERN-OHL 28, BSD-3-Clause 11, CERN-OHL-S 7, BSD-2-Clause 5, Apache-2.0 5, GPL-2.0 3, CC-BY-NC-SA-4.0 2, CC-BY-SA-4.0 1, CC-BY-4.0 1.

Manifest: `out/v24_netplace/board_manifest_train.json`.

## Phase 1: board graphs

Graphs are read from `.kicad_pcb` files. Pads carry nets. Each part stores kind, value, courtyard size, side, lock flag, pad offsets and pad nets. The board outline includes cutouts.

Pad check on LinHT-hw: 974 pads, 799 on rotated footprints, 210 on the bottom side, 0 mismatches against KiCad, including the round-trip copy. Outline area 4248.1 mm^2, 10 cutouts.

GND nets with fanout above 8 are not fully connected. High-fanout nets are down-weighted. RF parts are traced from the RF connectors through series parts, switches, filters and attenuators. On LinHT-hw this marks 51 RF parts, including J1, J4, FL1, U9, U11, U2, U7, IC1 and U13. The MCU U1 is not marked RF. LinHT-hw has no KiCad lock flags, so the lock config is J1 and J4.

## Phase 4: held-out scores

Split by repo family. LinHT-hw was not in train or validation.

Rotation classes are 0/90/180/270. Only 1.4% of training parts sit near 45 degrees, so 45-degree classes were not used.

Best checkpoint: epoch 16 of 24.

| Split | Position MAE | Rotation accuracy |
| --- | ---: | ---: |
| Train | 65.05 mm | 0.488 |
| Held-out | 36.48 mm | 0.734 |

Held-out position error is still tens of millimetres. The model is weak as a placer. Details: `out/v24_netplace/train_report_no_linht.json`. Model: `models/v24_netplace/gnn_no_linht.json`.

## Phase 5: LinHT-hw comparison

Lock config printed by the compare run: J1, J4. Movable parts: 49 unlocked RF parts. Non-RF parts stayed as obstacles. Search time was 12 s per seed for both search methods. Seeds: 11, 22, 33, 44, 55.

Original movable positions were used only for the original-board baseline. v22_layout output was applied raw, with no cleanup.

Mean RF hop is the same 17-hop RX/TX pad list that gives 2.315 mm on the original board. The pass limit is 1.5 x 2.315 = 3.4725 mm.

After moving parts, RF-related tracks of moved parts were removed before DRC. Unconnected items are listed separately from placement errors. The stripped net list also included GNSS and control nets attached to moved RF parts.

### Method summary

| Method | Seeds | Courtyard overlaps | Pads outside | Mean RF hop mm | Max RF hop mm | U11-U2 hop mm | Chain-order errors | Runtime s | DRC courtyard | Unconnected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 1 | 0 | 0 | 2.315 | 5.188 | 2.838 | 0 | 0.0 | 0 | 0 |
| v22_layout | 1 | 0 checker / 199 DRC | 31 | 8.788 | 23.791 | 11.347 | 11 | 17.5 | 199 | 116 |
| random + search | 5 | 0 | 0 | 23.904 | see seeds | 14.511 | 11.2 | 24.9 | 0 to 5 | 118 to 125 |
| GNN alone | 5 | 0 checker / 162 DRC | 4 | 8.868 | 21.191 | 4.008 | 6 | 8.1 | 162 | 117 |
| GNN + search | 5 | 0 | 0 | 30.967 | see seeds | 31.192 | 11.4 | 28.5 | 0 to 2 | 119 to 124 |

GNN-alone results were identical on all 5 seeds. The network does not use the seed except for part-order shuffle, and the message passing is permutation-stable.

GNN + search repaired 45 of 49 movable parts on every seed because the raw GNN poses were illegal. The search therefore started mostly from random legal repairs, not from the GNN layout.

v22_layout left 31 pads outside the outline and 47 non-90-degree rotations. The placement checker reported 0 courtyard overlaps for v22_layout, while KiCad DRC reported 199 courtyard overlaps. The DRC count is the KiCad result.

### Per-seed search results

| Method | Seed | Overlaps | Pads outside | Cutout parts | Mean hop | Max hop | U11-U2 | Order errors | Non-90 | Runtime s | DRC violations | Unconnected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| random + search | 11 | 0 | 0 | 0 | 28.324 | 69.713 | 13.093 | 13 | 1 | 25.21 | 772 | 118 |
| random + search | 22 | 0 | 0 | 0 | 26.633 | 87.162 | 10.763 | 13 | 2 | 24.06 | 738 | 123 |
| random + search | 33 | 0 | 0 | 0 | 28.155 | 48.984 | 14.337 | 12 | 2 | 23.74 | 781 | 123 |
| random + search | 44 | 0 | 0 | 0 | 14.569 | 35.861 | 6.697 | 8 | 1 | 26.66 | 741 | 122 |
| random + search | 55 | 0 | 0 | 0 | 21.839 | 44.608 | 27.662 | 10 | 1 | 24.91 | 761 | 125 |
| GNN + search | 11 | 0 | 0 | 0 | 27.181 | 50.592 | 24.637 | 11 | 4 | 28.36 | 753 | 124 |
| GNN + search | 22 | 0 | 0 | 0 | 41.269 | 66.197 | 33.251 | 14 | 1 | 28.82 | 767 | 121 |
| GNN + search | 33 | 0 | 0 | 0 | 24.849 | 58.908 | 58.908 | 13 | 2 | 27.30 | 778 | 121 |
| GNN + search | 44 | 0 | 0 | 0 | 33.687 | 65.923 | 10.608 | 10 | 5 | 27.60 | 764 | 121 |
| GNN + search | 55 | 0 | 0 | 0 | 27.852 | 85.400 | 28.558 | 9 | 5 | 30.39 | 743 | 119 |

Best GNN + search by legality then mean hop: seed 33. Mean RF hop 24.849 mm. U11-U2 hop 58.908 mm. The PNG shows U11 near the top of the board and U2 near the bottom.

Original DRC on the unmodified copy: 199 warnings, 0 unconnected. Those 199 are library footprint warnings, not placement errors.

### PNGs

RF-area renders:

- `out/v24_netplace/linht_compare/png/original_rf.png`
- `out/v24_netplace/linht_compare/png/v22_layout_rf.png`
- `out/v24_netplace/linht_compare/png/random_search_s11_rf.png`
- `out/v24_netplace/linht_compare/png/random_search_s22_rf.png`
- `out/v24_netplace/linht_compare/png/random_search_s33_rf.png`
- `out/v24_netplace/linht_compare/png/random_search_s44_rf.png`
- `out/v24_netplace/linht_compare/png/random_search_s55_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_s11_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_s22_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_s33_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_s44_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_s55_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_search_s11_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_search_s22_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_search_s33_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_search_s44_rf.png`
- `out/v24_netplace/linht_compare/png/gnn_search_s55_rf.png`

Full numbers: `out/v24_netplace/linht_compare/compare.json`.

## Pass / fail for GNN + search

Checked on the best GNN + search result, seed 33, with no hand adjustment.

| Rule | Result |
| --- | --- |
| 0 courtyard overlaps | PASS (checker 0, DRC courtyard 0) |
| 0 pads outside the outline | PASS |
| 0 parts in cutouts | PASS |
| Locked parts have not moved | PASS |
| U11 next to U2, no other chain part between them | FAIL. The corridor check found no RX part between U11 and U2, but the U11-U2 hop is 58.908 mm against 2.838 mm on the original board. They are not next to each other. |
| Mean RF hop no more than 1.5x original (3.4725 mm) | FAIL. Mean hop is 24.849 mm. |
| Better than search from a random start | FAIL. Mean GNN + search hop is 30.967 mm. Mean random-search hop is 23.904 mm. The GNN adds nothing yet. |

Phase 5 result: FAIL.

## Phase 6

Skipped. Phase 5 did not pass. No RF routing, no v23_measured scoring, and no openEMS run.

## Skipped or not working

- PyTorch was not installed, so the GNN is NumPy message passing.
- Held-out position error remains 36.5 mm. The GNN does not yet place parts tightly next to their nets.
- Raw GNN LinHT placements had 4 pads outside the outline and 162 KiCad courtyard overlaps.
- On every GNN + search seed, 45 of 49 GNN poses were illegal and were replaced by random legal poses before annealing.
- Search from a random start also missed the 3.4725 mm hop limit. The best random seed mean hop was 14.569 mm.
- v22_layout was not tuned. Its LinHT placement remains illegal: 31 pads outside the outline.
- 45-degree rotation classes were not trained.
- Phase 6 was not started.
- openEMS was not started.
- Nothing was pushed or merged.
