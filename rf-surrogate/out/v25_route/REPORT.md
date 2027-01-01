# v25 SDR-repeater placement, search, and RF route

Branch `netlist-placement`, starting commit `e8d99af`. Writable work is under `out/v25_route/`. Source board copies:

- SDR-repeater SHA256 `15371efbedc075ce49d1c15aaebf0bad16c561bc766984aae63103853505681d`
- LinHT-hw SHA256 `3adee8d33a6d16298175e39082eec9d8d1b826c91e29d530b7d17d3759a6726b`

No GNN training. No push. No local commit was made. Existing samples, labels, models, and earlier reports were left in place.

## PNG paths

Phase 1:

- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_before.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_after.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_after_chain.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_after_full.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_overlaps.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/linht_before.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/linht_after.png`

Phase 2 SDR layouts:

- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_layout1_chain.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_layout2_chain.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_layout3_chain.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_layout4_chain.png`
- `/home/haaken/RF-router-neural/rf-surrogate/out/v25_route/images/sdr_layout5_chain.png`

Each PNG was opened. All are at least 2400 px wide, non-blank, and show the intended board region. SDR before and after use the same crop, x 73.675 to 211.345 mm and y 18.291 to 126.875 mm. The after views are v25 layout 1. On the chain views, hop labels overlap in the dense RF cluster; the hop table, colours, legend, outline, courtyards, pads, and reference names remain readable. LinHT edge labels sit close to the crop boundary; the RF parts themselves are inside the crop.

## Phase results

| Phase | Result |
| --- | --- |
| 1 Images | PASS |
| 2 Search | PASS for speed, agreement, LinHT normal mode, and five diverse courtyard-legal SDR layouts. SDR layouts still add clearance DRC errors. |
| 3 RF route | FAIL. No layout, including the original baseline, produced a complete RF route that KiCad DRC accepts. |
| 4 v23_measured | SKIPPED. No routed board passed phase 3. |
| 5 openEMS | SKIPPED. No routed board passed phase 3. |

## Phase 1. Images

SDR original mean RF hop is 14.451 mm. Layout 1 mean RF hop is 3.622 mm. Layout 1 moved 66 RF parts. Locked connectors and shields stayed in place.

The eight courtyard overlaps are among unmoved non-RF parts. They were drawn and left unchanged.

| Pair | Overlap mm^2 |
| --- | ---: |
| R45-C73 | 0.1386 |
| C75-C16 | 0.2783 |
| C75-C77 | 0.1271 |
| R49-C76 | 0.1386 |
| C72-C74 | 0.1271 |
| C16-C76 | 0.7139 |
| C76-C77 | 0.1271 |
| C74-C73 | 0.1271 |

LinHT after is the v25 chain-search seed 11 board, mean hop 2.270 mm.

## Phase 2. Faster search

The v24 loop spent most of each try in full-board courtyard scans, repeated pad transforms, and a full cost rebuild. v24 speed was about 1 to 10 moves/s.

v25 caches local courtyard coordinates, tests AABB neighbours of the moved part, skips cost updates on illegal tries, and updates hop, crossing, shunt, corridor, via-room, TX/RX, PA/RX, and decoupling terms incrementally. KiCad is not called inside the search loop. KiCad DRC runs on final placements.

Profile after the courtyard-touch fix, anneal time only:

| Board | Anneal moves/s | Tight-loop moves/s | Legal check ms | Incremental cost ms | Full cost ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| LinHT-hw | 1079.0 | 1198.0 | 5.107 | 0.314 | 2.215 |
| SDR from v24 start | 1572.4 | 1707.0 | 0.240 | 0.443 | 4.455 |
| SDR from original start | 1251.1 | 1058.0 | 0.223 | 0.459 | 4.489 |

All three anneal rates are at least 1,000 moves/s per core.

Fast checks agreed with the full calculation on 10,000 random moves: LinHT 5000/5000, SDR 5000/5000. Fast courtyard checks agreed with KiCad DRC on 200 random placements per board: LinHT 200/200, SDR 200/200.

LinHT normal mode, chain start with fallback only to a legal placement, pass limit 3.608 mm:

| Seed | Mean hop mm | Courtyard DRC | Pads outside | Cutout parts | Locked moved | New shorts | Pass |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| 11 | 2.270 | 0 | 0 | 0 | none | none | yes |
| 22 | 2.405 | 0 | 0 | 0 | none | none | yes |
| 33 | 2.295 | 0 | 0 | 0 | none | none | yes |
| 44 | 2.255 | 0 | 0 | 0 | none | none | yes |
| 55 | 2.264 | 0 | 0 | 0 | none | none | yes |

U11 stayed next to U2 on every seed. Seed 11 U11-U2 hop is 2.838 mm.

LinHT random start, no chain fallback, reported separately. Every seed stayed legal and failed the hop limit:

| Seed | Mean hop mm | Pass |
| --- | ---: | --- |
| 11 | 16.038 | no |
| 22 | 14.455 | no |
| 33 | 7.455 | no |
| 44 | 10.929 | no |
| 55 | 18.929 | no |

SDR random start, no chain fallback, also reported separately. Legal hops were 11.501, 9.604, 10.045, 9.501, and 10.007 mm.

Five SDR layouts, minimum mean movable-part shift 1.5 mm. Pairwise shifts are all at least 1.712 mm.

| Layout | Source | Mean hop mm | Max hop mm | Courtyard DRC | New courtyard pairs | New shorts | Locked moved |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| 1 | chain seed 88 | 3.622 | 25.024 | 8 | none | none | none |
| 2 | v24 seed 11 | 3.758 | 25.246 | 8 | none | none | none |
| 3 | chain seed 133 | 3.696 | 25.024 | 8 | none | none | none |
| 4 | chain seed 122 | 3.692 | 25.024 | 8 | none | none | none |
| 5 | chain seed 44 | 3.789 | 23.176 | 8 | none | none | none |

These five layouts are courtyard-legal and have no new shorts. After copper cleanup, KiCad DRC still reports new clearance errors against the original board: layout 1 has 24 new clearance identities, layout 2 has 15, layout 3 has 19, layout 4 has 20, and layout 5 has 20. Examples include RF pad pairs closer than the 0.60 mm class clearance, and SH1 to FB2 changing from the original Default clearance report to the 0.20 mm courtyard rule after nearby U parts moved. The search checks pad shorts, tracks, and vias. It does not reject a move that creates a new pad-to-pad clearance error. That gap was found during phase 3 and was not repaired by a new search, because phase 3 had already failed on the original baseline for a separate router reason.

## Phase 3. RF routing

Stackup used for the route intent:

- 6 copper layers, board thickness 1.6 mm
- F.Cu 0.035 mm
- dielectric 1: prepreg 0.100 mm, FR4, epsilon_r 4.5
- In1.Cu is a GND pour and is the unbroken reference under the F.Cu RF route
- In4.Cu is also a GND pour

Width and gap:

- RF_50, RF_50_LONG, RF_145M, and RF_435M class width 1.20 mm, class clearance 0.60 mm
- PA_MATCH class width 0.72 mm, class clearance 0.60 mm
- RF_LOCAL class width 0.30 mm, class clearance 0.30 mm
- Inside a U* courtyard the board rules allow clearance 0.20 mm and a neck down to 0.20 mm for the RF classes, 0.25 mm for PA_MATCH
- The board design note also quotes W50 about 1.20 mm

The original DRU rules use `intersectsCourtyard`, which the project router does not model. Routing copies added courtyard-only clearance and width rules so the router could see the U* neck. KiCad DRC was graded with the original project and original DRU.

Cleanup, on copies only:

| Board | Tracks removed | Vias removed |
| --- | --- | --- |
| Baseline | none | none |
| Layout 1 | 3 RF_OUT F.Cu tracks that ended on the old R15 or R17 pads | 2 GND vias at (164.2, 42.9) and (164.2, 42.0), copper hit moved U8 |
| Layouts 2 to 5 | the same 3 RF_OUT tracks | none |

Removed RF_OUT tracks:

- (92.8, 101.9) to (92.3, 101.9), ended on moved R17
- (96.3, 105.4) to (96.3344, 105.4344), ended on moved R15
- (96.3, 106.0) to (96.3, 105.4), ended on moved R15

Ground vias beside the new traces, shunt ground vias, and zone refill were not added. No layout reached a passing RF route.

### Routing table

| Board | RF chain connected | New DRC vs original | Shorts | Locked parts | Result | Why |
| --- | --- | --- | ---: | --- | --- | --- |
| Baseline original | no | clearance 248 vs 64, track width 85 vs 18 | 3 | unchanged | FAIL, dropped | Full 35-net route, 2159.6 s. First pass left RF nets open, including RF1. Rescue recovered 0. |
| Layout 1 | no | clearance 227, track width 100 | 1 | unchanged | FAIL, dropped | Full 35-net route, 2398.7 s. Open RF nets include RF1, UHF, VHF, VHF/UHF-OUT, RF_OUT, PA_UHF_IN, PA_VHF_IN, RF_IN_ATT, /Attunators/att-rf, /RFIC/rf, Net-(C36-Pad2), Net-(R11-Pad2), Net-(U5-RFC). |
| Layout 2 | not fully routed | cleaned placement already has 15 new clearance errors | 1 | unchanged | FAIL, dropped | RF1 diagnostic connected only at 0.25 mm and the router output dropped the remaining RF_OUT tracks. |
| Layout 3 | not fully routed | cleaned placement already has 19 new clearance errors | 1 | unchanged | FAIL, dropped | Same RF1 result as layout 2. |
| Layout 4 | not fully routed | cleaned placement already has 20 new clearance errors | 1 | unchanged | FAIL, dropped | Same RF1 result as layout 2. |
| Layout 5 | not fully routed | cleaned placement already has 20 new clearance errors | 1 | unchanged | FAIL, dropped | Same RF1 result as layout 2. |

Layouts 2 to 5 did not receive a full 35-net route. A full route had taken about 36 to 40 minutes on the baseline and on layout 1, and both of those runs failed. The RF1 diagnostic already showed the same pad-escape failure on layouts 1 to 5.

### Why RF1 fails on the original board

U8 pad 28 and U6 pad 2 are 0.29 mm by 0.575 mm, with GND neighbours at 0.50 mm pitch. The copper gap to each neighbour is 0.21 mm. A 0.25 mm escape has about 0.23 mm to the neighbour pad, so the 0.60 mm class clearance cannot be met at the pad. The U* courtyard extends only about 0.25 mm past the pad end. A 1.20 mm track with 0.60 mm clearance becomes free about 1.5 mm out from U8.28 and from U6.2.

KiCad applies the 0.20 mm courtyard clearance when either copper item intersects a U* courtyard. The neighbour GND pads sit inside that courtyard, so the escape can use 0.20 mm even just outside the courtyard edge. A geometry check with 0.20 mm clearance and 0.25 mm width finds a path. The same check with 0.60 mm clearance as soon as the track leaves the courtyard finds no path.

The router honours a courtyard clearance rule only from the track side. With class clearance 0.60 mm, RF1 stays boxed by the GND pads. With RF class clearance lowered to 0.20 mm on the routing copy, the router finds a 0.25 mm path, then `--escalation off` refuses it: the edge is 7.85 mm and no 1.20 mm route stays outside the 2 mm pad-entry allowance. `--neckdown-length 6` did not change that 2 mm refusal. `--escalation board` connected RF1 only by leaving copper below the outside width rule. Those results add track-width DRC errors and were not kept.

The last baseline RF1 check, class clearance 0.60 mm, courtyard rules, class widths, escalation off, is in `phase3_route/try_legal_rf1_baseline/`. The 0.20 mm escape check is in `phase3_route/try_rf1_escape020/`.

### Unconnected non-RF nets

The original board is largely unrouted. Fresh KiCad DRC lists 499 unconnected items. The non-RF nets named there are `+12V_PA`, `+3V3`, `+5V`, `BAND_SEL`, `Net-(JP1-B)`, `Net-(Q2-D)`, `Net-(Q3-D)`, `Net-(Q5-D)`, `Net-(Q6-D)`, `Net-(U1-V_{EN1})`, `Net-(U10-P/S)`, `Net-(U9-AIN1)`, `Net-(U9-AIN2)`, `PA_EN_VHF`, and `PA_TEMP_UHF`, plus GND. That DRC list is incomplete: it does not name RF1, while U8.28 and U6.2 are not connected. No post-route non-RF list was produced, because no RF route passed.

Original shorts, left unchanged on the baseline: Q4 pad 3 to L29 pad 1, Q4 pad 3 to L29 pad 2, and C76 pad 2 to C16 pad 1. The placed layouts remove the L29-Q4 overlap, so their short count is 1.

## Phase 4. v23_measured

Skipped. Ranking an unrouted or DRC-failing board would carry a failed phase 3 result forward. 1296 MHz remains a known weak spot of that model. Training width maximum is 0.773 mm, so a 1.20 mm route would also sit outside the training width range.

## Phase 5. openEMS

Skipped. There is no passing routed layout to measure. One openEMS run was not timed, because the 2 hour budget applies only after a phase 3 pass.

## Recommended layout

None. Layout 1 has the shortest mean hop among the five saved placements, 3.622 mm, and it is not a routed recommendation. The original placement is also unroutable by the project router under the board width and clearance rules.

## Failed, skipped, uncertain

- Phase 3 failed. RF chain nets were not all connected, and the attempted routes added DRC errors.
- Phase 4 and phase 5 were skipped.
- Ground vias and zone refill were not done.
- The five SDR layouts have no new courtyard overlaps, and they do have new clearance DRC errors. They are not legal for the phase 3 DRC rule.
- Chain-view hop labels overlap on the board. The hop tables are the readable record of each length.
- KiCad DRC unconnected items under-count open RF nets. Pass checks need pad connectivity, not that list alone.
- No local commit was created. HEAD remains `e8d99af815aa124a75d04e0bfa2651c1edf344db`.
