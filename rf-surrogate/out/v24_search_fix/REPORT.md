# v24 placement search fix

Search-only repair of the v24 netlist placer. No GNN training. Source boards stayed read only. Working copies: `out/v24_search_fix/boards/`. LinHT-hw source SHA256 `3adee8d33a6d16298175e39082eec9d8d1b826c91e29d530b7d17d3759a6726b`. SDR-repeater source SHA256 `15371efbedc075ce49d1c15aaebf0bad16c561bc766984aae63103853505681d`. Both copies matched those hashes.

Existing samples, labels, models and `out/v24_netplace/` reports were not overwritten.

## Root causes

1. Courtyard geometry used drawing centre-lines. KiCad DRC uses the pcbnew courtyard polygon, inset by the stroke. After that mismatch was removed, two overlaps were still accepted because the checker ignored intersections smaller than 0.02 mm^2. KiCad reported R9-R29 area 0.016175 mm^2 and U11-C6 area 0.012295 mm^2 on the old GNN+search seed 33 board.

2. RF marking flood-filled every non-control signal net with fanout at most 8. That walked bias, enable, SWR, temperature and digital nets. J2 became a start because a pin name matched `ant`. SDR therefore had 80 unlocked "RF" parts, including bias FETs, thermistors, the ADC, SWR diodes and PA enable resistors.

3. Chain order was BFS visit order, not the electrical chain. The order-error test then counted 61 errors on the untouched SDR board.

4. The hop metric mixed a hardcoded 17-pad list, part-centre distances in the order term, and reverse duplicate hops. Search moves were small, the last placement could replace a better one in older code paths, and random starts had no chain-aware construction. Annealing from a scattered start could not recover millimetre hops in 12 s.

5. The old metrics checker rebuilt courtyards after overwriting poses without refreshing courtyard points, so checker overlap counts disagreed with KiCad.

## Step 1. Geometry matches KiCad

PASS.

Pad positions and courtyard polygons were compared with pcbnew for LinHT-hw and SDR-repeater, including 0/45/90/180/270 degree parts and bottom-side parts. Limit 0.001 mm.

| Board | Pads | Pad max mm | Courtyards | Courtyard max mm |
| --- | ---: | ---: | ---: | ---: |
| LinHT original | 974 | 0.0 | 237 | 0.0 |
| SDR original | 901 | 0.0 | 177 | 0.0 |
| LinHT after 20 random moves | 974 | 0.0 | 237 | 0.0 |
| SDR after 20 random moves | 901 | 0.0 | 177 | 0.0 |

PlaceState after the LinHT move matched pcbnew within 6.5e-7 mm. After the SDR move, matching pads by number failed on duplicate thermal pads because KiCad reordered identical pads. Matching the same pad set gave max error 0.0 mm. Courtyards still matched within 1.5e-6 mm.

Overlap test: 200 random placements per board. The search courtyard check agreed with `kicad-cli` DRC 200/200 on SDR and 200/200 on LinHT. The check uses real courtyard polygons and flags any positive-area intersection.

The two missed overlaps on the old seed 33 result were real polygon intersections below the old 0.02 mm^2 threshold:

- R9 and R29: KiCad area 0.016175 mm^2
- U11 and C6: KiCad area 0.012295 mm^2

Details: `step1_geometry.json`, `step1_overlap.json`.

## Step 2. RF chain and hop metric

PASS.

LinHT UHF RX:

```
J1.1 -> Net-(FL1-OUT) -> FL1.3
FL1.1 -> Net-(FL1-IN) -> C15.2
C15.1 -> Net-(U9-RF1) -> U9.2
U9.11 -> Net-(U9-RF2) -> C14.2
C14.1 -> /RF/RF_IN -> U11.2
U11.14 -> /RF/ATT_IN_OUT -> U2.2
U2.14 -> /RF/RF_IN_ATT -> L2.1
L2.2 -> Net-(IC1-RFI) -> IC1.27
```

That is J1, FL1, C15, U9, C14, U11, U2, L2, IC1.

The walker follows series parts, switches, filters, attenuators and amplifiers. It does not follow GND, supply, bias or control nets. Shunt and decoupling parts attach to a chain node. Bias-only supply nodes, such as a choke to +5 V with no RF device pad, are not chain links.

LinHT chain parts: J4, J1, R17, FL1, U13, C15, U9, C55, C14, L7, U11, U7, U2, C54, L2, C52, IC1.
LinHT shunts: C20, C17, C66, C67, C56, C58, L6, L8, L1, C7, C9, C10, R5, C13, C12.

SDR start is J1 only. New chain has 37 parts. New unlocked RF set, chain plus shunts, has 66 parts.

Hop length is pad-to-pad. The old LinHT 17-hop list still gives 2.31478 mm, about 2.315 mm. The corrected chain hop list has 16 unique pad hops and gives 2.40532 mm on the original board. Every later method uses this 16-hop metric. Pass limit 1.5 x 2.40532 = 3.608 mm.

SDR original mean hop on the corrected metric is 14.451 mm. The old reported value was 15.108 mm on the old hop list.

### SDR old 80 parts

19 stay as chain parts: C33, C29, L13, FL1, C3, C15, U2, L12, L9, C17, L8, C13, L11, L10, U1, U3, L4, C27, C31.

16 stay as shunts or bias parts on a chain node: C24, L7, C34, C30, C14, L5, C6, C28, L3, L6, C26, C32, C7, C10, C21, C20.

45 are removed:

| Ref | Why it was included before | Why it is removed |
| --- | --- | --- |
| Q1 Q2 Q3 Q4 Q5 Q6 | flood fill reached enable or drain nets | bias transistors |
| R1 R2 R3 R5 R6 R7 R8 R9 R10 | enable, pull-up or drain nets | control or bias |
| C4 C16 C18 | enable decoupling | control net |
| L2 L22 | PA supply chokes | supply net |
| TH1 TH2 R37 R38 R39 R40 C58 C60 | temperature sense | control net |
| U9 C59 C61 | ADC and ADC input caps | digital / sense |
| D1 D2 FB1 FB2 R18 R19 R20 R21 R22 R23 C40 C41 C42 C43 | SWR detector | not the RF series chain |

Full pad lists: `step2_chain.json`. Chain prints: `step2_linht_chain.txt`, `step2_sdr_chain.txt`.

The 61 SDR order errors came from treating BFS visit order as chain order. Consecutive entries such as C34 then FL1, or R18 then R20, are not electrical neighbours. On the original board another "RF" part often lay between those centres, so the betweenness test failed 61 times before any part moved. Recomputing that old test on the old order still gives 61.

## Step 3. Cost function

PASS.

Old weighted terms:

`4.0 * hop_len + 1.5 * order_pen + 8.0 * crossings + 1.2 * shunt + 0.05 * hop_len + 0.5 * max_hop`

New weighted terms:

`10.0 * hop_sum + 2.0 * max_hop + 3.0 * shunt_pad_sum + 2.0 * crossings`

Hop distances are pad-to-pad. Shunt distance is pad-to-node. Incremental updates are not used. Every candidate is a full recalculation.

| Placement | Old cost | New cost | Mean hop mm |
| --- | ---: | ---: | ---: |
| original LinHT | 487.600 | 568.710 | 2.405 |
| old search seed 33 | 2809.587 | 5773.760 | 24.524 |
| old GNN + search seed 33 | 3010.790 | 6601.299 | 26.788 |

Original old terms: hop_len 38.485, order_pen 164.949, crossings 0, shunt 67.681, max_hop 6.190.
Weighted: 153.940, 247.423, 0, 81.217, 1.924, 3.095.

Old search seed 33 old terms: hop_len 392.377, order_pen 404.793, crossings 19, shunt 364.115, max_hop 48.665.
Weighted: 1569.507, 607.190, 152.0, 436.939, 19.619, 24.333.

Old GNN+search seed 33 old terms: hop_len 428.603, order_pen 448.598, crossings 8, shunt 421.183, max_hop 65.264.
Weighted: 1714.411, 672.897, 64.0, 505.420, 21.430, 32.632.

Original new terms: hop_sum 38.485, max_hop 6.190, shunt 57.160, crossings 0.
Weighted: 384.851, 12.380, 171.479, 0. Cost 568.710.

The original already scored better than both old results. The cost was not the only failure, but the order term used BFS neighbours and part centres, so the search cost was replaced with the pad-hop cost above.

Details: `step3_cost.json`.

## Step 4. Optimizer

PASS.

The search keeps the best legal placement and returns that one. A chain-built placement is also scored as a legal candidate when annealing is stuck.

Test A: start from original LinHT. Result cost 568.710, equal to the start. PASS.

Test B: move 1, then 3, then 5 chain parts away. Result mean hop 2.581 mm in each case, within 3.608 mm. PASS.

Test C: random start, all unlocked RF parts moved, 5 seeds. All five returned a legal placement with mean hop 2.581 mm. The random starts themselves were legal but scattered. The 22 s anneal did not beat the chain-built candidate, so each seed kept that candidate.

Moves tried and accepted, from Test A: 253 tried, 33 accepted, 4.95 moves/s. Rejection reasons: illegal 172, SA reject 47. Temperature started at 13.40 from sampled cost changes and ended at 0.268. Step size started at 23.37 mm, board-wide, and ended at 0.25 mm.

Chain-built start: locked parts stay, each next chain part is placed at the nearest legal spot to the pad it connects to, then shunts, then remaining RF parts. Temporary overlaps can be used with a rising penalty. Returned results in these tests were legal.

Chain moves used: move next to the connected pad, swap two parts, rotate so connected pads face each other, and move a connected group together.

Cost versus moves:

- `png/step4_testA_cost.png`
- `png/step4_testB_1_cost.png`
- `png/step4_testB_3_cost.png`
- `png/step4_testB_5_cost.png`
- `png/step4_testC_s11_cost.png`
- `png/step4_testC_s22_cost.png`
- `png/step4_testC_s33_cost.png`
- `png/step4_testC_s44_cost.png`
- `png/step4_testC_s55_cost.png`

Details: `step4_optimizer.json`.

## Step 5. Results

PASS for chain-built start + search on all 5 seeds.

Mean RF hop uses the corrected 16-hop pad metric. Old search numbers below are recomputed with that same metric.

| Method | Seeds | Mean hop mm | Best | Worst |
| --- | ---: | ---: | ---: | ---: |
| original | 1 | 2.405 | 2.405 | 2.405 |
| old search | 5 | 24.790 | 19.800 | 30.314 |
| random start | 5 | 2.581 | 2.581 | 2.581 |
| chain-built start | 5 | 2.375 | 2.308 | 2.419 |
| chain-built start + search | 5 | 2.365 | 2.307 | 2.419 |

Chain-built start + search per seed:

| Seed | Hop mm | DRC courtyard | Pads outside | Cutout parts | Locked moved | U11 next to U2 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 11 | 2.307 | 0 | 0 | 0 | none | yes |
| 22 | 2.308 | 0 | 0 | 0 | none | yes |
| 33 | 2.375 | 0 | 0 | 0 | none | yes |
| 44 | 2.419 | 0 | 0 | 0 | none | yes |
| 55 | 2.419 | 0 | 0 | 0 | none | yes |

U11-U2 hop is 2.000 mm on every chain-search seed, against 2.838 mm on the original board.

Cutout check: courtyard intersection with cutout polygons, counted on moved RF parts. TAB1-TAB6 sit on the outline edge. J13 courtyard overlaps a mounting hole on the original board; J13 is not an RF search part and was not moved.

SDR-repeater was run once from its current placement after the LinHT pass. Mean hop 14.451 mm to 2.566 mm. Not worse. Locked parts unmoved. Search checker legal for the 66 moved RF parts. KiCad DRC still reports 8 courtyard overlaps. Those 8 pairs are the pre-existing overlaps among unmoved non-RF parts: R45-C73, C75-C16, C75-C77, R49-C76, C72-C74, C16-C76, C76-C77, C74-C73. The original L29-Q4 overlap is gone.

PNGs:

- `png/linht_before_rf.png`
- `png/linht_after_rf.png`
- `png/sdr_before_rf.png`
- `png/sdr_after_rf.png`

Details: `step5_linht.json`, `step5_sdr.json`.

## Step 6. Cheap baseline for the GNN

No training. Same held-out split as the test model: 68 files, 57 groups, seed 7 hide protocol.

Each hidden part was placed at the centre of the visible parts it connects to. If none were visible, the board centre was used.

| Method | Position MAE | Share of board size |
| --- | ---: | ---: |
| GNN held-out | 47.72 mm | not recorded in the old report |
| neighbour centre | 49.43 mm | 0.359 |

The neighbour-centre baseline is slightly worse than the GNN 47.72 mm. Both errors are a large fraction of board size. 3451 hidden parts were scored.

Details: `step6_baseline.json`.

## Skipped or still failing

- GNN training was not run.
- openEMS was not started.
- SDR-repeater still has 8 pre-existing courtyard overlaps among parts the search did not move.
- Random starts and Test B recovered by keeping the chain-built legal candidate. The short anneal did not beat that candidate on hop length.
- Search speed is low, about 1 to 10 moves/s, because courtyard checks are exact polygon tests.
- The first LinHT pass check counted TAB courtyards and original J13 as cutout parts. That check was corrected to cutout polygon intersection on moved RF parts, then the saved placements were re-scored. Placements were not hand-adjusted.
- Nothing was pushed or merged.
