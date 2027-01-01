# Cleaned training data v26_clean

This report covers the five training-data gaps from `out/data_check/REPORT.md`. Counts come from the rebuilt files. Original samples, labels, manifests, graphs and models were not edited.

No training, no openEMS runs, and no router work were done.

## Before and after

| Area | Before | After |
| --- | --- | --- |
| RF states | 5269 usable labeled samples. v22 training turned null geometry features into 0.0. 458 labeled samples had at least one band with \|S11\| >= 1. 1296 MHz labels existed on 3994 of 5285 labeled samples. SWR was not stored. | 5363 RF records written under `data/v26_clean/rf/`. 5269 remain usable. Null features stay null, with a missing flag and reason. A real 0.0 stays 0.0. Only the affected band is masked when \|S11\| >= 1. Missing 1296 MHz labels are masked. SWR is stored per band where \|S11\| < 1: 145 MHz 5285, 435 MHz 4845, 870 MHz 4827, 1270 MHz 3763, 1296 MHz 3765, 1305 MHz 4859. Original S-parameter values are unchanged. |
| Placing | 3743 sample placements and 339 usable board graphs. 21 manifest boards failed the graph loader. 139 graphs had courtyard bounding-box overlaps. Compact graphs stored empty courtyard point lists. 1452 gen-v2.2 samples have no parts. 168 Zachnad0 samples have null place and rotation. | 360 graphs written under `data/v26_clean/graphs/`. 303 boards are usable for placing. Loader failures: 21 before repair, 2 repaired, 19 still fail. The 139 bounding-box overlap boards were rechecked with courtyard polygons and KiCad DRC. 27 boards are flagged for real courtyard overlap. 5 boards keep an intentional overlap with a note. 41722 courtyard polygons are filled. 2790 footprints have no courtyard on the source board. Unfinished boards, unplaced parts and parts outside the outline are flagged as not usable for placing. Each design has total weight 1, shared between copies. Group weight is capped at 10 percent. |
| Rotation | 3743 sample placements and 360 graphs. Scoring already treated 0 and 180 as different classes. 31 graph parts sat off the 45-degree grid. | 303 boards are usable for rotation. 0 and 180 stay different rotations. Boards with unfinished placement, unplaced parts or parts outside the outline are flagged as not usable for rotation. Zachnad0 samples with null rotation stay flagged and are not used as rotation examples. |
| Connections | Pad nets were stored. Drawn board copper was not stored on the v24 graphs. Sample `board.kicad_pcb` files keep at most 9 tracks, which is the simulated RF path. 376802 sample pads had `net: null`. | Graphs now store tracks, arcs, vias and zones read from the original v24 `.kicad_pcb` files. Routing: 296 fully routed, 36 partly routed, 28 not routed. RF nets: 8805 routed, 881 open. Only routed nets count as good connection examples. Of the 376802 null sample pads, 372204 are unconnected on the source board and 4598 are mechanical. Lost nets restored: 0. Truly unconnected pads stay null and are marked `no_connect`. |

## Frozen split

File: `data/v26_clean/split.json`

Checksum: `fd63927a7d3178fd180048caf0e7eb94e0cbc0a115d6a67a37dbf9b5ddb5ae44`

Seed: 20270101

- Train families: 88
- Validation families: 22
- Held-out LinHT families: 1 (`M17-Project/LinHT-hw`, including side-pcb and copies, marked `test_linht`)
- SDR-repeater and copies are excluded from train and validation
- Copies, forks and revisions of a design stay on the same side
- A design has the same side in the RF records and the board records

RF rows: train 4422, validation 775, test_linht 166.

Board rows: train 328, validation 30, test_linht 2.

## Pad nets with `net: null`

The data check counted 376802 sample pads with `net: null`.

Each of those pads was compared with the source board:

- 372204 pads are unconnected on the source board. They stay null and are marked `no_connect`.
- 4598 pads are mechanical. They stay null and are marked mechanical / `no_connect`.
- 0 pads had a lost net that could be restored from the source board.

`mangobanaani/cirradio` could not be loaded by pcbnew. Pad nets for that source were read with the text parser. Pads on that source have empty nets, so they stay `no_connect`.

Original sample files were not edited. Cleaned placements are under `data/v26_clean/samples/`.

## Loader repair

The existing graph loader failed on 21 boards before repair.

Repaired:

- `out/v24_netplace/boards/frankie-eight-days__mochiRadio/CoinCellSensor.kicad_pcb` (`outline_from_footprint_bbox`)
- `out/v24_netplace/boards/PRIETOsara__TelecomTransceiverPCBDesign/RxCircuitTransPCB/PCBTransceiverRxCirc.kicad_pcb` (`outline_area_from_bbox`)

Still failing, because the board has fewer than 3 nets:

- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-e2-rfjunction/pcb-e2-rfjunction.kicad_pcb` (`nets_0`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-e2-revA-E3/pcb-e2-rfjunction.kicad_pcb` (`nets_0`)
- `out/v24_netplace/boards/movray__antennas/dipole-868/dipole-868.kicad_pcb` (`nets_2`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-e2-rfjunction/pcb-e2-rfjunction.kicad_pcb` (`nets_0`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-e2-revA-E3/pcb-e2-rfjunction.kicad_pcb` (`nets_0`)
- `out/v24_netplace/boards/movray__antennas/moxon-868/moxon-868.kicad_pcb` (`nets_2`)
- `out/v24_netplace/boards/Schenktronics__ST04-quad-mixer/hardware/panel/4ch Mixer Faceplate.kicad_pcb` (`nets_0`)
- `refs/mangobanaani__cirradio/hardware/cirradio-devboard/cirradio-devboard.kicad_pcb` (`nets_0`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/microwave/microwave.kicad_pcb` (`nets_0`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/inductor-coupons/inductor-coupons.kicad_pcb` (`nets_2`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-ring/pcb-c-ring.kicad_pcb` (`nets_0`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-c-ring-revA-R1/pcb-c-ring.kicad_pcb` (`nets_0`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-ring/pcb-c-ring.kicad_pcb` (`nets_0`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-c-ring-revA-R1/pcb-c-ring.kicad_pcb` (`nets_0`)
- `out/v24_netplace/boards/charlieh0tel__rpi_hats/rpi_hat_templates/rpi_hat_template_hat_smt_bot/rpi_hat_template_hat_smt_bot.kicad_pcb` (`nets_0`)
- `out/v24_netplace/boards/charlieh0tel__rpi_hats/rpi_hat_templates/rpi_hat_template_uhat_smt_bot/rpi_hat_template_uhat_smt_bot.kicad_pcb` (`nets_0`)
- `refs/new_sources/kv4p_ht/pcb/v2.1-metal-case/metal-case-front-panel/metal-case-front-panel.kicad_pcb` (`nets_1`)
- `refs/new_sources/kv4p_ht/pcb/v2.1-metal-case/metal-case-back-panel/metal-case-back-panel.kicad_pcb` (`nets_1`)
- `out/v24_netplace/boards/admin-2026__kicad_ems_plugin_pub/boards/patch_array_1x4.kicad_pcb` (`nets_0`)

These 19 boards stay flagged. The loader cannot invent nets that the source board does not have.

## VERIFY

All five VERIFY items passed before any push.

1. PASS. Positions, rotation, side, pad nets and copper match pcbnew within 0.001 mm. Seed 20270101. 30 random boards and 30 random samples. Board fails: 0. Sample fails: 0. Compared parts: 3100. Compared pads: 10570. Compared tracks: 25473. Paths are recorded in `out/v26_clean/verify.json`.
2. PASS. No design is in both train and validation. SDR-repeater is in neither. Train/validation overlap: empty. Split checksum matches the recorded value.
3. PASS. Original samples, labels, manifests, models and cached graphs have the same combined checksum as before the fix: `0ca8d83190174879c04c47ee2e6bb023d53b72ce6726f84188179e14123b34b0`. 5285 original S-parameter files were compared. Mismatches: 0.
4. PASS. No null became 0.0. Null values checked: 98515. Real zeros checked: 45208. Every masked or flagged item has a reason.
5. PASS. The existing training loader loaded 5269 RF rows without training. 5167 of those rows keep at least one null feature. The existing placement loader loaded 341 graphs. The cleaned graphs loader loaded 341 graphs and listed the 19 remaining loader failures. Cleaned RF records loaded: 5363.

## Licence

Each source board licence was checked. Original board files are not uploaded. Full graphs are uploaded only where the licence allows publishing.

Boards left out because of licence: none.

Source links and credits are in `data/v26_clean/licences.json`. There are 101 credited source entries.

## Publish

GitHub branch `netlist-placement` received the rebuild scripts, split, manifests and reports. Large graphs, RF records and sample placements went to Hugging Face only.

GitHub data commit: https://github.com/Supermagnum/RF-router-neural/commit/e06719040296dae6892a8515ddff29548b2448d9

GitHub report commit: https://github.com/Supermagnum/RF-router-neural/commit/fc55c2eff553b978662b4490be7f341571b80828

Hugging Face dataset commit: https://huggingface.co/datasets/Supermag/rf-surrogate-openems/commit/5d086690a80c586749d84e67e72ce360933e12fe

The dataset remains public. Existing Hub files were left in place. `data/v26_clean/` was uploaded as the new folder `v26_clean/`. The dataset card describes the change, counts, known gaps, the split and credits.

Published files were scanned for tokens, passwords, private absolute paths and personal details. No such values were found in the published payload.

## Download confirmation

GitHub `netlist-placement` was cloned into a temporary folder. The committed code, split, manifest and report files matched the local checksums. The first clone was commit `e06719040296dae6892a8515ddff29548b2448d9`. After this report was committed, a second clone of `fc55c2eff553b978662b4490be7f341571b80828` matched the report checksum. Large graph files are not on GitHub.

Hugging Face `v26_clean/` was downloaded into a temporary folder. Local files: 11091. Downloaded files: 11091. Missing: 0. Extra: 0. Checksum mismatches: 0. The downloaded split, manifests, 360 graphs, 5363 RF records and 5363 sample placements loaded.

## Failed or skipped

- Training was skipped, as required.
- openEMS was not started, as required.
- Router work was skipped, as required.
- Unfinished v26 routing code was not committed.
- 19 boards still fail the existing graph loader.
- 1452 gen-v2.2 samples still have no parts.
- 168 Zachnad0 samples still have null place and rotation.
- The first Hugging Face folder upload timed out and wrote no files. The retry used the large-folder upload and completed.
- The first Hugging Face download hit the public rate limit. A later download of the same folder completed, and the checksums matched.
