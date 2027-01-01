# v26_2 report

Phase 3 passed after the four remaining label-rule fixes. The cleaned data was published, models A, B and C were trained, and the trained models were uploaded. All four trained models are FAIL against the baseline rule.

| model | training designs | validation designs | score | best baseline | PASS/FAIL |
| --- | --- | --- | --- | --- | --- |
| A LightGBM | 27 | 7 | mean MAE 0.2486 dB | median MAE 0.2216 dB | FAIL |
| A MLP | 27 | 7 | mean MAE 0.3254 dB | median MAE 0.2216 dB | FAIL |
| B netlist GNN | 196 | 20 | mean position MAE 29.207 mm | neighbour-centre 20.082 mm | FAIL |
| C connection | 172 | 19 | mean join F1 0.8596 | shortest-tree F1 0.9425 | FAIL |

A model passes only if its mean over the seeds beats every baseline on validation. B beats the old v24 GNN (39.060 mm) and still fails because it does not beat the neighbour-centre rule.

## Four label-rule fixes

1. Taiko Denki TMP coaxial jacks are RF connectors. `COAX_RE` and the coax footprint match now include `tmp-?j\d`. The tp4_buffer chain starts at the TMP jacks.
2. A board with a radio module and no exposed RF pin is `uncertain`. `RF_MODULE_RE` includes `wifi.?kit`. Heltec WIFI_KIT_32_V3 stays out of RF training.
3. RF chip names are matched at the start of a word in the part value. Package names such as PGA120 are ignored. Mini-Circuits PGA-103+ and MPGA-105+ still match.
4. `DCF77` in the value of a JST or pin-header connector is not RF evidence. A real DCF77 receiver module can still count.

Changed `out/v26_2/rf_review.md` lines, re-read against the source boards:

- line 37 tp4_buffer: `rf_placement`, start J2, 3 nets `/GATE,/IN,/RFOUT`. J1 and J2 are both TMP jacks.
- line 38 interf_u: `general_placement`. 4003APG120 uses package PGA120.
- line 153 Estacao_ControleIrrigacao: `uncertain`. U1 is WIFI_KIT_32_V3 with no exposed RF pin.
- lines 159-160 and 222-223 meshsat pcb-e1-dock superseded and E4 copies: `general_placement`.
- lines 255-258 meshsat B11 and B12 compute boards: `general_placement`.
- lines 264-275 remaining meshsat pcb-e1-dock boards: `general_placement`.

Later meshsat compute revisions that have a GNSS connector remain `rf_placement`.

## Uncertain boards kept, and the run continued

36 boards are `uncertain`. They are stored as `general_placement` with 0 RF nets and stay out of RF training. The new stop rule says to list them and continue.

| design | split | board |
| --- | --- | --- |
| d0001 | train | boddeke/loox-rf loox_tx |
| d0002 | train | eugeniobaglieri/LoRa1276-breakout-board LoRa |
| d0003 | validation | frankie-eight-days/mochiRadio CoinCellSensor |
| d0004 | train | josevas72/rf-cc1101-esp32 rf_cc1101_v2 xiao |
| d0005 | train | josevas72/rf-cc1101-esp32 rf_cc1101_v2 |
| d0011 | train | josevas72/rf-cc1101-esp32 rf_cc1101 |
| d0014 | validation | olegantonov/skywave-sdr lpf10, lpf15, lpf20, lpf40 |
| d0018 | train | DJ2RF/DoppelLoraModul-RaspberryPi-HAT |
| d0038 | train | Vickyvikranth0712 AquaSense |
| d0042 | train | ronaldsieber LoRaAmbientMonitor |
| d0074 | train | erikvanzijst/radioclock atomic_clock, DCF77 receiver module U23 |
| d0075 | validation | olegantonov/skywave-sdr control |
| d0102 | train | galopago ms88sf2-breakout |
| d0103 | train | galopago RAK11300_BREAKOUT |
| d0104 | train | galopago RAK3172_BREAKOUT |
| d0105 | train | jedwardo-pb hive-sensor |
| d0112 | train | admin-2026 patch_array_1x4, start AE1 |
| d0131 | train | Viniciusom13 Estacao_ControleIrrigacao, WIFI_KIT_32_V3 |
| d0132 | train | thomaslr MultiBand6_Beacon_THT |
| d0133 | train | thomaslr MultiBand6_Beacon |
| d0139 | validation | MelexinVN bs_button |
| d0141 | validation | MelexinVN bs_base |
| d0146 | train | marchello859 zd-2g4 |
| d0147 | train | marchello859 zl_link |
| d0169 | train | KiCad RoyalBlue54L-Feather |
| d0171 | train | marchello859 zerodeck-lite |
| d0179 | validation | sourabh-devrukhkar ESP32_IOT |
| d0197 | train | marchello859 zltap |
| d0204 | train | wayri SPIKE iot-esp-eth-ind |
| d0219 | train | KiCad One-Air-Max |
| d0227 | train | JAICHANGPARK gait_exo_pelvic_hub_8l and titanstride_h48_hub_8l |
| d0234 | train | JAICHANGPARK gaitlite_4l_mainboard |

No non-RF board was labelled `rf_placement` in the changed review lines. The KiCad video demo stays `rf_placement` because P1 is a BNC connector.

## Counts

Before, v26_1_clean:

- train: 148 RF boards, 2197 RF nets, 77 usable RF designs
- validation: 19 RF boards, 127 RF nets, 10 usable RF designs

After the v26_2 rebuild with the four rule fixes and part masks:

- 360 boards, 144 `rf_placement`, 216 `general_placement`, 36 `uncertain`, 1375 RF nets
- train: 127 RF boards, 1270 RF nets, 92 RF designs, 83 usable RF placing designs, 73 usable RF placing designs with at least 3 RF targets
- validation: 16 RF boards, 88 RF nets, 14 RF designs, 11 usable RF placing designs, 9 usable RF placing designs with at least 3 RF targets
- LinHT-hw remains test only: 1 `rf_placement` board and 1 `general_placement` board
- SDR-repeater stays out of training

`out/v26_2/phase_counts.json` still holds counts from an earlier rebuild and is not the current after-count. Current counts are in `out/v26_2/counts_after.json`.

## Planar-studio and ISM02

- planar-studio: 45 boards, 0 RF boards, 0 RF nets
- ISM02: `rf_placement`, start J12, evidence `coax_or_antenna_connector`, 11 RF nets
- ISM02 cause in v26_1_clean: the MCX footprint was not recognized as a coax connector, and the radio start required an RF-named net

## Recovered-board table, train designs dropped in v26_1_clean

| design | cause | decision | masked parts |
| --- | --- | --- | --- |
| d0050 div_4px2 | parts outside outline | recovered | 0 |
| d0073 pocket_sdr_v2.3 | parts outside outline | recovered for placing; RF placing out, fewer than 3 RF targets | 0 |
| d0079 ISM01 | parts outside outline | recovered | 0 |
| d0081 sts1 rf_module | overlap and parts outside outline | kept out, unplaced heap | 13 |
| d0089 v3.0 | parts outside outline | recovered for placing; RF placing out, fewer than 3 RF targets | 0 |
| d0093 v4.1 | parts outside outline | recovered | 0 |
| d0094 v4.0 | parts outside outline | recovered | 0 |
| d0170 underglow2-remote | parts outside outline | recovered | 0 |
| d0187 proto_ufl_pi | parts outside outline | kept out, more than 20 percent masked | 48 |
| d0224 proto_ufl_match | parts outside outline | recovered | 0 |
| d0097 cirradio | overlap kept with no DRC error | recovered for placing; RF placing out, fewer than 3 RF targets | 0 |
| d0056 wififem | courtyard overlap | kept out, more than 20 percent masked | 10 |
| d0060 oresat PA | courtyard overlap | recovered | 2 |
| d0061 70cm_pa | courtyard overlap | recovered | 2 |
| d0072 ULNA_Lband | courtyard overlap | recovered | 11 |
| d0083 zd-lora v1 | courtyard overlap | recovered | 10 |
| d0087 panel_proto_lna | courtyard overlap | kept out, more than 20 percent masked | 108 |
| d0148 panel_saw_eval | courtyard overlap | kept out, more than 20 percent masked | 36 |
| d0158 wilo_receiver | courtyard overlap | kept out, more than 20 percent masked | 22 |
| d0168 gaitlite_4l_kelvin | courtyard overlap | recovered for placing; RF placing out, fewer than 3 RF targets | 2 |
| d0180 proto_ads_bee_detector | courtyard overlap and parts outside outline | recovered | 1 |
| d0242 MWGEN-G1 | courtyard overlap and parts outside outline | kept out, more than 20 percent masked | 197 |

Validation:

| design | cause | decision | masked parts |
| --- | --- | --- | --- |
| d0010 dipole-868 | loader fail, unfinished | kept out | 0 |
| d0012 moxon-868 | loader fail, unfinished | kept out | 0 |
| d0067 anyleaf single radio | courtyard overlap | recovered | 12 |
| d0069 anyleaf dual radio | courtyard overlap | kept out, more than 20 percent masked | 25 |

Recovered-board PNGs: `out/v26_2/recovered/` (25 files). Those PNGs stay local. They are not committed to GitHub.

Cirradio uses the corrected GitHub board stored for the previous clean set. `data/v26_clean/` and `data/v26_1_clean/` were not edited.

## Phase 3 results

| check | result |
| --- | --- |
| planar-studio 0 RF boards and 0 RF nets | pass |
| ISM02 rf_placement from MCX J12 | pass |
| half-bridge filter test | pass |
| unnamed antenna, matching network and radio chain | pass |
| TMP jack, WIFI_KIT, PGA120 and DCF77 header tests | pass |
| masked parts give no training loss and no score | pass |
| split checksum unchanged, no design on both sides | pass |
| S-parameters identical to v26_1_clean, 5363 records | pass |
| pad nets identical on 360 boards | pass |

Split checksum: `fd63927a7d3178fd180048caf0e7eb94e0cbc0a115d6a67a37dbf9b5ddb5ae44`.

## Data publish

GitHub branch `netlist-placement`:

- data commit: https://github.com/Supermagnum/RF-router-neural/commit/800401e14d0d31354719e53f3ab6fa6a5a4979ae
- branch: https://github.com/Supermagnum/RF-router-neural/tree/netlist-placement

Hugging Face `Supermag/rf-surrogate-openems`, public:

- v26_2_clean tree: https://huggingface.co/datasets/Supermag/rf-surrogate-openems/tree/main/v26_2_clean
- data commit: https://huggingface.co/datasets/Supermag/rf-surrogate-openems/commit/6b066b460ea1d3c069c22bebeb4fd4dd13ee3d3a

Older folders `v26_clean/` and `v26_1_clean/` were kept. The dataset card states that `v26_2_clean` replaces `v26_1_clean`, explains the part masks, and keeps the licence notes. `M17-Project/LinHT-hw` and `Schenktronics/ST04-quad-mixer` are CC BY-NC-SA 4.0 (non-commercial). LinHT-hw is test only.

Large graphs, RF records and sample dumps went to Hugging Face. GitHub has the manifests, split, licences, tools and review files.

### Download verification

GitHub download of commit `800401e`: licences, manifests, split, split checksum, `rf_review.md`, `phase3_verify.json`, `counts_after.json` and `v26_2_rf_nets.py` matched the local files. Graphs, RF records and samples were absent from GitHub, as intended.

Hugging Face download of `v26_2_clean`: dataset private false, 11091 local files, 11091 remote files, missing 0, extra 0, checksum mismatches 0, 360 boards loaded, split checksum unchanged.

## Training

Each run was estimated first. None exceeded 2 hours.

| model | estimate s | elapsed s |
| --- | --- | --- |
| A | 397.0 | 423.7 |
| B | 145.8 | 754.0 |
| C | 74.3 | 230.4 |

Seeds 26, 27 and 28. Tuning used training folds grouped by design. Validation was scored once at the end. LinHT-hw was scored only as a final test.

### A RF states

Features: 43 values plus 43 missing flags. Targets: S11 and S21 in dB, with RF band masks. SWR is calculated from predicted S11. Train 4422, validation 775, LinHT 166.

Median validation mean MAE 0.2216 dB, SWR MAE 3.542.

LightGBM tuned to `n_estimators` 80 and `max_depth` 4. Mean validation MAE 0.2486 dB, SWR MAE 18.148. The three seeds gave the same score.

| band MHz | LightGBM S11 MAE | LightGBM S21 MAE | median S11 MAE | median S21 MAE |
| --- | --- | --- | --- | --- |
| 145 | 0.247 | 1.038 | 0.003 | 0.112 |
| 435 | 0.054 | 0.334 | 0.179 | 0.113 |
| 870 | 0.020 | 0.113 | 0.108 | 0.582 |
| 1270 | 0.023 | 0.349 | 0.064 | 0.412 |
| 1296 | 0.025 | 0.346 | 0.071 | 0.435 |
| 1305 | 0.028 | 0.362 | 0.089 | 0.507 |

MLP tuned to hidden sizes 64 and 32. Mean validation MAE 0.3254 dB, SWR MAE 25.237. Seed MAE values: 0.3125, 0.3351, 0.3285.

v23_measured on the same validation samples: 417 of 775 had a measured row, 358 had no measured row. Mean MAE 0.0350 dB on bands 145, 435, 870 and 1296. 354 of those 417 scored samples were in the v23_measured training data. Holdout repos were `cfbird/ULNA-Lband-2S` and `alicjamusial/LNA`. v23_measured predicts family-anchor deltas. Absolute S is the family anchor plus the predicted delta.

### B placing and rotation

One netlist GNN on usable boards, with design weights and part masks. Locked parts and edge connectors stay fixed. Other target parts are moved away and the net is trained to put them back. Position is predicted relative to connected parts. 0 and 180 degrees stay different. Pretrain on usable general and RF boards, then fine-tune on usable RF boards.

Validation, 25 boards:

| scorer | all | RF | general | with recovered | without recovered |
| --- | --- | --- | --- | --- | --- |
| neighbour-centre | 20.082 mm | 17.672 mm | 22.693 mm | 20.082 mm | 20.503 mm |
| v24 GNN | 39.060 mm | 35.935 mm | 42.446 mm | 39.060 mm | 40.121 mm |
| v26_2 mean of 3 seeds | 29.207 mm | 26.209 mm | 32.455 mm | 29.207 mm | 29.707 mm |

Seed position MAE: 25.012, 34.786, 27.823. Mean rotation accuracy 0.541.

### C connections

The netlist decides what connects to what. The model predicts direct pad joins, trace width and layer on fully routed nets with 2 to 16 pads. Train 21669 nets, validation 765 nets. Most common width 0.25 mm. Most common layer F.Cu.

| scorer | join F1 all | RF | general | width MAE | layer accuracy |
| --- | --- | --- | --- | --- | --- |
| shortest-tree baseline | 0.9425 | 0.9224 | 0.9694 | 0.122 | 0.736 |
| v26_2 mean of 3 seeds | 0.8596 | 0.8435 | 0.8813 | 0.140 | 0.538 |

Join F1 was the same on all three seeds. Layer accuracy was 0.565 on seeds 26 and 27, and 0.484 on seed 28.

## LinHT-hw test

LinHT-hw was used only as a final test.

- A LightGBM mean MAE 0.5425 dB, SWR MAE 33.619
- A MLP mean MAE 0.5583 dB, SWR MAE 33.723
- B position MAE 34.366 mm, rotation accuracy 0.225, scored with the best validation seed
- C join F1 0.9065, RF 0.9050, general 1.0, width MAE 0.103, layer accuracy 0.509, scored with the seed 26 model

## Learning curves

- A MLP loss: `out/v26_2/curves/A_mlp_loss.png`
- B placement train MAE: `out/v26_2/curves/B_place_mae.png`
- C join F1: `out/v26_2/curves/C_join_f1.png`

## Model upload

Hugging Face, public, new folder only:

- models tree: https://huggingface.co/datasets/Supermag/rf-surrogate-openems/tree/main/models/v26_2
- models upload commit: https://huggingface.co/datasets/Supermag/rf-surrogate-openems/commit/013457082de8e5bb2a0c648ec95bf88f4e0f6488
- dataset card with PASS/FAIL: https://huggingface.co/datasets/Supermag/rf-surrogate-openems/commit/b9699159f2994a15b915c8a4084e873e4c7f2ffb

GitHub code and report commit: https://github.com/Supermagnum/RF-router-neural/commit/a979463ebc8c09bc1f17d9cb0563872f4b39017f

All four models are marked FAIL and labelled "experimental, did not beat the baseline". The card states that the training data includes CC BY-NC-SA 4.0 boards. Existing Hub files other than the dataset card were left unchanged.

Downloaded `models/v26_2` again: 88 files, checksum mismatches 0. Loaded the downloaded models and compared them with the local models on 20 validation samples for A, 20 validation boards for B, and 20 validation nets for C. Predictions matched.

## Failed or skipped

- A LightGBM, A MLP, B and C all trained and all FAIL the baseline rule
- No model was left untrained, so none is marked NOT TRAINED
- No training run was stopped for the 2 hour limit
- B and C runtime estimates were low; both runs still finished under 2 hours
- No router work and no new openEMS runs
- No further training after this report
