# Corrected training data v26_1_clean

This report covers the lost cirradio pad nets and the RF net labels from `data/v26_clean/`. Counts come from the corrected files under `data/v26_1_clean/`. Original samples, labels, manifests, graphs, models and `data/v26_clean/` were not edited.

No training, no openEMS runs, and no router work were done.

## Cause

Two separate problems made cirradio look empty.

1. The local source copy `refs/mangobanaani__cirradio/hardware/cirradio-devboard/cirradio-devboard.kicad_pcb` is the older generated board from commit `882a65ad151ae9bcb79fcb4cab4bb1878043884b`. That file is KiCad version 20231014, 643987 bytes, sha256 `a5b752b71a7d18be1467af85e61bd8b1d3957a92bafede543eab9735bdaf176e`. The generator wrote footprints and pads, and it did not write pad nets. pcbnew cannot load that file. The v26_clean graph for this local copy had 0 nets and 0 pads with a net.
2. The current GitHub board at commit `284c5dc03a4e6b2ab3f1596ccabdc6d3860af40c` is KiCad version 20260206, 6047754 bytes, sha256 `324089d306558e5c59a603687c50daf1d49e40f96c0b5653329094b6a16259d5`. That file stores nets by name only, as `(net "GND")`, with no numbered net list. The earlier parser required a numbered net list, so a name-only board was also read as having no nets.

The local copy differs from GitHub. The local refs clone is pinned to the older commit. A read-only fetch of the GitHub board was used for the corrected graph. The source tree was not edited.

The corrected cirradio graph was rebuilt from the GitHub board. `collect_nets` now reads both numbered nets and name-only nets. pcbnew can load the GitHub file.

## Cirradio counts

- GitHub board named nets from `collect_nets`: 700. Connected named nets: 204. Unconnected named nets: 496.
- GitHub board pads: 1898. Pads with a net: 1882. Connected pads: 1386. Unconnected named pads: 496. Pads with no net: 16.
- Corrected graph connected nets: 204. Loader ok: true. Placement: `rf_placement`.
- Cirradio RF nets: 10 routed, 0 partly routed, 0 open. Possible RF: 2.
- Local copy differs from GitHub: true.

The expected result was about 700 nets and 1882 of 1898 pads connected. Those counts match the GitHub board. The local generated copy still has 1207 pads and 0 pad nets.

## Before and after

| Area | Before (`v26_clean`) | After (`v26_1_clean`) |
| --- | --- | --- |
| Cirradio graph | 0 nets. 0 pads with a net. Loader failed. | 204 connected nets. 1882 of 1898 pads with a net. Loader ok. |
| Null sample pads | 376802 pads with `net: null`. 372204 marked unconnected and 4598 mechanical. Lost nets restored: 0. | Of those 376802 pads, 72128 nets restored, 300076 unconnected, 4598 mechanical. Pads that now have a net: 2108820. |
| Loader failures | 19 boards failed because the graph showed fewer than 3 nets. Cirradio was one of them. | Cirradio restored. 18 boards stay out because the raw file has fewer than 3 connected nets. Loader ok: 342. |
| RF nets | 8805 routed, 881 open. A name match counted as RF. | 2339 RF nets: 2293 routed, 19 partly routed, 27 open. Possible RF: 911. A name match alone is possible RF, not RF. |
| Placement kind | Not stored. | `rf_placement` 168 boards, `general_placement` 192 boards. |
| Train boards | 328 board rows. | `rf_placement` 148, `general_placement` 180. |
| Validation boards | 30 board rows. | `rf_placement` 19, `general_placement` 11. |
| Train designs | Frozen split kept. | `rf_placement` 99, `general_placement` 120. |
| Validation designs | Frozen split kept. | `rf_placement` 14, `general_placement` 11. |
| Held-out LinHT boards | 2 board rows, marked `test_linht`. | `rf_placement` 1, `general_placement` 1. |
| Split | `fd63927a7d3178fd180048caf0e7eb94e0cbc0a115d6a67a37dbf9b5ddb5ae44` | Same checksum. Split bytes are identical. |
| S-parameters, SWR, masks | Unchanged. | Unchanged. 5363 RF records compared. Mismatches: 0. |

Sample placements written: 5363. Cirradio samples: 191. Cirradio pads restored: 72128. Cirradio pads still null: 95680. Cirradio sample nets were restored from the local schematic, because those samples were generated from the local board.

A pad is marked `no_connect` only when the source shows no connected net.

## Source board scan

Scanned 984 source and v24 board files (139 source, 845 v24). Name-only boards: 274. Manifest pad-count mismatches against the graph: 0.

Mismatches between the raw file pad-net count and the graph:

- `refs/mangobanaani__cirradio/hardware/cirradio-devboard/cirradio-devboard.kicad_pcb`: raw pads 1207, raw pads with a net 0, graph pads 1898, graph pads with a net 1882.
- `refs/new_sources/ulna_lband/hardware/ULNA_Lband_2S/ULNA_Lband_2S.kicad_pcb`: raw pads 173, raw pads with a net 169, graph pads 173, graph pads with a net 106.

The cirradio mismatch is the stale local generated board. The corrected graph uses the GitHub board.

The ULNA mismatch is 63 pads stored as `(net 0 "GND")`. pcbnew and the graph treat net 0 as no net. VERIFY compares pcbnew, so the graph was left matching pcbnew: 106 pads with a net.

Parse failures: 48. Of those, 44 KiCad QA files could not be loaded by pcbnew; the parser pad-net counts matched the raw file. Four files could not be read:

- `refs/Isno-Open__OpenSuperRF/hardware/accessories/mikrobus-adapter/mikrobus-adapter.kicad_pcb` (empty file)
- `out/v24_netplace/boards/Ooyn__Student-Rocket-Recovery-Ground-Station---SHROTA-PRO/hardware/kicad/Shrota Pro Verified.kicad_pcb` (empty file)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/qa/data/pcbnew/plugins/fakeboard.kicad_pcb`
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/qa/resources/linux/mimeFiles/kicad/boardFiles/kicadpcb.kicad_pcb`

## Affected boards

Lost-net restore:

- `refs/mangobanaani__cirradio/hardware/cirradio-devboard/cirradio-devboard.kicad_pcb`, rebuilt from the GitHub 20260206 board
- 191 cirradio sample placements under `data/v26_1_clean/samples/`

RF labels were rewritten on all 360 graphs:

- `out/v24_netplace/boards/boddeke__loox-rf/pcb/loox_tx.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/eugeniobaglieri__LoRa1276-breakout-board/LoRa.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/frankie-eight-days__mochiRadio/CoinCellSensor.kicad_pcb` (`general_placement`, split `validation`)
- `out/v24_netplace/boards/josevas72__rf-cc1101-esp32/hardware/pcb-v2/kicad-xiao/rf_cc1101_v2.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/josevas72__rf-cc1101-esp32/hardware/pcb-v2/kicad/rf_cc1101_v2.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/kv4p_ht/pcb/filter-test-boards/MiniCircuits-LTCC/MiniCircuits-LTCC.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Dominik-Workshop__wifi-ble-antenna/pcb/wifi-ble-antenna.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/maelh__radio-frequency-prototype-boards/RF_ProtoBoard/RF_ProtoBoard.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-e2-rfjunction/pcb-e2-rfjunction.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-e2-revA-E3/pcb-e2-rfjunction.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/movray__antennas/dipole-868/dipole-868.kicad_pcb` (`rf_placement`, split `validation`)
- `refs/maelh__radio-frequency-prototype-boards/RF_ProtoBoard/RF_ProtoBoard.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-e2-rfjunction/pcb-e2-rfjunction.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-e2-revA-E3/pcb-e2-rfjunction.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/josevas72__rf-cc1101-esp32/hardware/pcb/kicad/rf_cc1101.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/movray__antennas/moxon-868/moxon-868.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/plansf__915-MHz-RF-Bandpass-Filter/hardware/rf915.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/olegantonov__skywave-sdr/hardware/d1/ecad/lpf10.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/olegantonov__skywave-sdr/hardware/d1/ecad/lpf15.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/olegantonov__skywave-sdr/hardware/d1/ecad/lpf20.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/olegantonov__skywave-sdr/hardware/d1/ecad/lpf40.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/maelh__radio-frequency-prototype-boards/RF_ProtoBoard_Extended/RF_ProtoBoard_Extended.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/sposh-science__Color-Mixer-PCB/rgbled.kicad_pcb` (`general_placement`, split `train`)
- `refs/maelh__radio-frequency-prototype-boards/RF_ProtoBoard_Extended/RF_ProtoBoard_Extended.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/proto_lna_board/proto_lna_board.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/DJ2RF__DoppelLoraModul-RaspberryPi-HAT/DoppelLoraModulauf Raspi.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/Schenktronics__ST04-quad-mixer/hardware/panel/4ch Mixer Faceplate.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/robbsabolovic__nRF54L15_Rebble_Shield/nRF54L15_Rebble_Shield.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/robbsabolovic__nRF54L15_Rebble_Shield_ThroughHole/nRF54L15_Rebble_Shield_ThroughHole.kicad_pcb` (`general_placement`, split `validation`)
- `out/v24_netplace/boards/charlieh0tel__rpi_hats/lora_nicerf_hat/lora_nicerf_hat.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/proto_ads_bee_rf_board/proto_ads_bee_rf_board.kicad_pcb` (`rf_placement`, split `train`)
- `refs/uzzambutt__NorthernStudios-Low-Noise-Amplifier/LNA/LNA.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/alicjamusial_lna/lna/lna.kicad_pcb` (`rf_placement`, split `validation`)
- `refs/tejeez__rf-frontends/lc_bpf/lc_bpf.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Eminkaya0__passive-868mhz-backscatter-tag/hardware/v4_flex_ultra_thin/pasif_etiket_v4_flex.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/volodymyrburdeinyi__ts850-interface/hardware/tp4_buffer/tp4_buffer.kicad_pcb` (`general_placement`, split `validation`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/interf_u/interf_u.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/hackrf/hardware/LNA915/LNA915.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/lna1109/LNA1109.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Selim-Jrad__rf-mixer-PCB/rf Mixer.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Brillar0101__pen-mixer/production/kicad/v1/pen-mixer.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/Eminkaya0__passive-868mhz-backscatter-tag/hardware/v3_pic10lf322/pasif_etiket_v3.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Eminkaya0__passive-868mhz-backscatter-tag/hardware/v4_1_diy_hand_solder/pasif_etiket_v4_diy.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Brillar0101__pen-mixer/production/kicad/pen-mixer.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/Brillar0101__pen-mixer/production/kicad/v2/pen-mixer.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/Vickyvikranth0712__nRF52-Water-Quality-Monitoring-Platform/hardware/KiCad_Project/AquaSense/AquaSense.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/Eminkaya0__passive-868mhz-backscatter-tag/hardware/v2_msp430_wisp/pasif_etiket_v2.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/olegantonov__skywave-sdr/hardware/d1/ecad/uhf.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/olegantonov__skywave-sdr/hardware/d1/ecad/vhf.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/4x1md__phone_rtty_interface/pcb/phone_rtty_rev_a/phone_rtty_rev_a.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/ronaldsieber__LoRaAmbientMonitor_PCB/LoRaAmbientMonitor_PCB/LoRaAmbientMonitor_PCB.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/tomtor__STM32-RFM95-PCB/STM-LORA.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/4x1md__phone_rtty_interface/pcb/phone_rtty_rev_b/phone_rtty_rev_b.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/ad-astra-et-ultra__R.F.-Transceiver-PCB/pcb.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/tomtor__STM32-RFM95-PCB/AVR-LORA-805.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/tomtor__STM32-RFM95-PCB/AVR-LORA.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/RayanA04__433MHz-BLE-Radio/hardware/433MHz-BLE-Radio.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Kubranur-code__nrf54-ble-sensor/nrf54-ble-sensor.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/pocketsdr/FE_8CH/HW/div_4px2/div_4px2.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300R/01-Interface/PA300R.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/mlab-modules__RFSWITCH01/hw/sch_pcb/RFSWITCH01.kicad_pcb` (`rf_placement`, split `train`)
- `refs/mlab-modules__RFSWITCH01/hw/sch_pcb/RFSWITCH01.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/mlab-modules__RFIQINT02/hw/sch_pcb/RFIQINT02B.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/PRIETOsara__TelecomTransceiverPCBDesign/TxCircuitTransPCB/PCBTransceiverTxCirc.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/mlab-modules__RFIQINT01/hw/sch_pcb/RFIQINT01B.kicad_pcb` (`general_placement`, split `validation`)
- `refs/tejeez__rf-frontends/wififem/wififem.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Venky474__STM32_RF_Demo_PCB/STM32_RF.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/pd0wm__simple-sdr/pcb/sdr.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/zeroerrata__wideband-lna-433/kicad/wideband_lna_saw433.kicad_pcb` (`rf_placement`, split `validation`)
- `refs/oresat__oresat-c3-rf/KiCad/amp-PA-GRF5504-with-detect.kicad_pcb` (`rf_placement`, split `train`)
- `refs/zeroerrata__wideband-lna-433/kicad/wideband_lna_saw433.kicad_pcb` (`rf_placement`, split `validation`)
- `refs/tejeez__rf-frontends/70cm_2W_PA/70cm_pa.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/mlab-modules__ISM02/hw/sch_pcb/ISM02.kicad_pcb` (`general_placement`, split `validation`)
- `out/v24_netplace/boards/denysderihlazov__stm32-nrf24-wireless-node/hardware/revB/kicad/nRF24Radio_STM32G431KB.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/sjperson__audio-transceiver/hardware/kicad/tpg-transceptor.kicad_pcb` (`general_placement`, split `validation`)
- `out/v24_netplace/boards/AndreyPodlesni__stm32wl-lora-rf-pcb/STM32Lora_Tempreture_sensor.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Schenktronics__ST04-quad-mixer/hardware/mixer/4ch Mixer.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/anyleaf_elrs/kicad files/single radio pcb.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/jpmlima__scalingRF/hardware/poe_module/poe_module.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/anyleaf_elrs/kicad files/dual radio pcb.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zd-lora/hardware/kicad/zd-lora.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/zeroerrata__mast-lna-868/kicad/lna868_mast.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/ulna_lband/hardware/ULNA_Lband_2S/ULNA_Lband_2S.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/pocketsdr/FE_2CH/HW/v2.3/pocket_sdr_v2.3.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/erikvanzijst__radioclock/kicad/atomic_clock.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/olegantonov__skywave-sdr/hardware/d1/ecad/control.kicad_pcb` (`general_placement`, split `validation`)
- `out/v24_netplace/boards/PRIETOsara__TelecomTransceiverPCBDesign/RxCircuitTransPCB/PCBTransceiverRxCirc.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/wa1hco__Synthesizer-VHF/hardware/Synthesizer-VHF.kicad_pcb` (`rf_placement`, split `train`)
- `refs/wa1hco__Synthesizer-VHF/hardware/Synthesizer-VHF.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/olegantonov__skywave-sdr/hardware/d1/ecad/hf.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/mlab-modules__ISM01/hw/sch_pcb/ISM01.kicad_pcb` (`rf_placement`, split `train`)
- `refs/Isno-Open__OpenSuperRF/hardware/super/isno-super-v1.0.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/sts1_rf_module/rf_module/rf_module.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/exo-12dof-sci-rehab/hardware/eda_kicad_pro/gait_exo_foot_grf_4l.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zd-lora/archive/v1_lr1121/kicad/zd-lora.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/multichannel/multichannel_mixer.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/IPrometheusI__Mixer/v2/PCB/mixer_audio.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/DADDesign-Projects__Asynchronous-SPDIF-Mixer/KiCad/MIxer_SPDIF_V1.0.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/panel_proto_lna_board/panel_proto_lna_board.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/hackrf/hardware/operacake/operacake.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/pocketsdr/FE_4CH/HW/v3.0/v3.0.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/volodymyrburdeinyi__ts850-interface/hardware/ts850_shield.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zd-uhf/hardware/kicad/zd-uhf.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/ur8us__astra918sdr-felix/KiCAD/astra918sdr-felix.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/pocketsdr/FE_8CH/HW/v4.1/v4.1.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/pocketsdr/FE_8CH/HW/v4.0/v4.0.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zd-sdr/hardware/kicad/zd-sdr.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/hackrf/hardware/neapolitan/neapolitan.kicad_pcb` (`rf_placement`, split `train`)
- `refs/mangobanaani__cirradio/hardware/cirradio-devboard/cirradio-devboard.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/microwave/microwave.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/inductor-coupons/inductor-coupons.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-ring/pcb-c-ring.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-c-ring-revA-R1/pcb-c-ring.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-ring/pcb-c-ring.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-c-ring-revA-R1/pcb-c-ring.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/charlieh0tel__rpi_hats/rpi_hat_templates/rpi_hat_template_hat_smt_bot/rpi_hat_template_hat_smt_bot.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/charlieh0tel__rpi_hats/rpi_hat_templates/rpi_hat_template_uhat_smt_bot/rpi_hat_template_uhat_smt_bot.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/galopago__dil-breakout-pcb/ms88sf2/ms88sf2-breakout.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/galopago__dil-breakout-pcb/rak11300/RAK11300_BREAKOUT.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/galopago__dil-breakout-pcb/rak3172/RAK3172_BREAKOUT.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jedwardo-pb__hive-sensor-hardware/pcb/hive-sensor-pcb-v3b3-oshpark.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/wayri__SPIKE/examples/public_benchmarks/opensource_usb_pd_buck_pcb/usb_pd_buck.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/kv4p_ht/pcb/v2.1-metal-case/metal-case-front-panel/metal-case-front-panel.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/charlieh0tel__emi_magloop/magloop_coupler/magloop_coupler.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/kv4p_ht/pcb/v2.1-metal-case/metal-case-back-panel/metal-case-back-panel.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R4/manufacturing/C01/C01-DFM-ONLY.kicad_pcb` (`general_placement`, split `train`)
- `refs/M17-Project__LinHT-hw/side-pcb/side-pcb.kicad_pcb` (`general_placement`, split `test_linht`)
- `out/v24_netplace/boards/admin-2026__kicad_ems_plugin_pub/boards/patch_array_1x4.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/etere-ai__etere-diy/hardware/knob/pcb/etere-knob.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/Evans-Kwashie__UART-2-RS-485-PCB/RS 485.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/mlab-modules__SATABAL01/hw/sch_pcb/SATABAL01.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/Blaze-Pascal__EKA-PiF-MIFA/KiCad/AntTest.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/etere-ai__etere-diy/hardware/dial/pcb/etere-dial.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/haptic-dial/encoder/Encoder.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/proto_amp_bodge_board/proto_amp_bodge_board.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/charlieh0tel__ddf_array/ddf_big_array_antterm/ddf_big_array_antterm.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R4/witness/R4-Witness-HOLD.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/galopago__dil-breakout-pcb/sa818/SA818_BREAKOUT.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/proto_tracking_comparator_board/proto_tracking_comparator_board.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/ecc83/ecc83-pp.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/ecc83/ecc83-pp_v2.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/borisnimcevic__embroidery-nfc/hardware/embroidery-nfc.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-e5-block/pcb-e5-block.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/handover/H1/v2/ecad/pcb-e5-block/pcb-e5-block.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e5-revA-E5/pcb-e5-block.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-e5-block/pcb-e5-block.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/handover/H1/v2/ecad/pcb-e5-block/pcb-e5-block.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e5-revA-E5/pcb-e5-block.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300FULL/03-Head/PA300FULL_Head.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/pa300-rp2350/hardware/PA300-Logic.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/proto_data_slicer_board/proto_data_slicer_board.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/Viniciusom13__esp32-weather-station-pcb/Estacao_ControleIrrigacao.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/thomaslr__MultiBand6-ESP32-AtomicBeacon/pcb/hole-through/MultiBand6_Beacon_THT.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/thomaslr__MultiBand6-ESP32-AtomicBeacon/pcb/smd/MultiBand6_Beacon.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R4/R4R/PlasmaBridge_R4R.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R4/R4M/fit/R4M-Fit-Only-HOLD.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R4/R4Q/fit/R4Q-Fit-Only-HOLD.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-e-revA-E1/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-e-revA-E1/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/sonde xilinx/sonde xilinx.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/Prateek-elec__elrs-receiver-pcb/hardware/kicad/elrs_receiver.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/MelexinVN__bs_kombo_bs/pcb/bs_button_v.1.0/bs_button.kicad_pcb` (`general_placement`, split `validation`)
- `refs/new_sources/adsbee/kicad/prototyping/proto_ads_bee_mcu_board/proto_ads_bee_mcu_board.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/MelexinVN__bs_kombo_bs/pcb/bs_base_v.1.0/bs_base.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/wodowiesel__SW-Meter/pcb/swmeter.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/coil-tile/kicad/CoilTile.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/charlieh0tel__ddf_array/ddf_big_array_antsw/ddf_big_array_antsw.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/planar-flyback-5w/kicad/PS-FLYBACK-5W.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zd-2g4/hardware/kicad/zd-2g4.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zl-link/hardware/kicad/zl_link.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/panel_saw_eval_board/panel_saw_eval_board.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/srjofficial__satellite-model/hardware/kicad/satellite.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/mlab-modules__BP02/hw/sch_pcb/BP02.kicad_pcb` (`general_placement`, split `validation`)
- `out/v24_netplace/boards/charlieh0tel__emi_magloop/magloop_preamp/magloop_preamp.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/nizarmojab-eng__ESP32-S3-IoT-Board/hardware/Raiden S0-1.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/haptic-dial/stator/Stator.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/zmuhammad07__Walky_Talky/Hardware/WalkieTalkie.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/vendor/aioc/k1-aioc.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/vendor/aioc/k1-aioc.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/gaitlite-w1-daily-wearable/pcb_driver/gaitlite_bms_6s_4l.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/Vira5413__Kinetic_Switch_Pcb/Power_Switch.kicad_pcb` (`rf_placement`, split `validation`)
- `out/v24_netplace/boards/officialayush5839-arch__Wilo-Receiver-PCB/wilo_receiver.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/exo-12dof-sci-rehab/hardware/eda_kicad_pro/gait_exo_crutch_ui_2l.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/field-buck-crossover/kicad/Crossover.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/haptic-dial-planar/stator/Stator.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-p-pack-p2/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-p-pack/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-p-revA-P1/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-p-revA-P2/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-p-revA-P3/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-p-revA-P4/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-p-pack-p2/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-p-pack/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-p-revA-P1/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-p-revA-P2/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-p-revA-P3/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-p-revA-P4/pcb-p-pack.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/planar-plasma-300w/design/PA300/PA300.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/pic_programmer/pic_programmer.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/pa300-b3/design/PA300/PA300.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/rigplane__rig-iq/kicad/rig-iq/rig-iq.kicad_pcb` (`rf_placement`, split `train`)
- `refs/rigplane__rig-iq/kicad/rig-iq/rig-iq.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/complex_hierarchy/complex_hierarchy.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/gaitlite-w1-daily-wearable/pcb_driver/gaitlite_4l_kelvin.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/royalblue54L_feather/RoyalBlue54L-Feather.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/ConnorRigby__underglow2/underglow2-remote/hardware/underglow2-remote.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/marchello859__DevDeck/lite/hardware/kicad/zerodeck-lite.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/kv4p_ht/pcb/KiCAD/kv4p-ht/kv4p-ht.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/sergimarsol__CAN-Bus-Car-Lights-PCB/Car_lights.kicad_pcb` (`general_placement`, split `validation`)
- `out/v24_netplace/boards/charlieh0tel__rpi_hats/rpi_sa8x8hat/rpi_sa8x8hat.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/field-buck/kicad/FieldBuck.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/pa300-guard/hardware/PA300_Guard.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D6/pcb-d-aprs.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D6/pcb-d-aprs.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/planar-gan-60w/kicad/PS-GAN-60W.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/sourabh-devrukhkar__iot-esp32-hw/ESP32_IOT/ESP32_IOT.kicad_pcb` (`general_placement`, split `validation`)
- `refs/new_sources/adsbee/kicad/prototyping/proto_ads_bee_detector_board/proto_ads_bee_detector_board.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/stickhub/StickHub.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D7/pcb-d-aprs.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D7/pcb-d-aprs.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e-revA-E4/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e-revA-E4/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300FULL/02-Guard/PA300FULL_Guard.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/kv4p_ht/pcb/v2.0e/kv4p-ht/kv4p-ht.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D5/pcb-d-aprs.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D5/pcb-d-aprs.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/proto_ufl_pi_board/proto_ufl_pi_board.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/kv4p_ht/pcb/v2.1-metal-case/kv4p-ht/kv4p-ht-metal-case.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/bobberdolle1__SkySweep32/hardware/rev_c/skysweep32_rev_c.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300FULL/02-GuardMonitor/PA300FULL_GuardMonitor.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/cm5_minima/CM5_MINIMA_3.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C6/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C6/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/pa300-c1/hardware/PA300.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/pa300-c2/hardware/PA300.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zl-node/hardware/kicad/zl-node.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C5/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-c-revA-C4/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C5/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-c-revA-C4/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zl-tap/hardware/kicad/zltap.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/pa300-c3/hardware/PA300.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/pa300-c3-dfm3/hardware/PA300.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-a-revA-A18/pcb-a-power.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-a-revA-A18/pcb-a-power.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/pa300-dfm4/hardware/PA300.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/wayri__SPIKE/app/public/demo/ebrake1.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300FULL/01-Main/PA300FULL.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/exo-12dof-sci-rehab/hardware/eda_kicad_pro/gait_exo_joint_ring_6l.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/wayri__SPIKE/examples/esp32/source/iot-esp-eth-ind.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zd-bus/hardware/kicad/zd-bus.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/exo-12dof-sci-rehab/hardware/eda_kicad_pro/gait_exo_bms_charger_4l.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/kit-dev-coldfire-xilinx_5213/kit-dev-coldfire-xilinx_5213.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-b-revA-B11/pcb-b-compute.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-b-revA-B11/pcb-b-compute.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-b-revA-B12/pcb-b-compute.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-b-revA-B12/pcb-b-compute.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-AC120/PlasmaBridge_AC120.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/kv4p_ht/pcb/KiCAD/kv4p-ht-PANEL/kv4p-ht-PANEL.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/heavy-48v-gait-assist/pcb_eda/titanstride_h48_bms_4l.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/heavy-48v-gait-assist/pcb_eda/titanstride_h48_joint_6l.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/video/video.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-e1-dock-e7/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-e1-dock-e7/routed/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-e1-dock/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e-revA-E6/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e-revA-E7/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e-revA-E9/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-e1-dock-e7/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-e1-dock-e7/routed/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-e1-dock/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e-revA-E6/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e-revA-E7/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-e-revA-E9/pcb-e1-dock.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-display/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C17/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C7/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-display/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C17/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C7/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-display-c8/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-display-c8/routed/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C24/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-display-c8/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-display-c8/routed/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C24/pcb-c-display.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zd-lab/hardware/kicad/zd-lab.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/grigoredy-gif__qfh-weather-satellite-station-/pcb/qfh_receiver.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/openair-max/One-Air-Max.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-d-aprs-d9/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-d-aprs/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D10/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D11/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D8/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D9/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-d-aprs-d9/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-d-aprs/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D10/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D11/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D8/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-d-revA-D9/pcb-d-aprs.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A20/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A21/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A20/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A21/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/ConnorRigby__underglow2/hardware/underglow2.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/panel_proto_data_slicer_board/panel_proto_data_slicer_board.kicad_pcb` (`general_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/proto_ufl_match_board/proto_ufl_match_board.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-b-revA-B13/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-b-revA-B13/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/mlab-modules__QFHMIX01/hw/sch_pcb/QFHMIX01E.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/exo-12dof-sci-rehab/hardware/eda_kicad_pro/gait_exo_pelvic_hub_8l.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-b-compute/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-b-revA-B14/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-b-revA-B15/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-b-compute/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-b-revA-B14/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-b-revA-B15/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/heavy-48v-gait-assist/pcb_eda/titanstride_h48_hub_8l.kicad_pcb` (`rf_placement`, split `train`)
- `refs/M17-Project__LinHT-hw/linht-hw.kicad_pcb` (`rf_placement`, split `test_linht`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300ONE/PA300ONE.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/grigoredy-gif__qfh-weather-satellite-station-/pcb_v2/rx2_receiver.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A19/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/rigplane__rig-iq/kicad/rig-iq-rev07/rig-iq-rev07.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A19/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `refs/rigplane__rig-iq/kicad/rig-iq-rev07/rig-iq-rev07.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/gaitlite-w1-daily-wearable/pcb_driver/gaitlite_4l_mainboard.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/tiny_tapeout/tinytapeout-demo.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300ONE-S1/PA300ONE_S1.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300ONE-S2/PA300ONE_S2.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/rigplane__rig-iq/kicad/rig-iq-lite/rig-iq-lite.kicad_pcb` (`rf_placement`, split `train`)
- `refs/new_sources/adsbee/kicad/prototyping/panel_proto_tracking_comparator_board/panel_proto_tracking_comparator_board.kicad_pcb` (`general_placement`, split `train`)
- `refs/rigplane__rig-iq/kicad/rig-iq-lite/rig-iq-lite.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R5/PlasmaBridge_R5.kicad_pcb` (`general_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300ONE-S3/PA300ONE_S3.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300ONE-S4/PA300ONE_S4.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/charlieh0tel__ddf_array/ddf_big_array_panel/ddf_big_array_panel.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/MR-DOS__MWGEN-G1/MWGEN-G1.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300ONE-S5/PA300ONE_S5.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300ONE-S6/PA300ONE_S6.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300ONE-S7J/PA300ONE_S7J.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R1/PlasmaBridge_R1.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R2/PlasmaBridge_R2.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R3/PlasmaBridge_R3.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R4/PlasmaBridge_R4.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R4/R4G/PlasmaBridge_R4G.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R4/R4S/PlasmaBridge_R4S.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-a-power/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A22/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-a-power/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A22/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R4/R4D/PlasmaBridge_R4D.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-a-power-a23/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A24/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-a-power-a23/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-a-revA-A24/pcb-a-power.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/order/superseded/meshsat-pcb-b-revA-B16-quote/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/order/superseded/meshsat-pcb-b-revA-B16-quote/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-b-compute-b19/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-b-compute-b19/pcb-b-compute.kicad_pcb` (`rf_placement`, split `train`)

## Loader retry

The 19 boards that failed the v26_clean loader were retried. Cirradio now loads. The other 18 stay out because the raw file has fewer than 3 connected nets:

- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-e2-rfjunction/pcb-e2-rfjunction.kicad_pcb` (raw connected nets 0, `nets_0`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-e2-revA-E3/pcb-e2-rfjunction.kicad_pcb` (raw connected nets 0, `nets_0`)
- `out/v24_netplace/boards/movray__antennas/dipole-868/dipole-868.kicad_pcb` (raw connected nets 2, `nets_2`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-e2-rfjunction/pcb-e2-rfjunction.kicad_pcb` (raw connected nets 0, `nets_0`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-e2-revA-E3/pcb-e2-rfjunction.kicad_pcb` (raw connected nets 0, `nets_0`)
- `out/v24_netplace/boards/movray__antennas/moxon-868/moxon-868.kicad_pcb` (raw connected nets 2, `nets_2`)
- `out/v24_netplace/boards/Schenktronics__ST04-quad-mixer/hardware/panel/4ch Mixer Faceplate.kicad_pcb` (raw connected nets 1, `nets_0`)
- `out/v24_netplace/boards/KiCad__kicad-source-mirror/demos/microwave/microwave.kicad_pcb` (raw connected nets 0, `nets_0`)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/inductor-coupons/inductor-coupons.kicad_pcb` (raw connected nets 2, `nets_2`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-ring/pcb-c-ring.kicad_pcb` (raw connected nets 0, `nets_0`)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-c-ring-revA-R1/pcb-c-ring.kicad_pcb` (raw connected nets 0, `nets_0`)
- `refs/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-ring/pcb-c-ring.kicad_pcb` (raw connected nets 0, `nets_0`)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/superseded/meshsat-pcb-c-ring-revA-R1/pcb-c-ring.kicad_pcb` (raw connected nets 0, `nets_0`)
- `out/v24_netplace/boards/charlieh0tel__rpi_hats/rpi_hat_templates/rpi_hat_template_hat_smt_bot/rpi_hat_template_hat_smt_bot.kicad_pcb` (raw connected nets 0, `nets_0`)
- `out/v24_netplace/boards/charlieh0tel__rpi_hats/rpi_hat_templates/rpi_hat_template_uhat_smt_bot/rpi_hat_template_uhat_smt_bot.kicad_pcb` (raw connected nets 0, `nets_0`)
- `refs/new_sources/kv4p_ht/pcb/v2.1-metal-case/metal-case-front-panel/metal-case-front-panel.kicad_pcb` (raw connected nets 1, `nets_1`)
- `refs/new_sources/kv4p_ht/pcb/v2.1-metal-case/metal-case-back-panel/metal-case-back-panel.kicad_pcb` (raw connected nets 1, `nets_1`)
- `out/v24_netplace/boards/admin-2026__kicad_ems_plugin_pub/boards/patch_array_1x4.kicad_pcb` (raw connected nets 0, `nets_0`)

## RF filter

`rf`, `ant`, `att` and similar tokens match only as separate words. INTERFACE, BATTERY and QUANTITY are not RF. RF_IN, ANT and PA_VHF_OUT are possible RF. A net is RF only when it sits on a traced RF chain. Supply, ground, bias, enable and digital nets are excluded.

## 15 random boards for RF net review

Seed: 20270101. Count: 15. Full lists are in `out/v26_1_clean/rf_nets_sample.json`.

- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/ecad/pcb-c-display/pcb-c-display.kicad_pcb` (`general_placement`)
  - RF nets: (none)
  - Possible RF: /TX_A, /TX_INHIBIT_n, /TX_K, /TX_LAMPTEST
- `refs/M17-Project__LinHT-hw/side-pcb/side-pcb.kicad_pcb` (`general_placement`)
  - RF nets: (none)
  - Possible RF: (none)
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PA300ONE-S4/PA300ONE_S4.kicad_pcb` (`rf_placement`)
  - RF nets: /A1, /A2, /A3, /A4, /A5, /B1, /B2, /B3, /B4, /B5, /BL_A1, /BL_B1, /GH_A, /GH_B, /GL_A, /GL_B, /HB_A, /HB_B, /HI_A, /HI_B, /HO_A, /HO_B, /IN_AH, /IN_AL, /IN_BH, /IN_BL, /LINK_P, /LI_A, /LI_B, /LO_A, /LO_B, /OUT_P, /PERMIT, /RECT_P, /SEC_A, /SEC_B, /SW_A, /SW_B
  - Possible RF: (none)
- `out/v24_netplace/boards/JAICHANGPARK__gait-robotics-skills/samples/exo-12dof-sci-rehab/hardware/eda_kicad_pro/gait_exo_joint_ring_6l.kicad_pcb` (`general_placement`)
  - RF nets: (none)
  - Possible RF: CAN_RX, CAN_TX
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/PlasmaBridge-R3/PlasmaBridge_R3.kicad_pcb` (`rf_placement`)
  - RF nets: /A1, /A2, /A3, /A4, /A5, /B1, /B2, /B3, /B4, /B5, /BL_A1, /BL_B1, /GH_A, /GH_B, /GL_A, /GL_B, /HB_A, /HB_B, /HI_A, /HI_B, /HO_A, /HO_B, /IN_AH, /IN_AL, /IN_BH, /IN_BL, /LINK_P, /LI_A, /LI_B, /LO_A, /LO_B, /OUT_P, /PERMIT, /RECT_P, /SEC_A, /SEC_B, /SW_A, /SW_B
  - Possible RF: (none)
- `out/v24_netplace/boards/josevas72__rf-cc1101-esp32/hardware/pcb-v2/kicad-xiao/rf_cc1101_v2.kicad_pcb` (`general_placement`)
  - RF nets: (none)
  - Possible RF: (none)
- `out/v24_netplace/boards/galopago__dil-breakout-pcb/rak11300/RAK11300_BREAKOUT.kicad_pcb` (`general_placement`)
  - RF nets: (none)
  - Possible RF: (none)
- `out/v24_netplace/boards/officialayush5839-arch__Wilo-Receiver-PCB/wilo_receiver.kicad_pcb` (`rf_placement`)
  - RF nets: RF_ANT
  - Possible RF: (none)
- `refs/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-b-revA-B14/pcb-b-compute.kicad_pcb` (`rf_placement`)
  - RF nets: /GNSS_ANT, /GNSS_RF_IN
  - Possible RF: /PCIe_RX_N, /PCIe_RX_P, /PCIe_TX_N, /PCIe_TX_P, /TX_INHIBIT_n
- `out/v24_netplace/boards/Kubranur-code__nrf54-ble-sensor/nrf54-ble-sensor.kicad_pcb` (`rf_placement`)
  - RF nets: /ANT_FEED
  - Possible RF: /ANT, /RF, /RF_M1, /RF_M2
- `out/v24_netplace/boards/etere-ai__etere-diy/hardware/dial/pcb/etere-dial.kicad_pcb` (`general_placement`)
  - RF nets: (none)
  - Possible RF: (none)
- `out/v24_netplace/boards/marchello859__DevDeck/modules/zd-bus/hardware/kicad/zd-bus.kicad_pcb` (`general_placement`)
  - RF nets: (none)
  - Possible RF: HOST_RX_MCU_TX, HOST_TX_MCU_RX, KL_RX, KL_TX, KL_TX_G, LL_TX, LL_TX_G
- `out/v24_netplace/boards/jonahsaunders__planar-studio/examples/pa300-dfm4/hardware/PA300.kicad_pcb` (`rf_placement`)
  - RF nets: /BL_A1, /BL_A2, /BL_B1, /BL_B2, /GH_A, /GH_B, /GL_A, /GL_B, /HB_A, /HB_B, /HI_A, /HI_B, /HO_A, /HO_B, /IN_AH, /IN_AL, /IN_BH, /IN_BL, /LINK_P, /LI_A, /LI_B, /LO_A, /LO_B, /OUT_P, /PERMIT, /RECT_N, /RECT_P, /SEC_A, /SEC_B, /SW_A, /SW_B
  - Possible RF: (none)
- `out/v24_netplace/boards/galopago__dil-breakout-pcb/rak3172/RAK3172_BREAKOUT.kicad_pcb` (`general_placement`)
  - RF nets: (none)
  - Possible RF: (none)
- `out/v24_netplace/boards/meshsat__meshsat-fieldkit/v2/release/revA/boards/meshsat-pcb-c-revA-C6/pcb-c-display.kicad_pcb` (`general_placement`)
  - RF nets: (none)
  - Possible RF: /TX_A, /TX_INHIBIT_n, /TX_K, /TX_LAMPTEST

## VERIFY

All five VERIFY items passed before any push of this report. The earlier code commit was pushed after the first VERIFY pass. After leftover ground, supply, enable and power names were excluded, VERIFY was run again and passed.

1. PASS. On every board pcbnew can load, the number of pads with a net matches the graph. pcbnew boards: 359. Raw-text boards: 1. Fails: 0.
2. PASS. Pad nets match the source board. Seed 20270101. Compared pads: 25030. Fails: 0.
   30 random samples:
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_wide_6__57250a62/placement.json`
   - `data/v26_1_clean/samples/greatscottgadgets_hackrf__wideband_sdr__v21_anchor_0__87938dd6/placement.json`
   - `data/v26_1_clean/samples/WA1CYB_SDR_Gen2__vhf_sdr__v21_anchor_0__39e86c83/placement.json`
   - `data/v26_1_clean/samples/Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__01e171b1/placement.json`
   - `data/v26_1_clean/samples/maelh_radio-frequency-prototype-boards__rf_proto__v21_anchor_0__c245713e/placement.json`
   - `data/v26_1_clean/samples/Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__f576e657/placement.json`
   - `data/v26_1_clean/samples/Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_wide_0__f52a5edf/placement.json`
   - `data/v26_1_clean/samples/mlab-modules_RFSWITCH01__rf_switch__v21_anchor_0__4cc6bbc7/placement.json`
   - `data/v26_1_clean/samples/tejeez_rf-frontends__uhf_pa__v21_anchor_0__c82a7c48/placement.json`
   - `data/v26_1_clean/samples/mlab-modules_RFSWITCH01__rf_switch__v21_wide_0__928b8ee6/placement.json`
   - `data/v26_1_clean/samples/osqzss_PocketSDR__div_4way__v21_wide_0__cec0bf72/placement.json`
   - `data/v26_1_clean/samples/PantsForBirds_adsbee__adsb_lna__v21_anchor_0__a33c9cd5/placement.json`
   - `data/v26_1_clean/samples/tejeez_rf-frontends__uhf_pa__v21_anchor_0__f6849786/placement.json`
   - `data/v26_1_clean/samples/M17-Project_LinHT-hw__uhf_fe__v21_anchor_0__91a657db/placement.json`
   - `data/v26_1_clean/samples/PantsForBirds_adsbee__adsb_lna__v21_anchor_0__793b2802/placement.json`
   - `data/v26_1_clean/samples/mlab-modules_RFSWITCH01__rf_switch__v21_wide_0__c6398d98/placement.json`
   - `data/v26_1_clean/samples/do1xx_sawfilter-mini-open__saw__v21_wide_0__dbda0b7c/placement.json`
   - `data/v26_1_clean/samples/librespacefoundation_satnogs-comms-hardware__uhf_s_comms__v21_wide_0__ae1ebf3b/placement.json`
   - `data/v26_1_clean/samples/wa1hco_Synthesizer-VHF__vhf_synth__v21_anchor_0__865bf537/placement.json`
   - `data/v26_1_clean/samples/osqzss_PocketSDR__div_4way__v21_wide_0__a77f9e9e/placement.json`
   - `data/v26_1_clean/samples/oresat_oresat-c3-rf__uhf_pa__v21_wide_0__487e0576/placement.json`
   - `data/v26_1_clean/samples/mlab-modules_RFSWITCH01__rf_switch__v21_anchor_0__c67e7c94/placement.json`
   - `data/v26_1_clean/samples/wa1hco_Synthesizer-VHF__vhf_synth__v21_wide_6__90dcd48d/placement.json`
   - `data/v26_1_clean/samples/PantsForBirds_adsbee__saw_eval__v21_anchor_0__1b97f145/placement.json`
   - `data/v26_1_clean/samples/Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_anchor_0__fbdd5043/placement.json`
   - `data/v26_1_clean/samples/cfbird_ULNA-Lband-2S__lna_23cm__v21_wide_0__4f20ec7e/placement.json`
   - `data/v26_1_clean/samples/wa1hco_Synthesizer-VHF__vhf_synth__v21_wide_0__7d975bca/placement.json`
   - `data/v26_1_clean/samples/myriadrf_LimeRFE__rfe_multiband__v21_wide_0__ba647812/placement.json`
   - `data/v26_1_clean/samples/Zachnad0_KICAD_VHF-FM-2m-TxRx-STM32__vhf_rx__v21_anchor_0__2b6dfb7c/placement.json`
   - `data/v26_1_clean/samples/alicjamusial_LNA__lna_400_440__v21_wide_0__4e1e1ffd/placement.json`
   10 cirradio samples:
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_wide_0__0617ca9d/placement.json`
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_wide_0__35b15dfd/placement.json`
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_bad_1__35ec399a/placement.json`
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_anchor_0__1718aba8/placement.json`
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_anchor_0__c76d4666/placement.json`
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_wide_0__1083506c/placement.json`
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_wide_0__73c350cb/placement.json`
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_wide_0__41ba2494/placement.json`
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_anchor_0__1def199d/placement.json`
   - `data/v26_1_clean/samples/mangobanaani_cirradio__uhf_fe__v21_anchor_0__43ea584e/placement.json`
3. PASS. RF_IN, ANT and PA_VHF_OUT are possible RF. INTERFACE, BATTERY and QUANTITY are not RF.
4. PASS. Original files, `data/v26_clean/` and the S-parameters have unchanged checksums. The split is identical.
   - `data/v26_clean`: ee521a47c8c434f74ed1088d88c2dbb510492d6009af243f22599c109f02e17b
   - split.json: ac82fd3e3bccc555ea7024d5f96fe0484024d8dfdda2fea193f2095a1b4f524f
   - samples: 777fc8ed5ceac7df7f5f1f9a08964aff1f792affd5e8934a88c7cbe6189b62fd
   - v24 graphs: 11ee7d87c83522e3c7e6731c8a54a5f9d5681e76973a022cf6a54078061d7407
   - board manifest: 4b45b04c03ec2ef09f13f526eeb7fcf9f7a3925f01dc26bac633fc26a23b53aa
   - models: 823f9071be71890914bdd2f187a219e6dad6210b5e9ea57c7072d91c802350f1
   - S-parameter labels: 75c5e9f09bb4820e958c652cd5b6bf291d4c778398f6eb32f5af9ff27a77007f
   - split.sha256: fd63927a7d3178fd180048caf0e7eb94e0cbc0a115d6a67a37dbf9b5ddb5ae44
5. PASS. Existing RF loader rows: 5269. Existing placement graphs: 341. v26_1 graphs loaded: 342. Remaining loader failures: 18. RF records: 5363. Sample placements: 5363.

## Publish

GitHub branch `netlist-placement` received the rebuild scripts, split, manifests and reports. Large graphs, RF records and sample placements went to Hugging Face only.

GitHub branch: https://github.com/Supermagnum/RF-router-neural/tree/netlist-placement

GitHub net restore commit: https://github.com/Supermagnum/RF-router-neural/commit/dd49c303471aea5aeef48550c96231d88845813a

GitHub RF exclusion commit: https://github.com/Supermagnum/RF-router-neural/commit/c0702df5e162b1a8ea612edf1bca22537733a606

GitHub report commit: https://github.com/Supermagnum/RF-router-neural/commit/d4a5253287fc6f7a2fa926bec6d0307d132e69ea

Hugging Face dataset commit: https://huggingface.co/datasets/Supermag/rf-surrogate-openems/commit/29e5964c13d68c3c2898286f3399d04134999ce1

The dataset remains public. Existing Hub files were left in place, including `v26_clean/`. `data/v26_1_clean/` was uploaded as the new folder `v26_1_clean/`. Graph files and `manifest_boards.json` that had been uploaded before the RF exclusion fix were replaced inside that new folder only. The dataset card says that `v26_1_clean` replaces `v26_clean` and why. It also says that LinHT-hw and ST04-quad-mixer are CC BY-NC-SA 4.0 (non-commercial).

## Download confirmation

GitHub `netlist-placement` was cloned into a temporary folder. The committed code, split and manifest files matched the local checksums. The first clone was commit `c0702df5e162b1a8ea612edf1bca22537733a606`. A later clone of the report commit `d4a5253287fc6f7a2fa926bec6d0307d132e69ea` matched the report checksum `36d744d061c2d78a9b8bad2285080ae49c1eb6e57f92befab038dda723e56dd4`. Large graph files are not on GitHub.

Hugging Face `v26_1_clean/` was downloaded into a temporary folder. Local files: 11091. Downloaded files: 11091. Missing: 0. Extra: 0. Checksum mismatches: 0. The downloaded split, 360 graphs, 5363 RF records and 5363 sample placements loaded. The existing RF loader loaded 5269 rows. The existing placement loader loaded 341 graphs. The v26_1 loader loaded 342 graphs and listed the 18 remaining loader failures.

The first Hugging Face download hit the public rate limit of 5000 resolver requests per 5 minutes. A later download of the same folder completed, and the checksums matched.

## Failed or skipped

- Training was skipped, as required.
- openEMS was not started, as required.
- Router work was skipped, as required.
- Unfinished v26 routing code was not committed.
- 18 boards still fail the existing graph loader because the raw file has fewer than 3 connected nets.
- The local cirradio refs copy is still the older generated board with no pad nets. The corrected graph uses the GitHub board. Cirradio sample nets were restored from the local schematic.
- ULNA_Lband_2S stores 63 pads as net 0 named GND. The graph matches pcbnew and leaves those pads without a net.
- Four source or v24 files could not be read.
- The first Hugging Face folder upload timed out. A later batched upload completed.
- The first Hugging Face download hit the public rate limit. A later download completed.
