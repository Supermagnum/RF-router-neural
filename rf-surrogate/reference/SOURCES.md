# Training / reference sources

Hard rule: every GitHub repository is **read-only**. Working copies live under `/home/haaken/RF-router-neural/rf-surrogate/refs/` (existing clones) and `/home/haaken/RF-router-neural/rf-surrogate/reference/`. Never write into the upstream checkouts outside this tree.

**Target (excluded from all training / validation / feature normalization):**
- Source: `https://github.com/Supermagnum/SDR-repeater` @ `7e73d47a0e906053dcf023620c1f70af79cab9db` (`main`)
- File: `PCB/sdr-repeater/sdr-repeater.kicad_pcb` → copied to `/home/haaken/RF-router-neural/rf-surrogate/target/sdr-repeater.kicad_pcb`
- Entire folder `PCB/sdr-repeater/` is **excluded** from training.

**SDR-repeater other folders:** `PCB/analysis`, `PCB/SDR-lib`, `docs`, `sim`, etc. are **not** separate board designs suitable as placement/routing examples. None included as training boards. Cascade / S3P under analysis may be used only to **evaluate** target outputs.

## Inventory

| # | URL | Pin (tag/commit) | License | KiCad | RF chains / bands | Status |
|---|-----|------------------|---------|-------|-------------------|--------|
| 1 | https://github.com/M17-Project/LinHT-hw | **revD** (`11c6d9c` / tag `revD`) | Other (project) | modern | UHF handheld FE: PA, LPF, T/R, transceiver | **usable** (placement; copper sparse/unrouted in tree) |
| 2 | https://github.com/countclankula/trx_2m_revA | `501bcd5` | NOASSERTION | modern | VHF 2 m TX/RX: LNA, PA, LPF, BPF, T/R | **usable** (placement) |
| 3 | https://github.com/uzzambutt/NorthernStudios-Low-Noise-Amplifier | `dfc159d` | MIT | modern | VHF/UHF LNA | **usable** (placement) |
| 4 | https://github.com/simonyiszk/70cm_preamp | `4f4bbc9` | NOASSERTION | 20221018 | UHF 70 cm LNA | **usable** (routed) |
| 5 | https://github.com/mangobanaani/cirradio | `882a65a` | MIT | modern | UHF LoRa/cirradio FE: LNA/PA/LPF/BPF/T/R | **usable** (routed) |
| 6 | https://github.com/mlab-modules/RFSWITCH01 | `d659af9` | GPL-3.0 | modern | UHF RF switch / FE | **usable** (routed) |
| 7 | https://github.com/zeroerrata/wideband-lna-433 | `acbcf42` | CERN-OHL-P-2.0 | modern | UHF 433 LNA + SAW | **usable** (placement) |
| 8 | https://github.com/do1xx/sawfilter-mini-open | `8039068` | Other | modern | UHF SAW filter module | **usable** (small) |
| 9 | https://github.com/Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | `9214134` | MIT | modern | VHF 2 m LNA/BPF | **usable** (placement) |
| 10 | https://github.com/WA1CYB/SDR_Gen2 | `a425e88` | MIT | modern | VHF SDR / LPF | **usable** (placement) |
| 11 | https://github.com/rigplane/rig-iq | `4e246ca` | CERN-OHL-S-2.0 | modern | VHF+UHF: LNA, PA, LPF, T/R, DSA | **usable** (lite/rev07; train-local for sim helpers) |
| 12 | https://github.com/meshsat/meshsat-fieldkit | `cacc42e` | CERN-OHL-S-2.0 | modern | VHF+UHF fieldkit; use `pcb-e2-rfjunction` | **usable** (select RF boards only) |
| 13 | https://github.com/explosion33/ArmLabRadio_PCB | `d807e69` | NOASSERTION | modern | VHF+UHF beacon / CC1200 | **train-local only** (limited FE) |
| 14 | https://github.com/Isno-Open/OpenSuperRF | `e6fabaf` | CERN-OHL-S-2.0 | modern | UHF LNA-ish / ESP | **train-local only** |
| 15 | https://github.com/G4MEOVER18/g4meover-one-x | `32adb17` | Apache-2.0 | — | UHF LMS / HyperRF docs | **skip** (0 `.kicad_pcb` in tree) |
| 16 | https://github.com/simi1505/60W-2m-FM-TRX-OE3SDE | `871658d` | NOASSERTION | — | VHF PA | **skip** (0 `.kicad_pcb`) |
| 17 | https://github.com/wa1hco/Synthesizer-VHF | `380538b` | GPL-3.0 | modern | VHF synth (not full FE) | **train-local only** |
| 18 | https://github.com/maelh/radio-frequency-prototype-boards | `9814f4f` | BSD-3-Clause | modern | proto / PA fixtures | **usable** (go-ahead 8) |
| 19 | https://github.com/tejeez/rf-frontends | `52110dc` | MIT | modern | 70 cm 2 W PA (+ lc_bpf / wififem) | **usable** (go-ahead 8 clone) |
| 20 | https://github.com/oresat/oresat-c3-rf | `3a1ecd1` | MIT | modern | CubeSat UHF PA (GRF5504) | **usable** (go-ahead 8 clone) |
| 21 | https://github.com/Isno-Open/OpenSuperRF | `e6fabaf` | CERN-OHL-S-2.0 | modern | UHF LNA-ish / ESP | **usable** (go-ahead 8) |
| 22 | https://github.com/wa1hco/Synthesizer-VHF | `380538b` | GPL-3.0 | modern | VHF synth RF layout | **usable** (go-ahead 8) |
| — | https://github.com/Supermagnum/SDR-repeater `PCB/sdr-repeater/` | `7e73d47` | (project) | 20260206 | VHF+UHF repeater FE | **skip / TARGET ONLY** |

## Go-ahead 8 proposed-board triage (2026-12-17)

Cloned into `refs/` (local reference clones only; trees treated read-only after clone):

| URL | Commit | License | Status |
|-----|--------|---------|--------|
| https://github.com/Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32 | `9214134` | MIT | already present |
| https://github.com/WA1CYB/SDR_Gen2 | `a425e88` | MIT | already present |
| https://github.com/rigplane/rig-iq | `4e246ca` | CERN-OHL-S-2.0 | already present |
| https://github.com/meshsat/meshsat-fieldkit | `cacc42e` | CERN-OHL-S-2.0 | already present |
| https://github.com/Isno-Open/OpenSuperRF | `e6fabaf` | CERN-OHL-S-2.0 | already present |
| https://github.com/wa1hco/Synthesizer-VHF | `380538b` | GPL-3.0 | already present |
| https://github.com/maelh/radio-frequency-prototype-boards | `9814f4f` | BSD-3-Clause | already present |
| https://github.com/tejeez/rf-frontends | `52110dcc7408860b178144ec784d00d9126a86ad` | MIT | **cloned** |
| https://github.com/oresat/oresat-c3-rf | `3a1ecd15e804f3c6afe599bb87cb32ea45818f61` | MIT | **cloned** |
| https://github.com/RPDevs-Builds/rf-board-tv | `5456c42a4b9e0956a7bc6ec26d9155f06f8f87ca` | GPL-3.0 | cloned but **skip** — 0 `.kicad_pcb` in tree |

### Skipped (unclear / no license — not used for derived datasets)

| URL | License | Reason |
|-----|---------|--------|
| https://github.com/countclankula/trx_2m_revA | none / NOASSERTION (`licenseInfo: null`) | unclear — no LICENSE file; not used for go-ahead 8 training gen |
| https://github.com/explosion33/ArmLabRadio_PCB | none / NOASSERTION (`licenseInfo: null`) | unclear — no LICENSE file; not used for go-ahead 8 training gen |

Target `Supermagnum/SDR-repeater` remains **excluded** from training.

**Usable for go-ahead 8 gen (clear license + KiCad PCB): ≥12 repos** (rows 1,3,5–12,18–22 plus prior usable set; rows 2/4/13 skipped or limited by license).

Local clone roots: `/home/haaken/RF-router-neural/rf-surrogate/refs/<owner>__<repo>/` at the pinned commits above.
