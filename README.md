# rf-surrogate

Writable ML / RF cascade workspace for the SDR-repeater target board. This tree builds a placement/routing surrogate from open example boards, cascades vendor S-parameters for the target RF front-end, and routes **only** the local copy under `rf-surrogate/target/`.

The surrogate is trained on component placing, component rotation, copper pour, and routing of RF copper. Training samples start from open KiCad boards, then vary those layout degrees of freedom. Electromagnetic labels come from simulating the resulting RF copper. Neural layout records in `features.json` and `data/train.parquet` store per-part `x_mm`/`y_mm`, `rotation_deg`, recovered pour zones, and routed segments, traces, and vias.

Current S-parameter models in `rf-surrogate/models/v23_measured` use measured RF-chain inputs from board copper. Those inputs come from `rf-surrogate/tools/measure_rf_chain.py`. Definitions are in `rf-surrogate/MEASURING.md`. The measuring tool reads the KiCad board, the start pad, and the end pad. Generator `features.json` is not an input to v23_measured.

## Table of contents


- [What the model is trained on](#what-the-model-is-trained-on)
- [Measured RF-chain inputs](#measured-rf-chain-inputs)
- [Neural layout inference](#neural-layout-inference)
- [End-to-end KiCad board example](#end-to-end-kicad-board-example)
- [Training / example boards](#training--example-boards)
- [Layout](#layout)
- [Setup (`.venv`)](#setup-venv)
- [Current data status](#current-data-status)
- [Cascade](#cascade)
- [Target routing](#target-routing)
- [v23 measured gates](#v23-measured-gates)
- [v22 final gates](#v22-final-gates)
- [Known limitations](#known-limitations)
- [What is not in this repo](#what-is-not-in-this-repo)


## What the model is trained on

Each training sample is a layout variant of a source KiCad board, or of a synthetic gen-v2.2 topology. Generation changes:

- **component placing**: `placement.json` `moves_mm_deg` stores `dx` and `dy` in millimetres, and recovered placed coordinates `x_mm`, `y_mm`
- **component rotation**: `moves_mm_deg` stores `drot` in degrees, and recovered parts store `rotation_deg`
- **routing of RF copper**: `routes.json` stores the traces, segments, vias, and copper used for the simulation
- **copper pour**: recovered pour zones are stored in `features.json` `copper_pour` and in parquet `layout_copper_pour`

Labels are openEMS S-parameters of that RF copper, embedded with ideal parts. S-parameter labels are targets, not model inputs.

Current S-parameter models live in `rf-surrogate/models/v23_measured`. They predict family-anchor deltas such as `dS21_435` from measured copper on the sample board and on the family reference board, plus the difference of those two measured vectors. Training used 2268 measured rows. Hold-out boards `cfbird/ULNA-Lband-2S` and `alicjamusial/LNA` were kept out of training and scored once at the end. SDR-repeater stayed out of training and validation.

The earlier gated models in `rf-surrogate/models/v22_comp_fixed` still exist and were left unchanged. Their inputs are generator RF-copper geometry features plus placing-move summaries (`comp_moves_n_log1p`, `comp_move_disp_log1p`) and missingness flags. Stored `features.json` records also include rotation summaries such as `comp_rot_abs_mean` and `comp_rot_nonzero_frac`. Those models keep the 47-input vector and predict S-parameter deltas only. They are not the current measured-input models.

## Measured RF-chain inputs

`rf-surrogate/tools/measure_rf_chain.py` measures path length, chain copper length, bends, stub length, return vias, ground gap, width, characteristic impedance, start-end distance, signal vias, and whether the start-to-end copper path is connected. Missing values stay missing. Definitions are in `rf-surrogate/MEASURING.md`.

```bash
python3 rf-surrogate/tools/measure_rf_chain.py --self-test
python3 rf-surrogate/tools/measure_rf_chain.py \
  rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb \
  --start J8.1 --end J7.1
```

The measuring tool requires KiCad `pcbnew`. It does not read `features.json`, `placement.json`, generator recipes, or stored S-parameters.

Before training, `rf-surrogate/tools/check_label_geometry_v23.py` checked that stored openEMS labels match board copper and `routes.json`. The check set of 100 samples had 0 failures. The full labeled set of 5285 samples had 0 failures. The pass rule was a fail rate of at most 5 percent. The label check passed.

`rf-surrogate/tools/measure_samples_v23.py` then measured labeled samples. Of 5285 labeled samples, 2405 were measured. The other 2880 could not be measured:

- 2081 boards have no pads. Gen-v2.2 boards, and some stripped real-board samples, contain copper and vias but no footprints or pads. No gen-v2.2 sample could be measured, because those boards have no pads.
- 703 remaining tracks sit only on power or ground nets.
- 96 boards had pads, but the walked chain nets had no tracks.

Training is `rf-surrogate/tools/train_v23_measured.py`. Delivery of the trained files, report, and test vectors is `rf-surrogate/tools/deliver_v23_measured.py`. The delivery directory is `/home/haaken/rf-neural-1357-work/v23_measured/`. That directory is outside this repository.

## Neural layout inference

Layout inference is a separate trained model in `rf-surrogate/models/v22_layout`. The inference file is `rf-surrogate/tools/infer_layout_v22.py`. The function is `infer_layout()`.

Inputs to `infer_layout()`:

- component identities: `reference`, `footprint`, `kind`, `value`, `rf_path`, `side`
- board outline `(xmin, ymin, xmax, ymax)` in millimetres
- optional band string such as `UHF`
- the trained model directory `models/v22_layout`

`infer_layout()` loads the trained LightGBM files and writes these four outputs:

- `copper_pour`
- `rf_copper_paths`
- `component_placement`
- `component_rotation`

Stored placement coordinates and rotations are not used as inputs. The S-parameter scorer and the rule placer in `rf-surrogate/train/placer.py` do not produce these four layout outputs.

```bash
rf-surrogate/.venv/bin/python rf-surrogate/tools/infer_layout_v22.py --do1xx --out rf-surrogate/out/v22_layout/do1xx_infer_layout.json
```

Training for this layout model is `rf-surrogate/tools/train_layout_v22.py`. It reads the neural layout records and writes `models/v22_layout`.

## End-to-end KiCad board example

A complete walkthrough on the real `do1xx/sawfilter-mini-open` SAW filter board is in [`examples/kicad-board/README.md`](examples/kicad-board/README.md). It follows that board from source placing, rotation, copper pour, and RF copper, through a generated wide sample, to an openEMS label, a layout-model inference, and a trained S-parameter prediction. Before routing is the unrouted board with placed and rotated components and copper pour, and with RF traces and vias removed: `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.before-routing.kicad_pcb`. The finished test board has copper pour, RF traces, placement, and rotation: `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb`. The generated walkthrough boards after routing are `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_anchor_0__0bd09463/board.kicad_pcb` and `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_wide_0__001875d4/board.kicad_pcb`.

```bash
rf-surrogate/.venv/bin/python examples/kicad-board/walkthrough.py
```


## Training / example boards

Full inventory, pins, and licenses live in [`rf-surrogate/reference/SOURCES.md`](rf-surrogate/reference/SOURCES.md) (source of truth). Summary:

- **Clones** of example GitHub repos live under `rf-surrogate/refs/` (read-only). Do not modify them in place; generate samples into `rf-surrogate/samples/` instead.
- **Target only:** `PCB/sdr-repeater/` from [SDR-repeater](https://github.com/Supermagnum/SDR-repeater) @ `7e73d47` is copied to `rf-surrogate/target/` for inference / routing. It is **excluded** from training and validation.
- **Primary usable sources** (placement or routed RF front-ends; see SOURCES for status notes):

| Repo | Pin / tag | License | Bands / RF role | Status |
|------|-----------|---------|-----------------|--------|
| [M17-Project/LinHT-hw](https://github.com/M17-Project/LinHT-hw) | **revD** (`11c6d9c`) | Other (project) | UHF handheld FE (PA, LPF, T/R) | usable (placement; copper sparse) |
| [countclankula/trx_2m_revA](https://github.com/countclankula/trx_2m_revA) | `501bcd5` | NOASSERTION | VHF 2 m TX/RX | usable (placement) |
| [uzzambutt/NorthernStudios-Low-Noise-Amplifier](https://github.com/uzzambutt/NorthernStudios-Low-Noise-Amplifier) | `dfc159d` | MIT | VHF/UHF LNA | usable (placement) |
| [simonyiszk/70cm_preamp](https://github.com/simonyiszk/70cm_preamp) | `4f4bbc9` | NOASSERTION | UHF 70 cm LNA | usable (routed) |
| [mangobanaani/cirradio](https://github.com/mangobanaani/cirradio) | `882a65a` | MIT | UHF LoRa FE | usable (routed) |
| [mlab-modules/RFSWITCH01](https://github.com/mlab-modules/RFSWITCH01) | `d659af9` | GPL-3.0 | UHF RF switch / FE | usable (routed) |
| [zeroerrata/wideband-lna-433](https://github.com/zeroerrata/wideband-lna-433) | `acbcf42` | CERN-OHL-P-2.0 | UHF 433 LNA + SAW | usable (placement) |
| [do1xx/sawfilter-mini-open](https://github.com/do1xx/sawfilter-mini-open) | `8039068` | Other | UHF SAW filter | usable (small) |
| [Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32](https://github.com/Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32) | `9214134` | MIT | VHF 2 m LNA/BPF | usable (placement) |
| [WA1CYB/SDR_Gen2](https://github.com/WA1CYB/SDR_Gen2) | `a425e88` | MIT | VHF SDR / LPF | usable (placement) |
| [rigplane/rig-iq](https://github.com/rigplane/rig-iq) | `4e246ca` | CERN-OHL-S-2.0 | VHF+UHF FE | usable (lite/rev07) |
| [meshsat/meshsat-fieldkit](https://github.com/meshsat/meshsat-fieldkit) | `cacc42e` | CERN-OHL-S-2.0 | VHF+UHF (`pcb-e2-rfjunction`) | usable (select RF boards) |

Additional repos marked **train-local only** or **skip** in `rf-surrogate/reference/SOURCES.md` are not primary training boards. Local clone path pattern: `rf-surrogate/refs/<owner>__<repo>/` at the pinned commits above.

## Layout

| Path | Role |
|------|------|
| `rf-surrogate/target/` | Local SDR-repeater board + chain metadata (`SOURCE_COMMIT.txt`). Route I/O only here. |
| `rf-surrogate/target/out/` | RF-re-place and autoroute outputs for the target. |
| `rf-surrogate/reference/` | `SOURCES.md`, extracted RF chains (`chains/`). No upstream checkouts. |
| `rf-surrogate/refs/` | Local read-only clones of example repos. The do1xx SAW finished test board and the before-routing board with placement and copper pour are committed; other clones are cloned separately. |
| `rf-surrogate/samples/` | Generated placement variants + proxy labels / features for training. The two walkthrough sample boards after routing are kept with the example. |
| `rf-surrogate/index.parquet` | Sample index for the surrogate. |
| `rf-surrogate/train/` | LightGBM surrogate (`surrogate_lgbm.py`) and placer proposals (`placer.py`). Layout inference is `rf-surrogate/tools/infer_layout_v22.py`. |
| `rf-surrogate/models/v22_layout/` | Trained layout model that determines copper pour, RF copper paths, component placement, and component rotation. |
| `rf-surrogate/models/v23_measured/` | Current S-parameter models trained on measured RF-chain inputs. |
| `rf-surrogate/models/v22_comp_fixed/` | Earlier S-parameter models trained on generator `features.json` inputs. Left unchanged. |
| `rf-surrogate/MEASURING.md` | Definitions for measured RF-chain inputs. |
| `rf-surrogate/train/out/` | Fitted models and reports. |
| `rf-surrogate/models/` | Vendor Touchstone S-parameter assets (project data). |
| `rf-surrogate/models.py` / `rf-surrogate/cascade.py` | Load S-params and cascade TX/RX paths. |
| `rf-surrogate/gen/` | Sample generation from reference chains. New samples write RF copper traces, copper zones, and placed component value, rotation, and placing. |
| `examples/kicad-board/` | End-to-end walkthrough on the do1xx SAW filter KiCad board. |
| `rf-surrogate/tools/` | Measuring, feature extractors, proxy labeling, target route wrapper. Current measuring tool is `measure_rf_chain.py`. |
| `rf-surrogate/netlist/` | Exported netlist used by the cascade (not written into SDR-repeater). |
| `rf-surrogate/out/` | Cascade sweep outputs (`cascade_sparams.*`). |

## Setup (`.venv`)

Python 3.12+ recommended. From the repo root:

```bash
cd rf-surrogate
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
```



## Current data status

- **Labels:** pilot samples use **proxy** RF labels from `rf-surrogate/tools/label_proxy.py` (`solver: proxy-cascade-v0`), not full-wave EM.
- **openEMS / CSXCAD:** **not installed** on this host (`ModuleNotFoundError`; no `openEMS` on PATH). Details in `rf-surrogate/tools/openems_status.md`. Replace proxy labels with openEMS when available.
- **Surrogate:** LightGBM models in `rf-surrogate/train/out/` were fit on the proxy-labeled sample index (see `rf-surrogate/train/out/surrogate_report.json`).
- **Target pin:** SDR-repeater @ `7e73d47` (`rf-surrogate/target/SOURCE_COMMIT.txt`). Entire `PCB/sdr-repeater/` tree is **excluded from training**.
- **v23_measured:** stored v2.2 openEMS labels were kept. 2405 of 5285 labeled samples were measured from board copper. Current S-parameter models are `rf-surrogate/models/v23_measured`.

## Cascade

`rf-surrogate/cascade.py` builds TX/RX RF paths from vendor models under `rf-surrogate/models/` (PE42820, PE4312, GRF5604, filters, coupler, etc.) and the exported netlist. Ideal 50 Ohm interconnects; sweep typically 30 MHz–1 GHz. Outputs land in `rf-surrogate/out/`.

## Target routing

```bash
# Prefer rf-surrogate/tools/target_route.py — writes only under rf-surrogate/target/out/
cd rf-surrogate
python tools/target_route.py
```

Never run routers against boards under `rf-surrogate/refs/` or the upstream SDR-repeater checkout.

## v23 measured gates

The pass rule is applied to GroupKFold scores on source boards not used to fit that fold. A target passes when model error is lower than always answering no change, lower than the linear model, pairwise accuracy is at least 65 percent, and the 95 percent interval lower end is above 50 percent.

On 2268 measured training rows, seven targets passed: `dS21_145`, `dS21_435`, `dS11_435`, `dS21_870`, `dS11_870`, `dS21_1296`, and `dS11_1296`. `dS11_145` failed the no-change rule: unseen-board MAE was 0.0105, while always answering no change had MAE 0.0094. Most `dS11_145` deltas are already near zero.

Hold-out boards `cfbird/ULNA-Lband-2S` and `alicjamusial/LNA` contributed 128 rows and were scored once at the end. SDR-repeater stayed out. No gen-v2.2 score is available, because those boards have no pads and could not be measured.

| Target | n | MAE | No-change MAE | Linear MAE | Pair accuracy | Pass |
|---|---:|---:|---:|---:|---:|---|
| dS21_145 | 2268 | 0.0390 | 0.1244 | 0.0748 | 0.846 | yes |
| dS11_145 | 2268 | 0.0105 | 0.0094 | 0.0906 | 0.734 | no |
| dS21_435 | 2268 | 0.0809 | 0.1626 | 0.2847 | 0.793 | yes |
| dS11_435 | 2268 | 0.0912 | 0.2441 | 0.2640 | 0.845 | yes |
| dS21_870 | 2268 | 0.1961 | 0.6643 | 0.5096 | 0.842 | yes |
| dS11_870 | 2268 | 0.0352 | 0.1109 | 0.1059 | 0.834 | yes |
| dS21_1296 | 1379 | 0.2988 | 0.5704 | 6.1505 | 0.808 | yes |
| dS11_1296 | 1379 | 0.0479 | 0.1106 | 0.5747 | 0.885 | yes |

Delivery of the report, models, measuring tool, and 120 test vectors is `/home/haaken/rf-neural-1357-work/v23_measured/`.

## v22 final gates

Direct dB gates use shuffled GroupKFold by board and a board bootstrap for spread. Complex dS11 is excluded from the gates and the FLAT check. Rows with |S11| > 1 are kept and flagged as mesh artefacts.

On the final set of 5285 complete samples, every point MAE is under its gate. Known weak spots: dS11_870 MAE 0.0375 is under the gate 0.0464, but MAE plus bootstrap std 0.0482 is above the gate. dS21_1296 MAE 0.2238 is under the gate 0.2534, but MAE plus bootstrap std 0.2662 is above the gate. See `rf-surrogate/out/v22_final/REPORT.md`.

Dataset: [https://huggingface.co/datasets/Supermag/rf-surrogate-openems](https://huggingface.co/datasets/Supermag/rf-surrogate-openems)

## Known limitations

For v23_measured, `dS11_145` failed the no-change rule. Measured training also covers 2405 of 5285 labeled samples. Gen-v2.2 samples could not be measured, because those boards have no pads.

The v22 notes below describe the earlier generator-feature models. 1296 MHz is the weakest band. Only boards that cover 1296 MHz contribute rows (3475 of 5269 scored rows), and few source boards are L-band. dS21_1296 has an average error under its gate, but the board-to-board spread is large, so the score is less reliable on a new board.

| Model | Target | MAE | Gate | Bootstrap std |
|---|---|---:|---:|---:|
| LightGBM | dS21_1296 | 0.2238 | 0.2534 | 0.0424 |
| MLP | dS21_1296 | 0.2344 | 0.2534 | 0.0362 |
| LightGBM | dS11_1296 | 0.0330 | 0.0476 | 0.0037 |
| MLP | dS11_1296 | 0.0383 | 0.0476 | 0.0032 |

dS11_870 sits close to its gate, with a noise-level margin.

| Model | MAE | Gate | Bootstrap std |
|---|---:|---:|---:|
| LightGBM | 0.0375 | 0.0464 | 0.0107 |
| MLP | 0.0455 | 0.0464 | 0.0100 |

Rows with |S11| > 1 are mesh artefacts. They are flagged and kept.

Suggested fix: add more L-band source boards covering 1.2-1.3 GHz.

## What is not in this repo

- `rf-surrogate/refs/` example clones (multi-GB; see [`rf-surrogate/reference/SOURCES.md`](rf-surrogate/reference/SOURCES.md) for pins), except the committed do1xx SAW finished test board `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb` and the before-routing board `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.before-routing.kicad_pcb`. Before routing keeps placed and rotated components and copper pour, and has no RF traces or vias. The finished test board has copper pour, RF traces, placement, and rotation. The walkthrough boards after routing are kept at `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_anchor_0__0bd09463/board.kicad_pcb` and `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_wide_0__001875d4/board.kicad_pcb`.
- `rf-surrogate/.venv/`, `rf-surrogate/tools/krt-venv/`, `__pycache__/`
- Nested `rf-surrogate/tools/KiCadRoutingTools/` clone
- Autoroute step dumps (`*.autoroute/`)
- Delivery directory `/home/haaken/rf-neural-1357-work/v23_measured/` (outside this repository)
