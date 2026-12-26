# End-to-end example: one real KiCad board

This walkthrough uses the open `do1xx/sawfilter-mini-open` SAW filter board. The board is small: two u.FL connectors and one 869 MHz SAW filter. The committed chain file is `rf-surrogate/reference/chains/do1xx__sawfilter-mini-open_saw.json`. The finished KiCad PCB is `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb`, taken from `do1xx/sawfilter-mini-open` at commit `8039068b460ef73f2b3181bd5ba4d0b6783d90a8`. That board is licensed CC-BY-NC-SA-4.0. Other clones under `rf-surrogate/refs/` stay local and uncommitted.

The example keeps these KiCad boards:

- before routing: `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.before-routing.kicad_pcb`. This board keeps the placed and rotated components and the copper pour. RF traces and vias are removed.
- finished test board: `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb`. This board has copper pour, RF traces, placement, and rotation.
- after generated routing, source placing: `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_anchor_0__0bd09463/board.kicad_pcb`
- after generated routing, changed placing, rotation, and RF copper: `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_wide_0__001875d4/board.kicad_pcb`

Generation reads the finished source PCB, strips the original toplevel traces, then writes a new `board.kicad_pcb` with the sample RF copper, placed components, and restored copper pour. The saved sample board is the after-routing file for that sample.

The surrogate is trained on layout degrees of freedom taken from boards like this one:

- component placing
- component rotation
- copper pour
- routing of RF copper

Each completed sample stores those layouts, an openEMS label for the RF copper, and features computed from the placed parts and routed copper. The current gated S-parameter models in `rf-surrogate/models/v22_comp_fixed` read RF-copper geometry plus placing-move summaries. Layout inference uses the separate trained model in `rf-surrogate/models/v22_layout`.

Run the walkthrough from the repository root:

```bash
rf-surrogate/.venv/bin/python examples/kicad-board/walkthrough.py
```

The script reads existing files only. It does not generate samples or run openEMS.

## 1. Start from the test board

Before routing is `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.before-routing.kicad_pcb`. That file keeps the board outline, the three placed and rotated components, and the two GND copper pours. It has no RF traces and no vias.

The finished test board is `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb`. It has the original copper pour, RF traces, vias, and placed components. The chain file records that original RF path:

| Ref | Value | x mm | y mm | rotation deg |
|---|---|---:|---:|---:|
| J8 | U.FL-R-SMT-1(80) | 95.3 | 100.0 | 0 |
| X4 | SAW 869 MHz 3030 | 100.0 | 100.0 | 180 |
| J7 | U.FL-R-SMT-1(80) | 104.7 | 100.0 | 180 |

The finished board copper has 2 RF segments, 40 vias, and a 4.260 mm routed length. Generation reads that chain and finished PCB, then writes a new sample under `rf-surrogate/samples/`, including the routed `board.kicad_pcb`.

## 2. Generate placing, rotation, and RF copper variants

The family anchor keeps the source placing and rotation, and writes a synthetic through-path:

- sample `do1xx_sawfilter-mini-open__saw__v21_anchor_0__0bd09463`
- routed board `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_anchor_0__0bd09463/board.kicad_pcb`
- `moves_mm_deg` is empty
- RF copper is one 20.000 mm through segment from (90.000, 100.000) to (110.000, 100.000), width 0.300 mm, plus 4 ground vias

A wide sample changes all three training inputs:

- sample `do1xx_sawfilter-mini-open__saw__v21_wide_0__001875d4`
- routed board `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_wide_0__001875d4/board.kicad_pcb`

| Ref | dx mm | dy mm | drot deg | placed x mm | placed y mm | placed rotation deg |
|---|---:|---:|---:|---:|---:|---:|
| J8 | 3.496 | 2.864 | 270 | 98.796 | 102.864 | 0.0 |
| X4 | -3.061 | 4.841 | 270 | 96.939 | 104.841 | 450.0 |
| J7 | 7.885 | -1.093 | 90 | 112.585 | 98.907 | 270.0 |

The same sample shortens the RF copper to 17.755 mm, from (93.896, 102.204) to (111.651, 102.204), width 0.300 mm, with 4 ground vias.

`placement.json` stores the moves, placed coordinates, and rotations. `routes.json` stores the RF copper used for the simulation. Recovered rotations come from the sample KiCad file after generation. On this wide sample, X4 and J7 show the applied rotation, and J8 is stored at 0.0 deg. The completed samples in the current training tree were labeled from `routes.json` traces.

To generate a new pair from this board, after the source clone is present:

```bash
cd rf-surrogate
.venv/bin/python - <<'PY'
from pathlib import Path
import sys
sys.path[:0] = ["gen", "tools"]
from generate_v2 import generate_v2_from_chain
root = Path(".").resolve()
generate_v2_from_chain(
    root / "reference/chains/do1xx__sawfilter-mini-open_saw.json",
    root / "refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb",
    n_good=2,
    n_bad=0,
    seed=22,
)
PY
```

That command writes new sample folders. It does not change the source clone.

## 3. Label the RF copper

`tools/label_campaign_v22.py` simulates the sample RF copper with openEMS and writes `labels_openems_embed_v22.json`. The two samples above already have cascade-passing labels:

| Sample | 435 MHz S21 dB | 435 MHz S11 dB | 870 MHz S21 dB | 870 MHz S11 dB |
|---|---:|---:|---:|---:|
| anchor `0bd09463` | -2.845 | -4.485 | -56.975 | -0.856 |
| wide `001875d4` | -2.830 | -4.515 | -56.695 | -0.923 |

Training targets are family-anchor deltas. For the wide sample those labels are:

| Target | Label dB |
|---|---:|
| dS21_435 | 0.0155 |
| dS11_435 | -0.0306 |
| dS21_870 | 0.2800 |
| dS11_870 | -0.0668 |

The anchor deltas are 0 by definition.

## 4. Determine layout with the trained layout model

Neural layout inference is `rf-surrogate/tools/infer_layout_v22.py`, function `infer_layout()`. It loads `rf-surrogate/models/v22_layout` and writes:

- `copper_pour`
- `rf_copper_paths`
- `component_placement`
- `component_rotation`

Inputs are the do1xx component identities, the board outline, band `UHF`, and the trained layout model. Stored `x_mm`, `y_mm`, and `rotation_deg` are not inputs.

```bash
rf-surrogate/.venv/bin/python rf-surrogate/tools/infer_layout_v22.py --do1xx
```

## 5. Score the layout with the trained S-parameter model

`features.json` stores RF-copper geometry from `routes.json` and component features from the placed parts, rotations, and moves. The gated `v22_comp_fixed` LightGBM models predict the same deltas from those layout features. Those models do not emit copper pour, RF paths, placement, or rotation.

On this wide sample the stored model predictions are:

| Target | Label dB | Prediction dB |
|---|---:|---:|
| dS21_435 | 0.0155 | 0.0061 |
| dS11_435 | -0.0306 | -0.0160 |
| dS21_870 | 0.2800 | 0.2152 |
| dS11_870 | -0.0668 | -0.0520 |

That is the end-to-end path: real KiCad board, generated placing and rotation, generated RF copper and pour, electromagnetic label, trained layout inference, trained S-parameter score.
