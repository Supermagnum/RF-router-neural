# rf-surrogate

Writable ML / RF cascade workspace for the SDR-repeater target board.

Full project documentation (hard rules, training boards, layout, setup, cascade, and target routing) lives in the [repository root README](../README.md).

The surrogate is trained on component placing, component rotation, copper pour, and routing of RF copper. A worked example on the real do1xx SAW filter KiCad board is in [`examples/kicad-board/README.md`](../examples/kicad-board/README.md).

## Neural layout inference

The trained layout model is in `models/v22_layout`. Inference lives in `tools/infer_layout_v22.py`, function `infer_layout()`. Inputs are component identities, the board outline, an optional band, and that model directory. The function writes four outputs: `copper_pour`, `rf_copper_paths`, `component_placement`, and `component_rotation`. The gated models in `models/v22_comp_fixed` still predict S-parameter deltas only. Training for the layout model is `tools/train_layout_v22.py`.

## Sample generator records

`gen/generate.py`, `gen/generate_v2.py`, and `gen/generate_v22.py` write new samples under `samples/` only. Each newly generated sample stores:

- copper traces in `routes.json` (`segments` and `traces`)
- copper zones in `routes.json` (`zones`), restored from the source board when the generator still strips traces for the synthetic RF path
- placed components in `placement.json`, including board place, orientation, value, and kind

`gen/generate_v22.py` writes synthetic topology parts and a ground zone because those samples have no source PCB. Completed samples already in the training tree keep their original labels and Touchstone files. Older completed samples were labeled from stripped copper, so they do not gain simulated zones without a new simulation.

## v22 final gates

Direct dB gates use shuffled GroupKFold by board and a board bootstrap for spread. Complex dS11 is excluded from the gates and the FLAT check. Rows with |S11| > 1 are kept and flagged as mesh artefacts.

Known weak spots on the 5285-sample final set: dS11_870 MAE 0.0375 is under the gate 0.0464, but MAE plus bootstrap std 0.0482 is above the gate. dS21_1296 MAE 0.2238 is under the gate 0.2534, but MAE plus bootstrap std 0.2662 is above the gate. The other six targets pass both the point gate and MAE plus std.

## Known limitations

1296 MHz is the weakest band. Only boards that cover 1296 MHz contribute rows (3475 of 5269 scored rows), and few source boards are L-band. dS21_1296 has an average error under its gate, but the board-to-board spread is large, so the score is less reliable on a new board. LightGBM dS21_1296 MAE is 0.2238, gate 0.2534, bootstrap std 0.0424. The MLP dS21_1296 MAE is 0.2344, gate 0.2534, bootstrap std 0.0362.

dS11_870 sits close to its gate, with a noise-level margin. LightGBM MAE is 0.0375, gate 0.0464, bootstrap std 0.0107. The MLP MAE is 0.0455, gate 0.0464, bootstrap std 0.0100.

Rows with |S11| > 1 are mesh artefacts. They are flagged and kept.

Suggested fix: add more L-band source boards covering 1.2-1.3 GHz.
