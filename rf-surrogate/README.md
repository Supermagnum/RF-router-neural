# rf-surrogate

Writable ML / RF cascade workspace for the SDR-repeater target board.

Full project documentation (hard rules, training boards, layout, setup, cascade, and target routing) lives in the [repository root README](../README.md).

The surrogate is trained on component placing, component rotation, copper pour, and routing of RF copper. A worked example on the real do1xx SAW filter KiCad board is in [`examples/kicad-board/README.md`](../examples/kicad-board/README.md).

## Measured RF-chain inputs

Current S-parameter models live in `models/v23_measured`. Their inputs are measured from board copper by `tools/measure_rf_chain.py`. Definitions are in [`MEASURING.md`](MEASURING.md). The measuring tool reads only the KiCad board, the start pad, and the end pad. It does not read `features.json`, `placement.json`, generator recipes, or stored S-parameters.

```bash
python3 tools/measure_rf_chain.py --self-test
python3 tools/measure_rf_chain.py \
  refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb \
  --start J8.1 --end J7.1
```

`tools/check_label_geometry_v23.py` checked that stored openEMS labels match board copper and `routes.json`. The check set of 100 samples had 0 failures. The full labeled set of 5285 samples had 0 failures. The label check passed.

`tools/measure_samples_v23.py` measured 2405 of 5285 labeled samples. Gen-v2.2 samples could not be measured, because those boards have no pads. Training is `tools/train_v23_measured.py`. Delivery is `tools/deliver_v23_measured.py` into `/home/haaken/rf-neural-1357-work/v23_measured/`, outside this repository.

Hold-out boards `cfbird/ULNA-Lband-2S` and `alicjamusial/LNA` were kept out of training and scored once at the end. SDR-repeater stayed out of training and validation. Existing v22 models, samples, and labels were left unchanged.

## Neural layout inference

The trained layout model is in `models/v22_layout`. Inference lives in `tools/infer_layout_v22.py`, function `infer_layout()`. Inputs are component identities, the board outline, an optional band, and that model directory. The function writes four outputs: `copper_pour`, `rf_copper_paths`, `component_placement`, and `component_rotation`. Training for the layout model is `tools/train_layout_v22.py`.

The earlier gated S-parameter models in `models/v22_comp_fixed` still predict S-parameter deltas from generator `features.json` inputs. Those files were left unchanged. They are not the current measured-input models.

## Sample generator records

`gen/generate.py`, `gen/generate_v2.py`, and `gen/generate_v22.py` write new samples under `samples/` only. Each newly generated sample stores:

- copper traces in `routes.json` (`segments` and `traces`)
- copper zones in `routes.json` (`zones`), restored from the source board when the generator still strips traces for the synthetic RF path
- placed components in `placement.json`, including board place, orientation, value, and kind

`gen/generate_v22.py` writes synthetic topology parts and a ground zone because those samples have no source PCB. Completed samples already in the training tree keep their original labels and Touchstone files. Older completed samples were labeled from stripped copper, so they do not gain simulated zones without a new simulation.

Gen-v2.2 sample boards contain copper and vias but no footprints or pads, so `measure_rf_chain.py` cannot measure them.

## v23 measured gates

The pass rule is applied to GroupKFold scores on source boards not used to fit that fold. A target passes when model error is lower than always answering no change, lower than the linear model, pairwise accuracy is at least 65 percent, and the 95 percent interval lower end is above 50 percent.

On 2268 measured training rows, seven targets passed: `dS21_145`, `dS21_435`, `dS11_435`, `dS21_870`, `dS11_870`, `dS21_1296`, and `dS11_1296`. `dS11_145` failed the no-change rule: unseen-board MAE was 0.0105, while always answering no change had MAE 0.0094.

Hold-out boards contributed 128 rows. No gen-v2.2 score is available.

## v22 final gates

Direct dB gates use shuffled GroupKFold by board and a board bootstrap for spread. Complex dS11 is excluded from the gates and the FLAT check. Rows with |S11| > 1 are kept and flagged as mesh artefacts.

Known weak spots on the 5285-sample final set: dS11_870 MAE 0.0375 is under the gate 0.0464, but MAE plus bootstrap std 0.0482 is above the gate. dS21_1296 MAE 0.2238 is under the gate 0.2534, but MAE plus bootstrap std 0.2662 is above the gate. The other six targets pass both the point gate and MAE plus std.

## Known limitations

For v23_measured, `dS11_145` failed the no-change rule. Measured training covers 2405 of 5285 labeled samples. Gen-v2.2 samples could not be measured, because those boards have no pads.

The v22 notes below describe the earlier generator-feature models. 1296 MHz is the weakest band. Only boards that cover 1296 MHz contribute rows (3475 of 5269 scored rows), and few source boards are L-band. dS21_1296 has an average error under its gate, but the board-to-board spread is large, so the score is less reliable on a new board. LightGBM dS21_1296 MAE is 0.2238, gate 0.2534, bootstrap std 0.0424. The MLP dS21_1296 MAE is 0.2344, gate 0.2534, bootstrap std 0.0362.

dS11_870 sits close to its gate, with a noise-level margin. LightGBM MAE is 0.0375, gate 0.0464, bootstrap std 0.0107. The MLP MAE is 0.0455, gate 0.0464, bootstrap std 0.0100.

Rows with |S11| > 1 are mesh artefacts. They are flagged and kept.

Suggested fix: add more L-band source boards covering 1.2-1.3 GHz.
