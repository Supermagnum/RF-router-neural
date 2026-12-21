# rf-surrogate

Writable ML / RF cascade workspace for the SDR-repeater target board.

Full project documentation (hard rules, training boards, layout, setup, cascade, and target routing) lives in the [repository root README](../README.md).

## v22 final gates

Direct dB gates use shuffled GroupKFold by board and a board bootstrap for spread. Complex dS11 is excluded from the gates and the FLAT check. Rows with |S11| > 1 are kept and flagged as mesh artefacts.

Known weak spots on the 5285-sample final set: dS11_870 MAE 0.0375 is under the gate 0.0464, but MAE plus bootstrap std 0.0482 is above the gate. dS21_1296 MAE 0.2238 is under the gate 0.2534, but MAE plus bootstrap std 0.2662 is above the gate. The other six targets pass both the point gate and MAE plus std.
