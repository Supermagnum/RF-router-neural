# Route / RF re-place: target only

**ONLY** the SDR-repeater target board may be routed or RF-re-placed.

| Action | Path |
|--------|------|
| Input (only) | `target/sdr-repeater.kicad_pcb` |
| Output (only) | `target/out/` |

## Hard rule: example boards stay untouched

- Example boards under `refs/` and **all non-target originals** MUST remain untouched.
- Do **not** route, RF-re-place, edit, checkout, restore, or overwrite any board outside the target.
- Generated training derivatives may live under `samples/` only; never write back into `refs/` or other upstream clones.
- The **only** board that may be routed is `target/sdr-repeater.kicad_pcb` → results under `target/out/`.

## Rules

1. Route / RF-re-place **only** `target/sdr-repeater.kicad_pcb` → write results under `target/out/`.
2. Leave **all other boards alone** (training samples inputs from refs, reference material, refs clones, etc.).
3. Originals under `refs/` must **never** be modified. Treat every `refs/*` working tree as read-only.
4. If a clean board file is needed, extract via `git show <commit>:path` into a **new** path under `rf-surrogate/` (e.g. `reference/clean_boards/`). Never `git checkout` / `git restore` into `refs/`.
5. Upstream GitHub clones (`/home/haaken/SDR-repeater`, `rf-surrogate/refs/*`) are read-only: no edits, commits, pushes, or writes into their working trees.
6. Run DRC / open boards **only** on copies under `rf-surrogate/` (e.g. `target/out/`, `samples/`); never open or DRC boards inside `refs/`.
