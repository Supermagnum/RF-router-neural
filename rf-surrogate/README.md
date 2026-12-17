# rf-surrogate

Writable ML / RF cascade workspace for the SDR-repeater target board. This tree builds a placement/routing surrogate from open example boards, cascades vendor S-parameters for the target RF front-end, and routes **only** the local copy under `target/`.

## Hard rules

1. **Writable root is this directory** (`rf-surrogate/`). All generated boards, labels, models, and route outputs belong here.
2. **Read-only upstreams:** do not edit, commit, or push into `/home/haaken/SDR-repeater` or any clone under `refs/`. Treat every `refs/*` working tree as read-only GitHub material.
3. **Target-only routing / RF re-place:** the only board that may be routed or RF-re-placed is `target/sdr-repeater.kicad_pcb`. Results go under `target/out/` only. See `ROUTE_TARGET_ONLY.md`.
4. **SDR-repeater excluded from training:** `PCB/sdr-repeater/` (and the local `target/` copy) is never used as a training or validation sample. Example boards under `refs/` feed `samples/`; the target is inference-only.

## Layout

| Path | Role |
|------|------|
| `target/` | Local SDR-repeater board + chain metadata (`SOURCE_COMMIT.txt`). Route I/O only here. |
| `target/out/` | RF-re-place and autoroute outputs for the target. |
| `reference/` | `SOURCES.md`, extracted RF chains (`chains/`). No upstream checkouts. |
| `refs/` | Local read-only clones of example repos (not committed; clone separately). |
| `samples/` | Generated placement variants + proxy labels / features for training. |
| `index.parquet` | Sample index for the surrogate. |
| `train/` | LightGBM surrogate (`surrogate_lgbm.py`) and placer proposals (`placer.py`). |
| `train/out/` | Fitted models and reports. |
| `models/` | Vendor Touchstone S-parameter assets (project data). |
| `models.py` / `cascade.py` | Load S-params and cascade TX/RX paths. |
| `gen/` | Sample generation from reference chains. |
| `tools/` | Feature extractors, proxy labeling, target route wrapper. |
| `netlist/` | Exported netlist used by the cascade (not written into SDR-repeater). |
| `out/` | Cascade sweep outputs (`cascade_sparams.*`). |

## Setup (`.venv`)

Python 3.12+ recommended. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.lock
```

Optional routing tools: clone [KiCadRoutingTools](https://github.com/drandyhaas/KiCadRoutingTools) into `tools/KiCadRoutingTools` (ignored by git; use a dedicated venv such as `tools/krt-venv` if needed). The wrapper `tools/target_route.py` prefers that interpreter when present.

## Current data status

- **Labels:** pilot samples use **proxy** RF labels from `tools/label_proxy.py` (`solver: proxy-cascade-v0`), not full-wave EM.
- **openEMS / CSXCAD:** **not installed** on this host (`ModuleNotFoundError`; no `openEMS` on PATH). Details in `tools/openems_status.md`. Replace proxy labels with openEMS when available.
- **Surrogate:** LightGBM models in `train/out/` were fit on the proxy-labeled sample index (see `train/out/surrogate_report.json`).
- **Target pin:** SDR-repeater @ `7e73d47` (`target/SOURCE_COMMIT.txt`). Entire `PCB/sdr-repeater/` tree is **excluded from training**.

## Cascade

`cascade.py` builds TX/RX RF paths from vendor models under `models/` (PE42820, PE4312, GRF5604, filters, coupler, etc.) and the exported netlist. Ideal 50 Ohm interconnects; sweep typically 30 MHz–1 GHz. Outputs land in `out/`.

## Target routing

```bash
# Prefer tools/target_route.py — writes only under target/out/
python tools/target_route.py
```

Never run routers against boards under `refs/` or the upstream SDR-repeater checkout.

## What is not in this repo

- `refs/` example clones (multi-GB; see `reference/SOURCES.md` for pins)
- `.venv/`, `tools/krt-venv/`, `__pycache__/`
- Nested `tools/KiCadRoutingTools/` clone
- Autoroute step dumps (`*.autoroute/`)
