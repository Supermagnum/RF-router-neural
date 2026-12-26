#!/usr/bin/env python3
"""Append-only Hugging Face snapshot sync for openems-embed-v2.2 samples.

Copies completed cascade-passing samples into out/hf_stage. Existing staged
samples are never deleted. Source sample trees are read only. Does not stop
or signal a running campaign. Upload is optional and never schedules itself.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
STAGE = ROOT / "out" / "hf_stage"
SOURCES_V2 = ROOT / "data" / "sources_v2.json"
LABEL = "labels_openems_embed_v22.json"
REPO_ID_DEFAULT = "Supermag/rf-surrogate-openems"
DATASET_LICENSE = "CC-BY-NC-SA-4.0"
GRID_HZ = (145e6, 435e6, 870e6, 1270e6, 1296e6, 1305e6)
STABLE_AGE_S = 120

# Licenses that allow redistribution of derived data, possibly with conditions.
REDISTRIBUTABLE = {
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "Apache-2.0",
    "CERN-OHL-P-2.0",
    "CERN-OHL-S-2.0",
    "CERN-OHL-1.2",
    "Solderpad-Hardware-2.1",
    "GPL-2.0",
    "GPL-3.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "CC-BY-NC-SA-4.0",
}
SHARE_ALIKE = {
    "CERN-OHL-S-2.0",
    "CERN-OHL-1.2",
    "GPL-2.0",
    "GPL-3.0",
    "CC-BY-SA-4.0",
    "CC-BY-NC-SA-4.0",
}
NONCOMMERCIAL = {"CC-BY-NC-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-3.0"}

# Verified from local license files / board markings. sources_v2 "Other" is resolved here.
LICENSE_OVERRIDE = {
    "M17-Project/LinHT-hw": "CC-BY-NC-SA-4.0",
    "do1xx/sawfilter-mini-open": "CC-BY-NC-SA-4.0",
    "greatscottgadgets/hackrf": "CERN-OHL-P-2.0",
    "OpenLST/openlst-hw": "CC-BY-SA-4.0",
    "myriadrf/LimeRFE": "Solderpad-Hardware-2.1",
}

OLD_COMMITS = {
    "M17-Project/LinHT-hw": "11c6d9c1c14392dfc9854ceae6dd85fa54b76a76",
    "do1xx/sawfilter-mini-open": "8039068b460ef73f2b3181bd5ba4d0b6783d90a8",
    "mangobanaani/cirradio": "882a65ad151ae9bcb79fcb4cab4bb1878043884b",
    "mlab-modules/RFSWITCH01": "d659af9a62b50849e8b509e342b9698c83d6b951",
    "uzzambutt/NorthernStudios-Low-Noise-Amplifier": "dfc159db158c4284d2d472b58a7f6bc8a721c7ab",
    "zeroerrata/wideband-lna-433": "acbcf42248f4412fbe4d65305cc4c03f4bfff300",
    "Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32": "92141343c5fc1d0c9cb26ccf8c84c6a802bf2473",
    "WA1CYB/SDR_Gen2": "a425e88e5c29648dbf025b4bc6098a5a605b107b",
    "rigplane/rig-iq": "4e246cafcb9eb3651f991681ad71214b99edf6e4",
    "meshsat/meshsat-fieldkit": "cacc42e5df7765a2d8bbdb705d15663ecaa05f81",
    "Isno-Open/OpenSuperRF": "e6fabaf3d074720a5edc5326e0b2185af9b06c13",
    "wa1hco/Synthesizer-VHF": "380538ba41ce2bf94c31dafaedf55aa769c5eafa",
    "maelh/radio-frequency-prototype-boards": "9814f4fe23854bb84d5c0a55540f08d1cc16084b",
    "tejeez/rf-frontends": "52110dcc7408860b178144ec784d00d9126a86ad",
    "oresat/oresat-c3-rf": "3a1ecd15e804f3c6afe599bb87cb32ea45818f61",
}

PATH_RE = re.compile(r"/home/[^\"'\s]+")
USER_RE = re.compile(r"\bhaaken\b", re.I)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def snapshot_date() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def load_hf_token() -> str | None:
    env = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env:
        return env
    cred = Path.home() / ".git-credentials"
    if not cred.exists():
        return None
    for line in cred.read_text().splitlines():
        if "huggingface.co" not in line:
            continue
        parsed = urlparse(line.strip())
        token = unquote(parsed.password or "")
        if token:
            return token
    return None


def sanitize_obj(obj):
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items() if k not in {"source_pcb", "local_path"}}
    if isinstance(obj, list):
        return [sanitize_obj(v) for v in obj]
    if isinstance(obj, str):
        text = PATH_RE.sub("[local-path]", obj)
        return USER_RE.sub("[local-user]", text)
    return obj


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize_obj(obj), indent=2) + "\n")


def source_catalog() -> dict[str, dict]:
    data = json.loads(SOURCES_V2.read_text())
    out: dict[str, dict] = {}
    for row in data.get("current_15") or []:
        repo = row["repo"]
        lic = LICENSE_OVERRIDE.get(repo) or row.get("license") or "unknown"
        out[repo] = {
            "source_board": repo,
            "repo": repo,
            "url": f"https://github.com/{repo}",
            "commit": OLD_COMMITS.get(repo),
            "license": lic,
            "kicad_version": row.get("kicad_version"),
            "band": row.get("band"),
            "attribution": f"{repo}, {lic}, commit {OLD_COMMITS.get(repo)}",
        }
    for row in data.get("accepted") or []:
        repo = row.get("repo") or row.get("id")
        lic = LICENSE_OVERRIDE.get(repo) or row.get("license") or "unknown"
        # One catalog row per repo; boards from the same repo share the license.
        if repo not in out:
            out[repo] = {
                "source_board": repo,
                "repo": repo,
                "url": row.get("url") or f"https://github.com/{repo}",
                "commit": row.get("commit"),
                "license": lic,
                "kicad_version": row.get("kicad_version"),
                "band": row.get("band"),
                "attribution": f"{repo}, {lic}, commit {row.get('commit')}",
                "board_ids": [],
            }
        out[repo].setdefault("board_ids", []).append(row.get("id"))
    out["gen-v2.2"] = {
        "source_board": "gen-v2.2",
        "repo": "gen-v2.2",
        "url": None,
        "commit": None,
        "license": DATASET_LICENSE,
        "kicad_version": "20240108",
        "band": "synthetic",
        "attribution": "Synthetic gen-v2.2 topologies generated for this dataset; not a copy of a source PCB.",
    }
    return out


def sample_repo(sample_dir: Path) -> str:
    place_p = sample_dir / "placement.json"
    if place_p.exists():
        try:
            fam = (json.loads(place_p.read_text()).get("family") or {})
            if fam.get("repo"):
                return str(fam["repo"])
        except Exception:
            pass
    name = sample_dir.name.lower()
    if name.startswith("genv22_") or "__v22_" in name:
        return "gen-v2.2"
    return "unknown"


def excluded_name(sample_id: str, repo: str) -> str | None:
    blob = f"{sample_id} {repo}".lower()
    if "sdr-repeater" in blob or "sdr_repeater" in blob:
        return "target_sdr_repeater"
    if "openht" in blob:
        return "openht_rejected"
    return None


def files_stable(sample_dir: Path, now: float) -> bool:
    newest = 0.0
    for p in sample_dir.rglob("*"):
        if p.is_file():
            newest = max(newest, p.stat().st_mtime)
    return (now - newest) >= STABLE_AGE_S


def required_complete(sample_dir: Path) -> bool:
    need = [
        sample_dir / LABEL,
        sample_dir / "features.json",
        sample_dir / "em_v22" / "chain_embed.s2p.gz",
        sample_dir / "em_v22" / "provenance.json",
        sample_dir / "em_v22" / "stage_seg_left.s2p.gz",
        sample_dir / "em_v22" / "stage_seg_right.s2p.gz",
        sample_dir / "em_v22" / "stage_seg_left_meta.json",
        sample_dir / "em_v22" / "stage_seg_right_meta.json",
    ]
    return all(p.exists() and p.stat().st_size > 0 for p in need)


def copy_sample(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    em_src = src / "em_v22"
    em_dst = dest / "em_v22"
    em_dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(em_src.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".s2p.gz") or p.name.endswith(".sNp.gz") or p.name.endswith("_meta.json") or p.name == "provenance.json":
            if p.suffix == ".json" or p.name.endswith(".json"):
                write_json(em_dst / p.name, json.loads(p.read_text()))
            else:
                shutil.copy2(p, em_dst / p.name)
    for name in (LABEL, "features.json", "meta.json"):
        sp = src / name
        if not sp.exists():
            continue
        if name.endswith(".json"):
            write_json(dest / name, json.loads(sp.read_text()))
        else:
            shutil.copy2(sp, dest / name)
    lab = json.loads((src / LABEL).read_text())
    write_json(
        dest / "geometry_hash.json",
        {
            "sample_id": src.name,
            "geometry_hash": lab.get("geometry_hash") or (lab.get("provenance_full") or {}).get("geometry_hash"),
            "label_version": lab.get("label_version") or "openems-embed-v2.2",
        },
    )


def freq_targets(lab: dict) -> dict:
    rows = ((lab.get("local") or {}).get("freq_stages") or [])
    by_f = {}
    for row in rows:
        if row.get("stage") not in (None, "full_path"):
            continue
        f = row.get("f_Hz")
        if f is None:
            continue
        by_f[int(round(float(f)))] = row
    out = {}
    for f in GRID_HZ:
        key = int(f / 1e6)
        row = by_f.get(int(f))
        for metric in ("S11_dB", "S21_dB", "S11_re", "S11_im", "S21_re", "S21_im"):
            out[f"{metric}_{key}MHz"] = None if row is None else row.get(metric)
    # Fallback for older labels that store only the f0 scalars.
    if out.get("S11_dB_435MHz") is None and lab.get("S11_dB") is not None:
        out["S11_dB_435MHz"] = lab.get("S11_dB")
        out["S21_dB_435MHz"] = lab.get("S21_dB")
        out["S11_re_435MHz"] = lab.get("S11_re")
        out["S11_im_435MHz"] = lab.get("S11_im")
        out["S21_re_435MHz"] = lab.get("S21_re")
        out["S21_im_435MHz"] = lab.get("S21_im")
    return out


def feature_row(sample_id: str, sample_dir: Path, repo: str, catalog: dict, fold: int | None) -> dict:
    lab = json.loads((sample_dir / LABEL).read_text())
    feat = json.loads((sample_dir / "features.json").read_text()) if (sample_dir / "features.json").exists() else {}
    src = catalog.get(repo) or {}
    row = {
        "sample_id": sample_id,
        "source_board": repo,
        "split_group": repo,
        "label_version": lab.get("label_version") or "openems-embed-v2.2",
        "geometry_hash": lab.get("geometry_hash"),
        "generator_version": feat.get("generator_version") or lab.get("generator_version"),
        "band": feat.get("band"),
        "topology": feat.get("topology"),
        "license": src.get("license"),
        "cascade_ok": bool((lab.get("cascade_check") or {}).get("ok")),
        "group_fold": fold,
        "kind": None,
        "topology": feat.get("topology"),
        "S11_dB": lab.get("S11_dB"),
        "S21_dB": lab.get("S21_dB"),
        "S11_re": lab.get("S11_re"),
        "S11_im": lab.get("S11_im"),
        "S21_re": lab.get("S21_re"),
        "S21_im": lab.get("S21_im"),
        "f0_Hz": lab.get("f0_Hz"),
    }
    for k, v in feat.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            row[f"feat_{k}"] = v
    tools = str(ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from layout_neural_records import LAYOUT_OBJECT_KEYS, parquet_layout_fields

    if all(key in feat for key in LAYOUT_OBJECT_KEYS):
        layout = {
            "component_placement": feat.get("component_placement") or [],
            "component_rotation": feat.get("component_rotation") or [],
            "copper_pour": feat.get("copper_pour") or {},
            "rf_copper_paths": feat.get("rf_copper_paths") or {},
            "component_placement_missing": bool(feat.get("component_placement_missing")),
            "component_rotation_missing": bool(feat.get("component_rotation_missing")),
            "copper_pour_missing": bool(feat.get("copper_pour_missing")),
            "rf_copper_paths_missing": bool(feat.get("rf_copper_paths_missing")),
            "n_placed_components": int(feat.get("n_placed_components") or 0),
            "n_rotated_components": int(feat.get("n_rotated_components") or 0),
            "n_copper_pour_zones": int(feat.get("n_copper_pour_zones") or 0),
            "n_rf_segments": int(feat.get("n_rf_segments") or 0),
            "n_rf_traces": int(feat.get("n_rf_traces") or 0),
            "n_rf_vias": int(feat.get("n_rf_vias") or 0),
            "copper_pour_in_simulated_copper": bool(feat.get("copper_pour_in_simulated_copper")),
        }
        row.update(parquet_layout_fields(layout))
    row.update(freq_targets(lab))
    place_p = sample_dir / "placement.json"
    src_place = SAMPLES / sample_id / "placement.json"
    place = {}
    for cand in (place_p, src_place):
        if cand.exists():
            try:
                place = json.loads(cand.read_text())
                break
            except Exception:
                place = {}
    fam = place.get("family") or {}
    repo_name = fam.get("repo") or repo
    if repo_name == "gen-v2.2" or "__v22_" in sample_id:
        row["kind"] = "gen_v22"
    else:
        row["kind"] = "board"
    row["topology"] = (place.get("route_recipe") or {}).get("topology") or fam.get("source_id") or fam.get("chain") or row.get("topology")
    row["band"] = place.get("band") or row.get("band")
    for f in GRID_HZ:
        key = int(f / 1e6)
        s11 = row.get(f"S11_dB_{key}MHz")
        row[f"s11_mesh_artefact_{key}MHz"] = bool(s11 is not None and float(s11) > 0.0)
    row["s11_mesh_artefact"] = any(row.get(f"s11_mesh_artefact_{int(f / 1e6)}MHz") for f in GRID_HZ)
    row["chain"] = fam.get("chain")
    row["family_tag"] = fam.get("tag")
    return row


def add_fixed_features(rows: list[dict]) -> None:
    """Add the design-band and ideal-|S11| columns used by the final models."""
    tools = str(ROOT / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from v22_features import band_key, ideal_s11_table

    ideal = ideal_s11_table()
    for row in rows:
        bk = band_key(row.get("band") or "")
        row["feat_band_covers_145"] = 1.0 if bk in ("VHF", "VHF+UHF") else 0.0
        row["feat_band_covers_870"] = 1.0 if bk in ("UHF", "VHF+UHF") else 0.0
        row["feat_abs_S11_ideal_145"] = float(ideal[bk]["145"])
        row["feat_abs_S11_ideal_870"] = float(ideal[bk]["870"])


def add_direct_deltas(rows: list[dict]) -> None:
    """Direct dB labels are sample dB minus the family-anchor dB."""
    by_fam: dict[tuple, list[dict]] = {}
    for row in rows:
        by_fam.setdefault((row.get("source_board"), row.get("chain")), []).append(row)
    anchors = {}
    for key, fam_rows in by_fam.items():
        anc = next((r for r in fam_rows if "anchor" in str(r.get("family_tag") or "")), None)
        if anc is None:
            anc = sorted(fam_rows, key=lambda r: r["sample_id"])[0]
        anchors[key] = anc
    for row in rows:
        anc = anchors[(row.get("source_board"), row.get("chain"))]
        for f in GRID_HZ:
            key = int(f / 1e6)
            for metric in ("S11_dB", "S21_dB"):
                sample_v = row.get(f"{metric}_{key}MHz")
                anc_v = anc.get(f"{metric}_{key}MHz")
                prefix = "dS11" if metric == "S11_dB" else "dS21"
                if sample_v is None or anc_v is None:
                    row[f"{prefix}_{key}MHz"] = None
                else:
                    row[f"{prefix}_{key}MHz"] = float(sample_v) - float(anc_v)


def assign_folds(groups: list[str], n_splits: int = 5, seed: int = 22) -> dict[str, int]:
    uniq = sorted(set(groups))
    if len(uniq) < 2:
        return {g: 0 for g in uniq}
    n_splits = max(2, min(n_splits, len(uniq)))
    import numpy as np

    order = list(uniq)
    rng = np.random.RandomState(seed)
    rng.shuffle(order)
    return {g: i % n_splits for i, g in enumerate(order)}


def build_readme(n: int, n_fail: int, licenses: list[str], sources: list[dict] | None = None, excluded_boards: list[dict] | None = None) -> str:
    share = sorted({lic for lic in licenses if lic in SHARE_ALIKE})
    nc = sorted({lic for lic in licenses if lic in NONCOMMERCIAL})
    source_lines = []
    for src in sources or []:
        url = src.get("url") or "synthetic, no external repo"
        source_lines.append(f"- `{src.get('repo')}`: {url} ({src.get('license')})")
    excluded_lines = []
    for item in excluded_boards or []:
        excluded_lines.append(f"- `{item.get('repo') or item.get('source_board')}`: {item.get('reason') or item.get('license') or 'excluded'}")
    if not excluded_lines:
        excluded_lines = ["- none"]
    source_block = "\n".join(source_lines) if source_lines else "- see sources.json"
    excluded_block = "\n".join(excluded_lines)
    return f"""---
license: cc-by-nc-sa-4.0
task_categories:
- tabular-regression
language:
- en
pretty_name: RF surrogate openEMS embed v2.2
---

# RF surrogate openEMS embed v2.2

Snapshot date: {snapshot_date()}
Samples in this snapshot: {n}
Cascade failures listed separately: {n_fail}

## Code

The generators, labeling tools, training scripts, and KiCad-board walkthrough live in the GitHub repository:

https://github.com/Supermagnum/RF-router-neural

The current generator, training, layout inference, and documentation work is on branch `layout-model-inference`.

That repository contains:

- sample generators that vary component placing, component rotation, copper pour, and RF copper routing on open KiCad boards
- extracted RF chain JSON for the source boards
- openEMS labeling, feature extraction, model training, and gate-check scripts
- neural layout inference in `rf-surrogate/tools/infer_layout_v22.py`, function `infer_layout()`
- an end-to-end example on the `do1xx/sawfilter-mini-open` KiCad board in `examples/kicad-board/`
- the before-routing test board `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.before-routing.kicad_pcb`, which keeps placed and rotated components and copper pour, and has no RF traces or vias
- the finished test board `rf-surrogate/refs/do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb`, which has copper pour, RF traces, placement, and rotation
- the walkthrough boards after routing `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_anchor_0__0bd09463/board.kicad_pcb` and `rf-surrogate/samples/do1xx_sawfilter-mini-open__saw__v21_wide_0__001875d4/board.kicad_pcb`

This Hugging Face dataset stores the completed sample records, electromagnetic labels, features, neural layout records, and trained model files. Other source KiCad clones stay local under `rf-surrogate/refs/` and are not stored in the GitHub repository.

## Neural layout inference

Where neural model inference determines copper pour, RF copper paths, component placement, and component rotation:

- GitHub file: `rf-surrogate/tools/infer_layout_v22.py`
- function: `infer_layout()`
- trained model: `models/v22_layout` in this dataset and in the GitHub tree after local training
- inputs: component identities (`reference`, `footprint`, `kind`, `value`, `rf_path`, `side`), board outline in millimetres, optional band, and the trained `v22_layout` model
- outputs: `copper_pour`, `rf_copper_paths`, `component_placement`, `component_rotation`

The earlier S-parameter models in `models/v22_comp_fixed` still predict family-anchor S-parameter deltas only. They do not emit those four layout outputs.

## Purpose

This dataset supports an RF-aware KiCad placement and routing surrogate. The model is trained on component placing, component rotation, copper pour, and routing of RF copper. Each row is a completed electromagnetic label for a generated layout derived from an open hardware source board, or from a gen-v2.2 topology prototype. `placement.json` stores placing and rotation. `routes.json` stores the RF copper used for the simulation. `features.json` stores `component_placement`, `component_rotation`, `copper_pour`, and `rf_copper_paths`.

## Label method

Labels are `openems-embed-v2.2`.

- Full-chain and stage copper are simulated with openEMS from 100 MHz to 1.5 GHz.
- Copper S-parameters are embedded with ideal parts.
- Touchstone files are stored as gzip (`.s2p.gz`).
- Complex S11 and S21 come from the electromagnetic solve (`S11_phase_source=em_complex`).
- A cascade gate compares the stage copper cascade with the full-path copper result. Only cascade-passing samples are in `samples/` and `data/train.parquet`.

Check frequencies:

- Older campaign labels: 145, 435, 870, 1305 MHz
- Follow-on campaign labels: 145, 435, 870, 1270, 1296, 1305 MHz

`data/train.parquet` stores targets at 145/435/870/1305 MHz, and at 1270/1296 MHz where those points exist. Missing frequencies are null.

## File layout

- `samples/<sample_id>/labels_openems_embed_v22.json`
- `samples/<sample_id>/features.json` numeric features plus neural layout records `component_placement`, `component_rotation`, `copper_pour`, and `rf_copper_paths`
- `samples/<sample_id>/geometry_hash.json`
- `samples/<sample_id>/routes.json` RF copper used for the simulation: traces/segments, vias, and copper zones when the generator stored them
- `samples/<sample_id>/placement.json` RF-path component placement, pad positions, `moves_mm_deg`, and `route_recipe`. Each placed part stores `value`, `kind`, `type`, board place, and orientation when those fields exist. `board_components` is the board BOM, kept separate from the ideal cascade parts.
- `samples/<sample_id>/components.json` ideal parts used to build `chain_embed.s2p.gz`, in cascade order
- `samples/<sample_id>/em_v22/*.s2p.gz` chain, copper, and stage Touchstone files
- `samples/<sample_id>/em_v22/*_meta.json` port-to-pad maps and reference planes
- `samples/<sample_id>/em_v22/provenance.json`
- `data/train.parquet` one row per cascade-passing sample, including `layout_component_placement`, `layout_component_rotation`, `layout_copper_pour`, and `layout_rf_copper_paths`
- `data/splits.json` shuffled GroupKFold folds by source board
- `sources.json` source boards, URLs, commits, licenses, KiCad versions, attribution
- `fails/cascade_fails.json` cascade failures kept out of the training table

Raw `.kicad_pcb` files, `refs/` clones, FDTD workspaces, and the SDR-repeater target are not included. Trained model files may be stored under `models/`. The layout model is stored under `models/v22_layout`.

## Generator records

Newly generated samples write copper traces, copper zones, component values, component orientation, and component placing. The completed samples in this snapshot were produced by earlier generator versions. Those older gen-v2.1 boards had toplevel zones stripped, and the v2.2 labeler simulated `routes.json` traces only. Existing completed labels and Touchstone files were not regenerated. Placement records on the snapshot samples were recovered from local KiCad files after labeling. gen-v2.2 samples already in this snapshot have no placed parts because that generator wrote synthetic copper only.

## Features and targets

Features are the numeric and categorical fields in `features.json`, prefixed with `feat_` in the parquet table. They describe the synthetic RF path: length, width proxy, via and stub counts, impedance-step proxies, and related geometry terms. Additional `feat_comp_*` columns encode clipped log1p component counts, kind fractions, RF-path part values, normalized placement summaries, and missingness flags kept separate from true zeros. Neural layout records are stored as JSON columns `layout_component_placement`, `layout_component_rotation`, `layout_copper_pour`, and `layout_rf_copper_paths`. S-parameter labels are targets, not input features.

Targets are openEMS embed results:

- `S11_dB`, `S21_dB`, `S11_re`, `S11_im`, `S21_re`, `S21_im` at the label anchor frequency
- the same quantities at each check frequency, named like `S11_dB_435MHz`
- direct dB delta labels `dS11_*` and `dS21_*`, equal to the sample dB value minus the family-anchor dB value

`source_board` is the split group. `group_fold` is the held-out shuffled GroupKFold fold for that board.
`kind` and `topology` identify the source family. `s11_mesh_artefact` is true when any stored |S11| is greater than 1. Those rows are kept.
Re/Im columns are kept. Complex dS11 is not a gated target.

Known weak spots after the v22 final gate check: dS21_1296 and dS11_870 can pass the point MAE gate and still miss MAE plus one bootstrap standard deviation.

## Source boards

{source_block}

## Excluded boards

The SDR-repeater target board is not in this dataset. Boards whose license does not allow redistribution are excluded.

{excluded_block}

## Split guidance

Split by `source_board` / `split_group`. Do not put samples from the same source board in both train and test. The parquet fold column is one such grouping. Random row splits leak board identity.

## Known limitations

1296 MHz is the weakest band. Only boards that cover 1296 MHz contribute rows (3475 of 5269 scored rows), and few source boards are L-band. dS21_1296 has an average error under its gate, but the board-to-board spread is large, so the score is less reliable on a new board. LightGBM dS21_1296 MAE is 0.2238, gate 0.2534, bootstrap std 0.0424. The MLP dS21_1296 MAE is 0.2344, gate 0.2534, bootstrap std 0.0362. LightGBM dS11_1296 MAE is 0.0330, gate 0.0476, bootstrap std 0.0037. The MLP dS11_1296 MAE is 0.0383, gate 0.0476, bootstrap std 0.0032.

dS11_870 sits close to its gate, with a noise-level margin. LightGBM MAE is 0.0375, gate 0.0464, bootstrap std 0.0107. The MLP MAE is 0.0455, gate 0.0464, bootstrap std 0.0100.

Rows with |S11| > 1 are mesh artefacts. They are flagged and kept.

Suggested fix: add more L-band source boards covering 1.2-1.3 GHz.

## Known limits

- Source set is the original 15 training boards plus 16 later accepted boards, plus synthetic gen-v2.2 topologies.
- Most gen-v2.1 samples are synthetic through-path variants placed from those boards. They are not extracted production routes.
- gen-v2.2 samples are synthetic topology prototypes.
- Cascade-gate statistics for this snapshot are recorded in `fails/cascade_fails.json` and the snapshot metadata.
- Labels before the follow-on campaign do not contain 1270 MHz or 1296 MHz checks.
- Ideal-part embedding is not a full nonlinear transistor model.

## License and attribution

Dataset license: `{DATASET_LICENSE}`.

This license is required because some source boards are CC-BY-NC-SA-4.0. Share-alike source licenses in this snapshot: {", ".join(share) if share else "none"}. NonCommercial source licenses: {", ".join(nc) if nc else "none"}.

CC-BY-SA-4.0 would match the share-alike boards that are not NonCommercial, but it would not be compatible with the CC-BY-NC-SA-4.0 boards. Redistribution of this dataset must keep attribution, share-alike, and the NonCommercial condition.

Per-board attribution is in `sources.json`. Keep those credits with any redistribution.
"""


def stage_snapshot() -> dict:
    STAGE.mkdir(parents=True, exist_ok=True)
    (STAGE / "samples").mkdir(parents=True, exist_ok=True)
    (STAGE / "data").mkdir(parents=True, exist_ok=True)
    (STAGE / "fails").mkdir(parents=True, exist_ok=True)

    catalog = source_catalog()
    now = time.time()
    already = {p.name for p in (STAGE / "samples").iterdir() if p.is_dir()} if (STAGE / "samples").exists() else set()

    added = []
    skipped_unstable = []
    excluded = []
    cascade_fails = []
    license_dropped = []

    for src in sorted(SAMPLES.iterdir()):
        if not src.is_dir():
            continue
        lab_p = src / LABEL
        if not lab_p.exists():
            continue
        repo = sample_repo(src)
        why = excluded_name(src.name, repo)
        if why:
            excluded.append({"sample_id": src.name, "repo": repo, "reason": why})
            continue
        if not required_complete(src):
            skipped_unstable.append({"sample_id": src.name, "reason": "incomplete_files"})
            continue
        if not files_stable(src, now):
            skipped_unstable.append({"sample_id": src.name, "reason": "recently_written"})
            continue
        try:
            lab = json.loads(lab_p.read_text())
        except Exception:
            skipped_unstable.append({"sample_id": src.name, "reason": "unreadable_label"})
            continue
        version = lab.get("label_version") or lab.get("label_source")
        if version != "openems-embed-v2.2":
            excluded.append({"sample_id": src.name, "repo": repo, "reason": "label_version"})
            continue
        casc_ok = (lab.get("cascade_check") or {}).get("ok")
        if casc_ok is not True:
            cascade_fails.append(
                {
                    "sample_id": src.name,
                    "source_board": repo,
                    "cascade_ok": casc_ok,
                    "note": (lab.get("cascade_check") or {}).get("note"),
                }
            )
            continue
        src_meta = catalog.get(repo)
        lic = (src_meta or {}).get("license") or "unknown"
        if repo != "gen-v2.2" and lic not in REDISTRIBUTABLE:
            license_dropped.append({"sample_id": src.name, "repo": repo, "license": lic})
            continue
        dest = STAGE / "samples" / src.name
        if src.name not in already:
            copy_sample(src, dest)
            added.append(src.name)
        elif not (dest / LABEL).exists():
            copy_sample(src, dest)
            added.append(src.name)

    # Rebuild tables from the staged tree only. Never delete staged sample dirs.
    staged_ids = sorted(p.name for p in (STAGE / "samples").iterdir() if p.is_dir() and (p / LABEL).exists())
    groups = []
    repos_used = []
    for sid in staged_ids:
        # source board is recovered from the original placement when present, else from id
        repo = sample_repo(SAMPLES / sid) if (SAMPLES / sid).exists() else ("gen-v2.2" if "__v22_" in sid else "unknown")
        groups.append(repo)
        repos_used.append(repo)
    folds = assign_folds(groups, n_splits=5)

    rows = []
    for sid, repo in zip(staged_ids, repos_used):
        rows.append(feature_row(sid, STAGE / "samples" / sid, repo, catalog, folds.get(repo)))
    add_direct_deltas(rows)
    add_fixed_features(rows)

    import pandas as pd

    df = pd.DataFrame(rows)
    parquet = STAGE / "data" / "train.parquet"
    df.to_parquet(parquet, index=False, row_group_size=8)

    split_doc = {
        "method": "shuffled GroupKFold",
        "seed": 22,
        "group": "source_board",
        "n_splits": len(set(folds.values())) if folds else 0,
        "folds": {repo: folds[repo] for repo in sorted(folds)},
        "note": "Hold out whole source boards. Do not split rows from the same source_board across train and test. The seed shuffles board order.",
    }
    write_json(STAGE / "data" / "splits.json", split_doc)

    used_sources = []
    for repo in sorted(set(repos_used)):
        meta = dict(catalog.get(repo) or {"source_board": repo, "repo": repo, "license": "unknown"})
        meta["n_samples"] = sum(1 for r in repos_used if r == repo)
        meta["share_alike"] = meta.get("license") in SHARE_ALIKE
        meta["noncommercial"] = meta.get("license") in NONCOMMERCIAL
        used_sources.append(meta)
    write_json(
        STAGE / "sources.json",
        {
            "dataset_license": DATASET_LICENSE,
            "target_excluded": "Supermagnum/SDR-repeater",
            "openht_rejected": True,
            "sources": used_sources,
        },
    )
    write_json(STAGE / "fails" / "cascade_fails.json", {"n": len(cascade_fails), "samples": cascade_fails})
    write_json(
        STAGE / "fails" / "excluded.json",
        {
            "excluded": excluded,
            "license_dropped": license_dropped,
            "skipped_unstable_or_incomplete": skipped_unstable,
        },
    )

    licenses = [s.get("license") for s in used_sources if s.get("license")]
    excluded_boards = [
        {"repo": "Supermagnum/SDR-repeater", "reason": "target board, not a training source"},
        {"repo": "M17-Project/OpenHT-hw", "reason": "rejected source; treated as possible target leakage"},
    ]
    seen_ex = {"Supermagnum/SDR-repeater", "M17-Project/OpenHT-hw"}
    rejected = []
    try:
        rejected = json.loads(SOURCES_V2.read_text()).get("rejected") or []
    except Exception:
        rejected = []
    for item in rejected:
        reason = str(item.get("reason") or "")
        blob = reason.lower()
        if "no license" not in blob and "license" not in blob:
            continue
        if "mit" in blob and "no license" not in blob:
            continue
        repo = item.get("name") or item.get("url") or "unknown"
        if repo in seen_ex:
            continue
        seen_ex.add(repo)
        excluded_boards.append({"repo": repo, "reason": reason})
    for item in license_dropped:
        repo = item.get("repo") or "unknown"
        if repo in seen_ex:
            continue
        seen_ex.add(repo)
        excluded_boards.append({"repo": repo, "reason": f"license {item.get('license')} does not allow redistribution"})
    (STAGE / "README.md").write_text(
        build_readme(len(staged_ids), len(cascade_fails), licenses, used_sources, excluded_boards)
    )

    # size
    total = sum(p.stat().st_size for p in STAGE.rglob("*") if p.is_file())
    summary = {
        "snapshot_utc": utc_now(),
        "n_staged": len(staged_ids),
        "n_added_this_run": len(added),
        "n_cascade_fail": len(cascade_fails),
        "n_license_dropped": len(license_dropped),
        "n_excluded": len(excluded),
        "n_skipped_unstable": len(skipped_unstable),
        "bytes": total,
        "dataset_license": DATASET_LICENSE,
        "parquet": str(parquet),
    }
    write_json(STAGE / "snapshot_meta.json", summary)
    return summary


def ensure_public_repo(repo_id: str, token: str) -> dict:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    except Exception as exc:
        raise SystemExit(f"dataset repo {repo_id} is not reachable; refusing to create a new repo: {exc}") from exc
    private = bool(getattr(info, "private", False))
    if private:
        api.update_repo_settings(repo_id=repo_id, repo_type="dataset", private=False)
        info = api.repo_info(repo_id=repo_id, repo_type="dataset")
        private = bool(getattr(info, "private", False))
    if private:
        raise SystemExit(f"dataset repo {repo_id} is still private")
    return {"repo_id": repo_id, "private": private, "sha": getattr(info, "sha", None)}


def upload_stage(repo_id: str, token: str, n_samples: int) -> dict:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    msg = f"Snapshot {snapshot_date()}: {n_samples} cascade-passing openems-embed-v2.2 samples"
    api.upload_folder(
        folder_path=str(STAGE),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=msg,
    )
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    return {
        "commit_message": msg,
        "n_repo_files": len(files),
        "private": bool(getattr(info, "private", False)),
        "has_parquet": "data/train.parquet" in files,
        "has_readme": "README.md" in files,
    }


def verify_parquet(repo_id: str, token: str) -> dict:
    from datasets import load_dataset

    ds = load_dataset(repo_id, data_files="data/train.parquet", token=token, split="train")
    return {"n_rows": len(ds), "columns": list(ds.column_names)[:12]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Append-only HF snapshot sync")
    ap.add_argument("--repo-id", default=REPO_ID_DEFAULT)
    ap.add_argument("--stage-only", action="store_true")
    ap.add_argument("--upload", action="store_true", help="Upload staged folder as a new commit")
    ap.add_argument("--verify", action="store_true", help="Reload train.parquet from the Hub with datasets")
    args = ap.parse_args()

    summary = stage_snapshot()
    print(json.dumps(summary, indent=2))
    if args.stage_only and not args.upload:
        return
    if not args.upload and not args.verify:
        return

    token = load_hf_token()
    if not token:
        raise SystemExit("Hugging Face token not found")
    os.environ["HF_TOKEN"] = token

    if args.upload:
        repo = ensure_public_repo(args.repo_id, token)
        print(json.dumps({"repo": repo}, indent=2))
        if repo["private"]:
            raise SystemExit("repo is private")
        up = upload_stage(args.repo_id, token, summary["n_staged"])
        print(json.dumps({"upload": up}, indent=2))
        if up["private"]:
            ensure_public_repo(args.repo_id, token)
            raise SystemExit("repo became private; visibility was restored to public")
    if args.verify:
        ver = verify_parquet(args.repo_id, token)
        print(json.dumps({"verify": ver}, indent=2))


if __name__ == "__main__":
    main()
