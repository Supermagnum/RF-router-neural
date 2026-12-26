#!/usr/bin/env python3
"""Train the v22 layout model on neural placement, rotation, pour, and path records.

Writes models/v22_layout. Does not modify the S-parameter models in
models/v22_comp_fixed, models/v22_final, models/v22_mlp, or models/v22_comp.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from layout_v22 import (  # noqa: E402
    HF_PARQUET,
    MODEL_DIR,
    PART_FEATURE_KEYS,
    PATH_TARGETS,
    PLACE_TARGETS,
    POUR_TARGETS,
    SAMPLE_FEATURE_KEYS,
    SAMPLES,
    fallback_outline,
    load_json_field,
    outline_from_pcb,
    part_feature_row,
    path_targets,
    placement_targets,
    pour_targets,
    sample_feature_row,
)

LGBM_KW = dict(n_estimators=80, max_depth=6, learning_rate=0.08, verbose=-1, n_jobs=16)


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT.parent), text=True).strip()
    except Exception:
        return "unknown"


def board_bbox(sample_id: str, parts: list[dict], pour: dict):
    pcb = SAMPLES / sample_id / "board.kicad_pcb"
    box = outline_from_pcb(pcb)
    if box is not None:
        return box, "board.kicad_pcb Edge.Cuts"
    return fallback_outline(parts, pour), "layout fallback"


def load_training_tables() -> dict:
    import pandas as pd

    if not HF_PARQUET.exists():
        raise SystemExit(f"missing {HF_PARQUET}")
    cols = [
        "sample_id",
        "band",
        "layout_component_placement",
        "layout_copper_pour",
        "layout_rf_copper_paths",
    ]
    df = pd.read_parquet(HF_PARQUET, columns=cols)
    part_x = []
    part_y = {k: [] for k in PLACE_TARGETS}
    sample_x = []
    pour_y = {k: [] for k in POUR_TARGETS}
    path_y = {k: [] for k in PATH_TARGETS}
    n_place_samples = 0
    n_place_parts = 0
    n_pour = 0
    n_path = 0
    outline_sources = {"board.kicad_pcb Edge.Cuts": 0, "layout fallback": 0}

    for rec in df.itertuples(index=False):
        sample_id = rec.sample_id
        band = rec.band
        parts = load_json_field(rec.layout_component_placement) or []
        pour = load_json_field(rec.layout_copper_pour) or {}
        paths = load_json_field(rec.layout_rf_copper_paths) or {}
        if not isinstance(parts, list):
            parts = []
        bbox, src = board_bbox(sample_id, parts, pour if isinstance(pour, dict) else {})
        outline_sources[src] = outline_sources.get(src, 0) + 1
        identities = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            identities.append(part)
        sample_x.append(sample_feature_row(identities, bbox, band))
        yt_pour = pour_targets(pour if isinstance(pour, dict) else {}, bbox)
        yt_path = path_targets(paths if isinstance(paths, dict) else {}, bbox)
        for key, value in zip(POUR_TARGETS, yt_pour):
            pour_y[key].append(value)
        for key, value in zip(PATH_TARGETS, yt_path):
            path_y[key].append(value)
        n_pour += 1
        n_path += 1
        placed = [p for p in identities if p.get("x_mm") is not None and p.get("y_mm") is not None]
        if not placed:
            continue
        n_place_samples += 1
        n_parts = len(placed)
        for i, part in enumerate(placed):
            target = placement_targets(part, bbox)
            if target is None:
                continue
            part_x.append(part_feature_row(part, i, n_parts, bbox, band))
            for key, value in zip(PLACE_TARGETS, target):
                part_y[key].append(value)
            n_place_parts += 1

    return {
        "part_x": np.asarray(part_x, dtype=float),
        "part_y": {k: np.asarray(v, dtype=float) for k, v in part_y.items()},
        "sample_x": np.asarray(sample_x, dtype=float),
        "pour_y": {k: np.asarray(v, dtype=float) for k, v in pour_y.items()},
        "path_y": {k: np.asarray(v, dtype=float) for k, v in path_y.items()},
        "n_rows": int(len(df)),
        "n_place_samples": n_place_samples,
        "n_place_parts": n_place_parts,
        "n_pour": n_pour,
        "n_path": n_path,
        "outline_sources": outline_sources,
    }


def fit_one(x: np.ndarray, y: np.ndarray, path: Path) -> dict:
    import lightgbm as lgb

    model = lgb.LGBMRegressor(**LGBM_KW)
    model.fit(x, y)
    pred = model.predict(x)
    mae = float(np.mean(np.abs(pred - y)))
    model.booster_.save_model(str(path))
    return {"mae_train": mae, "n": int(len(y)), "model": path.name}


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tables = load_training_tables()
    report = {
        "trained_utc": utc(),
        "git_hash": git_hash(),
        "model_dir": "models/v22_layout",
        "n_rows": tables["n_rows"],
        "n_place_samples": tables["n_place_samples"],
        "n_place_parts": tables["n_place_parts"],
        "n_pour": tables["n_pour"],
        "n_path": tables["n_path"],
        "outline_sources": tables["outline_sources"],
        "part_feature_keys": list(PART_FEATURE_KEYS),
        "sample_feature_keys": list(SAMPLE_FEATURE_KEYS),
        "place_targets": list(PLACE_TARGETS),
        "pour_targets": list(POUR_TARGETS),
        "path_targets": list(PATH_TARGETS),
        "outputs": [
            "copper_pour",
            "rf_copper_paths",
            "component_placement",
            "component_rotation",
        ],
        "models": {},
        "note": (
            "Layout model trained on neural layout records. Inputs are part identities "
            "and the board outline. Targets are placement, rotation, copper pour, and "
            "RF copper paths. S-parameter labels are not used. Existing S-parameter "
            "models are unchanged."
        ),
    }
    for target in PLACE_TARGETS:
        info = fit_one(tables["part_x"], tables["part_y"][target], MODEL_DIR / f"lgbm_place_{target}.txt")
        report["models"][f"place_{target}"] = info
        print(f"place_{target} mae={info['mae_train']:.5f} n={info['n']}", flush=True)
    for target in POUR_TARGETS:
        info = fit_one(tables["sample_x"], tables["pour_y"][target], MODEL_DIR / f"lgbm_pour_{target}.txt")
        report["models"][f"pour_{target}"] = info
        print(f"pour_{target} mae={info['mae_train']:.5f} n={info['n']}", flush=True)
    for target in PATH_TARGETS:
        info = fit_one(tables["sample_x"], tables["path_y"][target], MODEL_DIR / f"lgbm_path_{target}.txt")
        report["models"][f"path_{target}"] = info
        print(f"path_{target} mae={info['mae_train']:.5f} n={info['n']}", flush=True)
    (MODEL_DIR / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("n_rows", "n_place_parts", "n_pour", "n_path", "outline_sources")}, indent=2))


if __name__ == "__main__":
    main()
