#!/usr/bin/env python3
"""Neural layout inference for copper pour, RF paths, placement, and rotation.

Loads the trained models in models/v22_layout. The entry point infer_layout()
writes those four outputs. This is not the S-parameter scorer and not the
rule placer in train/placer.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_components import kind_of  # noqa: E402
from kicad_pcb_parse import load_board  # noqa: E402
from layout_v22 import (  # noqa: E402
    MODEL_DIR,
    PATH_TARGETS,
    PLACE_TARGETS,
    POUR_TARGETS,
    SAMPLES,
    decode_layout,
    fallback_outline,
    load_manifest,
    outline_from_pcb,
    part_feature_row,
    part_identity,
    sample_feature_row,
)

DO1XX_BEFORE = (
    ROOT
    / "refs"
    / "do1xx__sawfilter-mini-open"
    / "hardware"
    / "3030"
    / "sawfilter-mini-3030-open.before-routing.kicad_pcb"
)
DO1XX_FINISHED = (
    ROOT
    / "refs"
    / "do1xx__sawfilter-mini-open"
    / "hardware"
    / "3030"
    / "sawfilter-mini-3030-open.kicad_pcb"
)


def _predict_map(model_dir: Path, prefix: str, targets: tuple[str, ...] | list[str], x: np.ndarray) -> dict[str, float]:
    import lightgbm as lgb

    out = {}
    xx = np.asarray(x, dtype=float).reshape(1, -1)
    for target in targets:
        booster = lgb.Booster(model_file=str(model_dir / f"lgbm_{prefix}_{target}.txt"))
        out[target] = float(booster.predict(xx)[0])
    return out


def _predict_place(model_dir: Path, x: np.ndarray) -> np.ndarray:
    import lightgbm as lgb

    cols = []
    xx = np.asarray(x, dtype=float)
    for target in PLACE_TARGETS:
        booster = lgb.Booster(model_file=str(model_dir / f"lgbm_place_{target}.txt"))
        cols.append(np.asarray(booster.predict(xx), dtype=float))
    return np.stack(cols, axis=1)


def parts_from_pcb(path: Path) -> list[dict]:
    board = load_board(path)
    parts = []
    for fp in board.footprints:
        kind = kind_of(fp.ref, fp.path, fp.value)
        layer = fp.layer or ""
        parts.append(
            {
                "reference": fp.ref,
                "footprint": fp.path,
                "kind": kind,
                "value": fp.value,
                "rf_path": True,
                "side": "bottom" if str(layer).startswith("B") else "top",
            }
        )
    return parts


def parts_from_sample(sample_id: str) -> tuple[list[dict], str | None]:
    feat_p = SAMPLES / sample_id / "features.json"
    if not feat_p.exists():
        feat_p = ROOT / "out" / "hf_stage" / "samples" / sample_id / "features.json"
    feat = json.loads(feat_p.read_text()) if feat_p.exists() else {}
    parts = [part_identity(p) for p in (feat.get("component_placement") or []) if isinstance(p, dict)]
    if not parts:
        place_p = SAMPLES / sample_id / "placement.json"
        place = json.loads(place_p.read_text()) if place_p.exists() else {}
        raw = place.get("board_components") or place.get("components") or []
        parts = [part_identity(p) for p in raw if isinstance(p, dict)]
    return parts, feat.get("band")


def infer_layout(
    parts: list[dict],
    board_outline: tuple[float, float, float, float] | None = None,
    band: str | None = None,
    model_dir: Path | None = None,
) -> dict:
    """Determine copper pour, RF copper paths, placement, and rotation.

    Inputs:
      parts: component identities without using stored x_mm, y_mm, or rotation_deg
      board_outline: (xmin, ymin, xmax, ymax) in millimetres
      band: optional band string such as UHF
      model_dir: directory with the trained v22_layout LightGBM files

    Outputs written in the returned dict:
      copper_pour, rf_copper_paths, component_placement, component_rotation
    """
    model_dir = Path(model_dir or MODEL_DIR)
    man = load_manifest(model_dir)
    identities = [part_identity(p) for p in parts]
    bbox = board_outline or fallback_outline(identities)
    if not identities:
        empty = decode_layout(
            [],
            bbox,
            np.zeros((0, 4), dtype=float),
            {k: 0.0 for k in POUR_TARGETS},
            {k: 0.0 for k in PATH_TARGETS},
        )
        empty["model_dir"] = str(model_dir)
        empty["inputs"] = {
            "n_parts": 0,
            "board_outline_mm": list(bbox),
            "band": band,
            "part_feature_keys": man.get("part_feature_keys"),
            "sample_feature_keys": man.get("sample_feature_keys"),
        }
        return empty
    part_x = np.asarray(
        [part_feature_row(part, i, len(identities), bbox, band) for i, part in enumerate(identities)],
        dtype=float,
    )
    sample_x = np.asarray(sample_feature_row(identities, bbox, band), dtype=float)
    place_pred = _predict_place(model_dir, part_x)
    pour_pred = _predict_map(model_dir, "pour", POUR_TARGETS, sample_x)
    path_pred = _predict_map(model_dir, "path", PATH_TARGETS, sample_x)
    out = decode_layout(identities, bbox, place_pred, pour_pred, path_pred)
    out["model_dir"] = "models/v22_layout"
    out["inference_file"] = "rf-surrogate/tools/infer_layout_v22.py"
    out["inference_function"] = "infer_layout"
    out["inputs"] = {
        "n_parts": len(identities),
        "board_outline_mm": [float(v) for v in bbox],
        "band": band,
        "part_fields": ["reference", "footprint", "kind", "value", "rf_path", "side"],
        "unused_as_inputs": ["x_mm", "y_mm", "rotation_deg", "S-parameter labels"],
    }
    out["outputs"] = [
        "copper_pour",
        "rf_copper_paths",
        "component_placement",
        "component_rotation",
    ]
    return out


def write_inference(payload: dict, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return out_path


def infer_from_pcb(pcb: Path, band: str | None = None, model_dir: Path | None = None) -> dict:
    parts = parts_from_pcb(pcb)
    bbox = outline_from_pcb(pcb)
    return infer_layout(parts, bbox, band=band, model_dir=model_dir)


def infer_from_sample(sample_id: str, model_dir: Path | None = None) -> dict:
    parts, band = parts_from_sample(sample_id)
    pcb = SAMPLES / sample_id / "board.kicad_pcb"
    bbox = outline_from_pcb(pcb)
    if bbox is None:
        feat_p = SAMPLES / sample_id / "features.json"
        feat = json.loads(feat_p.read_text()) if feat_p.exists() else {}
        pour = feat.get("copper_pour") if isinstance(feat.get("copper_pour"), dict) else {}
        bbox = fallback_outline(parts, pour)
    payload = infer_layout(parts, bbox, band=band, model_dir=model_dir)
    payload["sample_id"] = sample_id
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Infer layout from the trained v22_layout model")
    ap.add_argument("--pcb", type=Path, default=None, help="KiCad PCB used for part identities and board outline")
    ap.add_argument("--sample-id", default=None)
    ap.add_argument("--do1xx", action="store_true", help="Run inference on the do1xx before-routing board")
    ap.add_argument("--band", default=None)
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "out" / "v22_layout" / "infer_layout.json",
    )
    args = ap.parse_args()
    if args.do1xx:
        pcb = DO1XX_BEFORE if DO1XX_BEFORE.exists() else DO1XX_FINISHED
        payload = infer_from_pcb(pcb, band=args.band or "UHF", model_dir=args.model_dir)
        payload["pcb"] = str(pcb.relative_to(ROOT.parent))
    elif args.pcb is not None:
        payload = infer_from_pcb(args.pcb, band=args.band, model_dir=args.model_dir)
        payload["pcb"] = str(args.pcb)
    elif args.sample_id:
        payload = infer_from_sample(args.sample_id, model_dir=args.model_dir)
    else:
        raise SystemExit("provide --do1xx, --pcb, or --sample-id")
    write_inference(payload, args.out)
    summary = {
        "out": str(args.out),
        "inference_function": "infer_layout",
        "n_placed": len(payload.get("component_placement") or []),
        "n_rotated": len(payload.get("component_rotation") or []),
        "n_pours": (payload.get("copper_pour") or {}).get("n_pours"),
        "n_segments": (payload.get("rf_copper_paths") or {}).get("n_segments"),
        "n_vias": (payload.get("rf_copper_paths") or {}).get("n_vias"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
