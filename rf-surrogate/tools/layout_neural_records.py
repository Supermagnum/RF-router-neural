"""Recover layout records for the neural training table.

Placement, rotation, copper pour, and RF copper paths are stored in
features.json and train.parquet. S-parameter labels are not used as inputs.
Existing labels and Touchstone files are not modified.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from board_components import apply_moves, load_chain_index, parse_board_parts, record_from_footprint, rf_refs_for
from kicad_pcb_parse import load_board

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
HF_SAMPLES = ROOT / "out" / "hf_stage" / "samples"
HF_PARQUET = ROOT / "out" / "hf_stage" / "data" / "train.parquet"

LAYOUT_OBJECT_KEYS = (
    "component_placement",
    "component_rotation",
    "copper_pour",
    "rf_copper_paths",
)
LAYOUT_SCALAR_KEYS = (
    "component_placement_missing",
    "component_rotation_missing",
    "copper_pour_missing",
    "rf_copper_paths_missing",
    "n_placed_components",
    "n_rotated_components",
    "n_copper_pour_zones",
    "n_rf_segments",
    "n_rf_traces",
    "n_rf_vias",
    "copper_pour_in_simulated_copper",
)
PARQUET_LAYOUT_JSON_COLS = (
    "layout_component_placement",
    "layout_component_rotation",
    "layout_copper_pour",
    "layout_rf_copper_paths",
)
ZONE_HEAD_RE = re.compile(r"(?m)^\s*\(zone\s")

_CHAIN_INDEX: dict | None = None
_ZONE_CACHE: dict[str, list[dict]] = {}
_PART_CACHE: dict[str, list] = {}


def chain_index() -> dict:
    global _CHAIN_INDEX
    if _CHAIN_INDEX is None:
        _CHAIN_INDEX = load_chain_index()
    return _CHAIN_INDEX


def write_json_atomic(path: Path, payload) -> None:
    tmp = path.with_name(path.name + ".writing")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def dumps_compact(payload) -> str:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True)


def _num(value):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(rec: dict, *keys):
    for key in keys:
        if key in rec and rec.get(key) is not None:
            return rec.get(key)
    return None


def board_has_toplevel_zone(path: Path) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8", errors="replace")
    return bool(ZONE_HEAD_RE.search(text))


def zone_record(zone: dict) -> dict:
    filled = zone.get("filled_polygons") or []
    outline = zone.get("outline") or []
    return {
        "net": zone.get("net"),
        "net_name": zone.get("net_name"),
        "layers": zone.get("layers") or [],
        "name": zone.get("name"),
        "keepout": bool(zone.get("keepout")),
        "filled": bool(zone.get("filled")),
        "outline": outline,
        "n_outline_pts": int(zone.get("n_outline_pts") or len(outline)),
        "filled_polygons": [
            {"layer": poly.get("layer"), "pts": poly.get("pts") or []}
            for poly in filled
        ],
        "n_filled_polygons": len(filled),
        "n_filled_pts": sum(len(poly.get("pts") or []) for poly in filled),
    }


def zones_from_board(path: Path) -> list[dict]:
    key = str(path)
    if key in _ZONE_CACHE:
        return _ZONE_CACHE[key]
    if not path.exists() or not board_has_toplevel_zone(path):
        _ZONE_CACHE[key] = []
        return []
    try:
        board = load_board(path)
        zones = [zone_record(z) for z in (board.zones or [])]
    except Exception:
        zones = []
    _ZONE_CACHE[key] = zones
    return zones


def compact_place_part(part: dict) -> dict:
    return {
        "reference": part.get("reference"),
        "x_mm": _num(part.get("x_mm")),
        "y_mm": _num(part.get("y_mm")),
        "rotation_deg": _num(part.get("rotation_deg")),
        "side": part.get("side"),
        "footprint": part.get("footprint"),
        "kind": part.get("kind"),
        "value": part.get("value"),
        "rf_path": part.get("rf_path"),
    }


def compact_rotation_part(part: dict) -> dict:
    return {
        "reference": part.get("reference"),
        "rotation_deg": _num(part.get("rotation_deg")),
    }


def normalize_segment(seg: dict) -> dict:
    rec = {
        "x1_mm": _num(_first(seg, "x1_mm", "x1")),
        "y1_mm": _num(_first(seg, "y1_mm", "y1")),
        "x2_mm": _num(_first(seg, "x2_mm", "x2")),
        "y2_mm": _num(_first(seg, "y2_mm", "y2")),
        "width_mm": _num(_first(seg, "width_mm", "width")),
        "layer": seg.get("layer"),
        "net": seg.get("net"),
        "net_name": seg.get("net_name"),
        "kind": seg.get("kind") or "trace",
    }
    return rec


def normalize_via(via: dict) -> dict:
    rec = {
        "x_mm": _num(_first(via, "x_mm", "x")),
        "y_mm": _num(_first(via, "y_mm", "y")),
        "size_mm": _num(_first(via, "size_mm", "diameter_mm", "size")),
        "drill_mm": _num(_first(via, "drill_mm", "drill")),
        "net": via.get("net"),
        "layers": via.get("layers"),
    }
    return rec


def routes_pours(routes: dict) -> list[dict]:
    for key in ("zones", "pours"):
        val = routes.get(key)
        if isinstance(val, list) and val:
            out = []
            for item in val:
                if isinstance(item, dict):
                    rec = dict(item)
                    rec.setdefault("keepout", bool(item.get("keepout")))
                    out.append(rec)
            if out:
                return out
    return []


def placement_parts(place: dict) -> list[dict]:
    board = place.get("board_components")
    if isinstance(board, list) and board:
        return [p for p in board if isinstance(p, dict)]
    comps = place.get("components")
    if isinstance(comps, list) and comps:
        return [p for p in comps if isinstance(p, dict)]
    return []


def recover_parts_from_board(sdir: Path, place: dict) -> list[dict]:
    sample_pcb = sdir / "board.kicad_pcb"
    source_pcb = Path(place["source_pcb"]) if place.get("source_pcb") else None
    moves = place.get("moves_mm_deg") or {}
    rf_refs = rf_refs_for(place, chain_index())
    rf_set = set(rf_refs)
    fps = []
    source_used = None
    cache_key = str(sample_pcb)
    if sample_pcb.exists():
        if cache_key not in _PART_CACHE:
            parsed, _err = parse_board_parts(sample_pcb)
            _PART_CACHE[cache_key] = parsed
        fps = _PART_CACHE[cache_key]
        source_used = "sample_board.kicad_pcb"
    if not fps and source_pcb is not None and source_pcb.exists():
        cache_key = str(source_pcb)
        if cache_key not in _PART_CACHE:
            parsed, _err = parse_board_parts(source_pcb)
            _PART_CACHE[cache_key] = parsed
        fps = _PART_CACHE[cache_key]
        source_used = "source_pcb_plus_moves_mm_deg"
    if not fps:
        return []
    parts = [
        record_from_footprint(
            fp,
            rf_path=(fp.ref in rf_set) if rf_set else True,
            source=source_used or "board",
        )
        for fp in fps
    ]
    if source_used == "source_pcb_plus_moves_mm_deg":
        parts = apply_moves(parts, moves)
    return parts


def recover_layout(sdir: Path, hf_dir: Path | None = None) -> dict:
    place_p = sdir / "placement.json"
    if not place_p.exists() and hf_dir is not None:
        place_p = hf_dir / "placement.json"
    routes_p = sdir / "routes.json"
    if not routes_p.exists() and hf_dir is not None:
        routes_p = hf_dir / "routes.json"
    place = json.loads(place_p.read_text()) if place_p.exists() else {}
    routes = json.loads(routes_p.read_text()) if routes_p.exists() else {}
    fam = place.get("family") or {}
    repo = str(fam.get("repo") or "")
    gen_v22 = repo == "gen-v2.2" or sdir.name.startswith("genv22_")

    parts = placement_parts(place)
    n_xy = sum(1 for p in parts if _num(p.get("x_mm")) is not None and _num(p.get("y_mm")) is not None)
    if (not parts or n_xy == 0) and not gen_v22:
        recovered = recover_parts_from_board(sdir, place)
        if recovered:
            parts = recovered
            n_xy = sum(1 for p in parts if _num(p.get("x_mm")) is not None and _num(p.get("y_mm")) is not None)

    placement = [compact_place_part(p) for p in parts]
    rotation = [compact_rotation_part(p) for p in parts]
    n_rot = sum(1 for p in rotation if p.get("rotation_deg") is not None)
    place_missing = n_xy == 0
    rot_missing = n_rot == 0
    if gen_v22:
        place_note = "gen-v2.2 samples contain synthetic copper only; no placed components exist"
        rot_note = place_note
        placement = []
        rotation = []
        place_missing = True
        rot_missing = True
    elif place_missing:
        place_note = place.get("board_component_note") or "no per-part x_mm/y_mm were present on local placement or board files"
        rot_note = place.get("board_component_note") or "no per-part rotation_deg was present on local placement or board files"
    else:
        place_note = None
        rot_note = None if not rot_missing else (
            place.get("board_component_note") or "placed parts have no rotation_deg on local files"
        )

    segments = [normalize_segment(s) for s in (routes.get("segments") or []) if isinstance(s, dict)]
    traces_raw = routes.get("traces") if isinstance(routes.get("traces"), list) else None
    if traces_raw:
        traces = [normalize_segment(s) for s in traces_raw if isinstance(s, dict)]
        traces_source = "routes.json traces"
    else:
        traces = list(segments)
        traces_source = "routes.json segments"
    vias = [normalize_via(v) for v in (routes.get("vias") or []) if isinstance(v, dict)]
    path_source = "routes.json"
    if not segments and not vias:
        sample_pcb = sdir / "board.kicad_pcb"
        if sample_pcb.exists():
            try:
                board = load_board(sample_pcb)
            except Exception:
                board = None
            if board is not None:
                segments = [
                    normalize_segment(
                        {
                            "x1": seg.get("x1"),
                            "y1": seg.get("y1"),
                            "x2": seg.get("x2"),
                            "y2": seg.get("y2"),
                            "width": seg.get("width"),
                            "layer": seg.get("layer"),
                            "net": seg.get("net"),
                            "kind": "board_trace",
                        }
                    )
                    for seg in (board.segments or [])
                ]
                traces = list(segments)
                traces_source = "sample_board.kicad_pcb"
                vias = [
                    normalize_via(
                        {
                            "x": via.get("x"),
                            "y": via.get("y"),
                            "size": via.get("size"),
                            "drill": via.get("drill"),
                            "net": via.get("net"),
                        }
                    )
                    for via in (board.vias or [])
                ]
                path_source = "sample_board.kicad_pcb"
    paths_missing = not segments and not traces and not vias

    simulated_pours = routes_pours(routes)
    pour_in_sim = bool(simulated_pours)
    zones: list[dict] = []
    pour_source = None
    pour_note = None
    if simulated_pours:
        zones = simulated_pours
        pour_source = "routes.json"
        pour_note = "pour records were present in routes.json copper used for the simulation"
    else:
        sample_pcb = sdir / "board.kicad_pcb"
        sample_zones = zones_from_board(sample_pcb) if sample_pcb.exists() else []
        source_pcb = Path(place["source_pcb"]) if place.get("source_pcb") else None
        source_zones = zones_from_board(source_pcb) if source_pcb is not None else []
        if sample_zones:
            zones = sample_zones
            pour_source = "sample_board.kicad_pcb"
        elif source_zones:
            zones = source_zones
            pour_source = "source_pcb"
        if zones:
            pour_note = (
                "completed sample was simulated after toplevel zones were stripped; "
                "stored pour record was recovered from local board files and was not present in the simulated copper"
            )
            if routes.get("pours_note"):
                pour_note = str(routes.get("pours_note")) + "; " + pour_note
        else:
            if gen_v22:
                pour_note = "gen-v2.2 sample board has no copper zones on local files"
            else:
                pour_note = "no copper zones were present on routes.json, the sample board, or the source board"
            pour_source = None
    pours = [z for z in zones if not z.get("keepout")]
    pour_missing = len(pours) == 0

    layout = {
        "component_placement": placement,
        "component_rotation": rotation,
        "copper_pour": {
            "zones": zones,
            "pours": pours,
            "n_zones": len(zones),
            "n_pours": len(pours),
            "missing": pour_missing,
            "source": pour_source,
            "present_in_simulated_copper": pour_in_sim,
            "note": pour_note,
        },
        "rf_copper_paths": {
            "segments": segments,
            "traces": traces,
            "vias": vias,
            "n_segments": len(segments),
            "n_traces": len(traces),
            "n_vias": len(vias),
            "missing": paths_missing,
            "source": path_source,
            "traces_source": traces_source,
        },
        "component_placement_missing": place_missing,
        "component_rotation_missing": rot_missing,
        "copper_pour_missing": pour_missing,
        "rf_copper_paths_missing": paths_missing,
        "n_placed_components": n_xy if not gen_v22 else 0,
        "n_rotated_components": n_rot if not gen_v22 else 0,
        "n_copper_pour_zones": len(pours),
        "n_rf_segments": len(segments),
        "n_rf_traces": len(traces),
        "n_rf_vias": len(vias),
        "copper_pour_in_simulated_copper": pour_in_sim,
    }
    if place_note:
        layout["component_placement_note"] = place_note
    if rot_note:
        layout["component_rotation_note"] = rot_note
    return layout


def apply_layout_to_features(feat: dict, layout: dict) -> dict:
    out = dict(feat)
    for key in LAYOUT_OBJECT_KEYS + LAYOUT_SCALAR_KEYS:
        out[key] = layout[key]
    if layout.get("component_placement_note"):
        out["component_placement_note"] = layout["component_placement_note"]
    elif "component_placement_note" in out and not layout.get("component_placement_missing"):
        out.pop("component_placement_note", None)
    if layout.get("component_rotation_note"):
        out["component_rotation_note"] = layout["component_rotation_note"]
    elif "component_rotation_note" in out and not layout.get("component_rotation_missing"):
        out.pop("component_rotation_note", None)
    return out


def neural_layout_from_feat(feat: dict) -> dict:
    return {key: feat.get(key) for key in LAYOUT_OBJECT_KEYS + LAYOUT_SCALAR_KEYS}


def parquet_layout_fields(layout: dict) -> dict:
    return {
        "layout_component_placement": dumps_compact(layout["component_placement"]),
        "layout_component_rotation": dumps_compact(layout["component_rotation"]),
        "layout_copper_pour": dumps_compact(layout["copper_pour"]),
        "layout_rf_copper_paths": dumps_compact(layout["rf_copper_paths"]),
        "layout_component_placement_missing": bool(layout["component_placement_missing"]),
        "layout_component_rotation_missing": bool(layout["component_rotation_missing"]),
        "layout_copper_pour_missing": bool(layout["copper_pour_missing"]),
        "layout_rf_copper_paths_missing": bool(layout["rf_copper_paths_missing"]),
        "layout_n_placed_components": int(layout["n_placed_components"]),
        "layout_n_rotated_components": int(layout["n_rotated_components"]),
        "layout_n_copper_pour_zones": int(layout["n_copper_pour_zones"]),
        "layout_n_rf_segments": int(layout["n_rf_segments"]),
        "layout_n_rf_traces": int(layout["n_rf_traces"]),
        "layout_n_rf_vias": int(layout["n_rf_vias"]),
        "layout_copper_pour_in_simulated_copper": bool(layout["copper_pour_in_simulated_copper"]),
        "feat_component_placement_missing": bool(layout["component_placement_missing"]),
        "feat_component_rotation_missing": bool(layout["component_rotation_missing"]),
        "feat_copper_pour_missing": bool(layout["copper_pour_missing"]),
        "feat_rf_copper_paths_missing": bool(layout["rf_copper_paths_missing"]),
        "feat_n_placed_components": int(layout["n_placed_components"]),
        "feat_n_rotated_components": int(layout["n_rotated_components"]),
        "feat_n_copper_pour_zones": int(layout["n_copper_pour_zones"]),
        "feat_n_rf_segments": int(layout["n_rf_segments"]),
        "feat_n_rf_traces": int(layout["n_rf_traces"]),
        "feat_n_rf_vias": int(layout["n_rf_vias"]),
        "feat_copper_pour_in_simulated_copper": bool(layout["copper_pour_in_simulated_copper"]),
    }


def update_sample_features(sample_dir: Path, layout: dict) -> bool:
    feat_p = sample_dir / "features.json"
    if not feat_p.exists():
        return False
    feat = json.loads(feat_p.read_text())
    write_json_atomic(feat_p, apply_layout_to_features(feat, layout))
    return True


def layout_from_features_file(sample_dir: Path) -> dict | None:
    feat_p = sample_dir / "features.json"
    if not feat_p.exists():
        return None
    feat = json.loads(feat_p.read_text())
    if any(key not in feat for key in LAYOUT_OBJECT_KEYS):
        return None
    layout = neural_layout_from_feat(feat)
    layout["component_placement"] = feat.get("component_placement") or []
    layout["component_rotation"] = feat.get("component_rotation") or []
    layout["copper_pour"] = feat.get("copper_pour") or {
        "zones": [],
        "pours": [],
        "n_zones": 0,
        "n_pours": 0,
        "missing": True,
        "source": None,
        "present_in_simulated_copper": False,
        "note": "copper pour record missing from features.json",
    }
    layout["rf_copper_paths"] = feat.get("rf_copper_paths") or {
        "segments": [],
        "traces": [],
        "vias": [],
        "n_segments": 0,
        "n_traces": 0,
        "n_vias": 0,
        "missing": True,
        "source": None,
        "traces_source": None,
    }
    for key in LAYOUT_SCALAR_KEYS:
        if layout.get(key) is None:
            if key.endswith("_missing"):
                layout[key] = True
            elif key == "copper_pour_in_simulated_copper":
                layout[key] = False
            else:
                layout[key] = 0
    return layout


def update_parquet() -> dict:
    if not HF_PARQUET.exists():
        return {"updated": False, "reason": "train.parquet missing"}
    import pandas as pd

    df = pd.read_parquet(HF_PARQUET)
    label_cols = [c for c in df.columns if c.startswith("S") or c.startswith("dS")]
    before = df[label_cols].copy()
    extras = []
    missing = 0
    for sid in df["sample_id"].tolist():
        layout = layout_from_features_file(HF_SAMPLES / sid)
        if layout is None:
            layout = layout_from_features_file(SAMPLES / sid)
        if layout is None:
            missing += 1
            layout = recover_layout(SAMPLES / sid, HF_SAMPLES / sid)
        extras.append(parquet_layout_fields(layout))
    extra_df = pd.DataFrame(extras)
    drop_cols = [c for c in extra_df.columns if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    for col in extra_df.columns:
        df[col] = extra_df[col].values
    after = df[label_cols]
    if not before.equals(after):
        raise RuntimeError("parquet label columns changed; aborting parquet write")
    tmp = HF_PARQUET.with_name(HF_PARQUET.name + ".writing")
    if tmp.exists():
        tmp.unlink()
    # Large pour JSON strings overflow a single Parquet page unless row groups stay small.
    df.to_parquet(tmp, index=False, row_group_size=8)
    os.replace(tmp, HF_PARQUET)
    return {
        "updated": True,
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "missing_layout": missing,
        "added": list(extra_df.columns),
    }


def main() -> None:
    sample_dirs = sorted(p for p in SAMPLES.iterdir() if p.is_dir())
    n_train = 0
    n_hf = 0
    for i, sdir in enumerate(sample_dirs, 1):
        if not (sdir / "features.json").exists():
            continue
        hf_dir = HF_SAMPLES / sdir.name
        layout = recover_layout(sdir, hf_dir if hf_dir.exists() else None)
        if update_sample_features(sdir, layout):
            n_train += 1
        if hf_dir.exists() and update_sample_features(hf_dir, layout):
            n_hf += 1
        if i % 200 == 0:
            print(f"updated {i}/{len(sample_dirs)} zone_cache={len(_ZONE_CACHE)}", flush=True)
    parquet_info = update_parquet()
    print(
        json.dumps(
            {
                "n_training_features": n_train,
                "n_hf_features": n_hf,
                "parquet": parquet_info,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
