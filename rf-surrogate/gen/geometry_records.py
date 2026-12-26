"""Write copper zones, traces, and placed component records for new samples.

Existing completed samples keep their simulated copper. This module is used
by the generators so newly written samples store zones, traces, values,
orientation, and placing without rewriting labels or Touchstone files.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from add_board_components import apply_to_placement  # noqa: E402
from board_components import load_chain_index, recover_sample  # noqa: E402
from kicad_pcb_parse import load_board_from_text  # noqa: E402
from layout_neural_records import apply_layout_to_features, recover_layout  # noqa: E402
from v22_comp_features import COMP_FEATURE_KEYS, component_feature_dict  # noqa: E402

_CHAIN_INDEX: dict | None = None


def chain_index() -> dict:
    global _CHAIN_INDEX
    if _CHAIN_INDEX is None:
        _CHAIN_INDEX = load_chain_index()
    return _CHAIN_INDEX


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def extract_toplevel_blocks(text: str, names: tuple[str, ...]) -> list[str]:
    """Return root-level sexpr blocks whose head atom is in names."""
    blocks: list[str] = []
    i = 0
    n = len(text)
    depth = 0
    in_str = False
    escape = False
    while i < n:
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if ch == "(":
            j = i + 1
            while j < n and text[j] in " \t\n\r":
                j += 1
            k = j
            while k < n and text[k] not in " \t\n\r()":
                k += 1
            atom = text[j:k]
            if depth == 1 and atom in names:
                nest = 0
                p = i
                in_s = False
                esc = False
                while p < n:
                    c = text[p]
                    if in_s:
                        if esc:
                            esc = False
                        elif c == "\\":
                            esc = True
                        elif c == '"':
                            in_s = False
                        p += 1
                        continue
                    if c == '"':
                        in_s = True
                        p += 1
                        continue
                    if c == "(":
                        nest += 1
                    elif c == ")":
                        nest -= 1
                        if nest == 0:
                            p += 1
                            break
                    p += 1
                blocks.append(text[i:p])
                i = p
                continue
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue
        i += 1
    return blocks


def append_before_root_close(text: str, body: str) -> str:
    idx = text.rfind(")")
    if idx < 0:
        raise ValueError("no closing paren")
    extra = body if body.endswith("\n") or not body else body + "\n"
    return text[:idx] + extra + text[idx:]


def restore_source_zones(sample_pcb: Path, source_pcb: Path | None) -> int:
    """Copy source-board zones onto a generated board that no longer has them."""
    if source_pcb is None or not source_pcb.exists() or not sample_pcb.exists():
        return 0
    sample_text = sample_pcb.read_text(encoding="utf-8", errors="replace")
    if extract_toplevel_blocks(sample_text, ("zone",)):
        return len(extract_toplevel_blocks(sample_text, ("zone",)))
    source_text = source_pcb.read_text(encoding="utf-8", errors="replace")
    zones = extract_toplevel_blocks(source_text, ("zone",))
    if not zones:
        return 0
    body = "\n".join(z if z.endswith("\n") else z + "\n" for z in zones)
    sample_pcb.write_text(append_before_root_close(sample_text, body), encoding="utf-8")
    return len(zones)


def load_board_records(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    return load_board_from_text(text, str(path))


def traces_from_board(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        board = load_board_records(path)
    except Exception:
        return []
    out = []
    for seg in board.segments:
        rec = {
            "x1": float(seg["x1"]),
            "y1": float(seg["y1"]),
            "x2": float(seg["x2"]),
            "y2": float(seg["y2"]),
            "width": float(seg.get("width") or 0.0),
            "net": seg.get("net"),
            "kind": "board_trace",
        }
        if seg.get("layer"):
            rec["layer"] = seg["layer"]
        out.append(rec)
    return out


def compact_zone(zone: dict) -> dict:
    filled = zone.get("filled_polygons") or []
    n_filled_pts = sum(len(poly.get("pts") or []) for poly in filled)
    return {
        "net": zone.get("net"),
        "net_name": zone.get("net_name"),
        "layers": zone.get("layers") or [],
        "name": zone.get("name"),
        "keepout": bool(zone.get("keepout")),
        "filled": bool(zone.get("filled")),
        "outline": zone.get("outline") or [],
        "n_outline_pts": int(zone.get("n_outline_pts") or len(zone.get("outline") or [])),
        "n_filled_polygons": len(filled),
        "n_filled_pts": n_filled_pts,
    }


def zones_from_board(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        board = load_board_records(path)
    except Exception:
        return []
    return [compact_zone(z) for z in (board.zones or [])]


def merge_traces(primary: list[dict], extra: list[dict]) -> list[dict]:
    if primary:
        return primary
    return extra


def enrich_generated_sample(
    sdir: Path,
    *,
    source_pcb: Path | None = None,
    restore_zones: bool = True,
) -> dict:
    """Fill placement and route records after the generator writes a sample."""
    place_p = sdir / "placement.json"
    routes_p = sdir / "routes.json"
    feat_p = sdir / "features.json"
    pcb_p = sdir / "board.kicad_pcb"
    if restore_zones:
        restore_source_zones(pcb_p, source_pcb)

    place = json.loads(place_p.read_text()) if place_p.exists() else {}
    routes = json.loads(routes_p.read_text()) if routes_p.exists() else {}
    if source_pcb is not None and "source_pcb" not in place:
        place["source_pcb"] = str(source_pcb)
        write_json(place_p, place)

    recovered = recover_sample(sdir, chain_index(), {})
    place = apply_to_placement(place, recovered)
    write_json(place_p, place)

    recipe_traces = list(routes.get("segments") or [])
    board_traces = traces_from_board(pcb_p)
    traces = merge_traces(recipe_traces, board_traces)
    zones = zones_from_board(pcb_p)
    if not zones and source_pcb is not None:
        zones = zones_from_board(source_pcb)
    routes["segments"] = recipe_traces or traces
    routes["traces"] = traces
    routes["zones"] = zones
    routes["n_traces"] = len(traces)
    routes["n_zones"] = len(zones)
    if not zones:
        routes["zones_note"] = "no copper zones were present on the generated board or source board"
    elif "zones_note" in routes:
        routes.pop("zones_note", None)
    write_json(routes_p, routes)

    if feat_p.exists():
        feat = json.loads(feat_p.read_text())
    else:
        feat = {}
    for k in list(feat):
        if str(k).startswith("comp_") and k not in COMP_FEATURE_KEYS:
            feat.pop(k, None)
    feat.update(component_feature_dict(place))
    feat["n_traces"] = len(traces)
    feat["n_zones"] = len(zones)
    feat["n_placed_components"] = len(place.get("board_components") or [])
    feat = apply_layout_to_features(feat, recover_layout(sdir))
    write_json(feat_p, feat)
    return {
        "n_traces": len(traces),
        "n_zones": len(zones),
        "n_board_components": len(place.get("board_components") or []),
        "n_rf_components": len(place.get("components") or []),
    }


def footprint_sexpr(
    *,
    reference: str,
    value: str,
    footprint: str,
    x: float,
    y: float,
    rot: float,
    layer: str = "F.Cu",
) -> str:
    return (
        f'\t(footprint "{footprint}" (layer "{layer}")\n'
        f"\t\t(at {x:.6f} {y:.6f} {rot:.4f})\n"
        f'\t\t(property "Reference" "{reference}" (at 0 0 0) (layer "F.SilkS") (hide yes))\n'
        f'\t\t(property "Value" "{value}" (at 0 0 0) (layer "F.Fab") (hide yes))\n'
        f"\t)\n"
    )


def rect_zone_sexpr(
    *,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    net_id: int,
    net_name: str,
    layer: str,
    name: str,
) -> str:
    pts = (
        f"(xy {x0:.6f} {y0:.6f}) (xy {x1:.6f} {y0:.6f}) "
        f"(xy {x1:.6f} {y1:.6f}) (xy {x0:.6f} {y1:.6f})"
    )
    return (
        f'\t(zone (net {net_id}) (net_name "{net_name}") (layer "{layer}") (name "{name}")\n'
        f"\t\t(hatch edge 0.5)\n"
        f"\t\t(connect_pads (clearance 0.2))\n"
        f"\t\t(min_thickness 0.25)\n"
        f"\t\t(fill yes (thermal_gap 0.3) (thermal_bridge_width 0.3))\n"
        f"\t\t(polygon (pts {pts}))\n"
        f"\t)\n"
    )
