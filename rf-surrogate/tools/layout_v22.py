"""Shared layout-model features, decoding, and board helpers.

The v22_layout model predicts copper pour, RF copper paths, component
placement, and component rotation from part identities and the board outline.
S-parameter labels are not inputs. The rule placer in train/placer.py is not used.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "v22_layout"
SAMPLES = ROOT / "samples"
HF_PARQUET = ROOT / "out" / "hf_stage" / "data" / "train.parquet"

KINDS = (
    "capacitor",
    "inductor",
    "resistor",
    "ferrite",
    "ic",
    "transistor",
    "diode",
    "connector",
    "filter",
    "crystal",
    "switch",
    "mechanical",
    "other",
)
MAX_SEGMENTS = 9
MAX_VIAS = 12
MAX_POUR_ZONES = 4

PART_FEATURE_KEYS = (
    [f"kind_{k}" for k in KINDS]
    + [
        "rf_path",
        "side_bottom",
        "part_index_frac",
        "n_parts_log1p",
        "board_w_mm",
        "board_h_mm",
        "band_uhf",
        "band_vhf",
    ]
)
SAMPLE_FEATURE_KEYS = (
    [f"kind_frac_{k}" for k in KINDS]
    + [
        "n_parts_log1p",
        "rf_path_frac",
        "bottom_frac",
        "board_w_mm",
        "board_h_mm",
        "band_uhf",
        "band_vhf",
    ]
)
PLACE_TARGETS = ("x_norm", "y_norm", "rot_sin", "rot_cos")
POUR_TARGETS = (
    "n_zones",
    "has_f_cu",
    "has_b_cu",
    "x0_norm",
    "y0_norm",
    "x1_norm",
    "y1_norm",
)
PATH_COUNT_TARGETS = ("n_segments", "n_vias")


def path_seg_targets() -> list[str]:
    keys = []
    for i in range(MAX_SEGMENTS):
        keys.extend(
            [
                f"seg{i}_x1",
                f"seg{i}_y1",
                f"seg{i}_x2",
                f"seg{i}_y2",
                f"seg{i}_w",
            ]
        )
    return keys


def path_via_targets() -> list[str]:
    keys = []
    for i in range(MAX_VIAS):
        keys.extend([f"via{i}_x", f"via{i}_y"])
    return keys


PATH_TARGETS = list(PATH_COUNT_TARGETS) + path_seg_targets() + path_via_targets()

START_RE = re.compile(r"\(start\s+([-\d.]+)\s+([-\d.]+)\)")
END_RE = re.compile(r"\(end\s+([-\d.]+)\s+([-\d.]+)\)")
XY_RE = re.compile(r"\(xy\s+([-\d.]+)\s+([-\d.]+)\)")


def _kind(value: str | None) -> str:
    kind = (value or "other").strip().lower() or "other"
    return kind if kind in KINDS else "other"


def _band_flags(band: str | None) -> tuple[float, float]:
    text = (band or "").upper()
    uhf = 1.0 if "UHF" in text else 0.0
    vhf = 1.0 if "VHF" in text else 0.0
    if uhf == 0.0 and vhf == 0.0:
        uhf = 1.0
    return uhf, vhf


def bbox_from_points(points: list[tuple[float, float]]) -> tuple[float, float, float, float] | None:
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 - x0 < 1e-6 or y1 - y0 < 1e-6:
        return None
    return (x0, y0, x1, y1)


def _iter_sexpr_blocks(text: str, heads: tuple[str, ...]):
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "(":
            i += 1
            continue
        j = i + 1
        while j < n and text[j] in " \t\n\r":
            j += 1
        k = j
        while k < n and text[k] not in " \t\n\r()":
            k += 1
        atom = text[j:k]
        if atom not in heads:
            i += 1
            continue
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
        yield text[i:p]
        i = p


def outline_from_pcb_text(text: str) -> tuple[float, float, float, float] | None:
    points: list[tuple[float, float]] = []
    for block in _iter_sexpr_blocks(text, ("gr_rect", "gr_line", "gr_poly")):
        if "Edge.Cuts" not in block:
            continue
        starts = START_RE.findall(block)
        ends = END_RE.findall(block)
        for x, y in starts + ends:
            points.append((float(x), float(y)))
        for x, y in XY_RE.findall(block):
            points.append((float(x), float(y)))
    return bbox_from_points(points)


def outline_from_pcb(path: Path) -> tuple[float, float, float, float] | None:
    if not path.exists():
        return None
    return outline_from_pcb_text(path.read_text(encoding="utf-8", errors="replace"))


def outline_from_pour(pour: dict) -> tuple[float, float, float, float] | None:
    points: list[tuple[float, float]] = []
    for zone in (pour or {}).get("pours") or (pour or {}).get("zones") or []:
        if not isinstance(zone, dict) or zone.get("keepout"):
            continue
        for pt in zone.get("outline") or []:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                points.append((float(pt[0]), float(pt[1])))
    return bbox_from_points(points)


def fallback_outline(parts: list[dict], pour: dict | None = None) -> tuple[float, float, float, float]:
    pour_box = outline_from_pour(pour or {})
    if pour_box is not None:
        return pour_box
    pts = []
    for part in parts:
        x = part.get("x_mm")
        y = part.get("y_mm")
        if x is None or y is None:
            continue
        pts.append((float(x), float(y)))
    box = bbox_from_points(pts)
    if box is None:
        return (0.0, 0.0, 20.0, 20.0)
    x0, y0, x1, y1 = box
    pad = 2.0
    return (x0 - pad, y0 - pad, x1 + pad, y1 + pad)


def norm_xy(x: float, y: float, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x0, y0, x1, y1 = bbox
    w = max(x1 - x0, 1e-6)
    h = max(y1 - y0, 1e-6)
    return (float(x) - x0) / w, (float(y) - y0) / h


def denorm_xy(xn: float, yn: float, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    x0, y0, x1, y1 = bbox
    w = max(x1 - x0, 1e-6)
    h = max(y1 - y0, 1e-6)
    return x0 + float(xn) * w, y0 + float(yn) * h


def part_identity(part: dict) -> dict:
    return {
        "reference": part.get("reference") or part.get("ref"),
        "footprint": part.get("footprint"),
        "kind": part.get("kind"),
        "value": part.get("value"),
        "rf_path": bool(part.get("rf_path")) if part.get("rf_path") is not None else True,
        "side": part.get("side") or "top",
    }


def part_feature_row(part: dict, index: int, n_parts: int, bbox, band: str | None) -> list[float]:
    kind = _kind(part.get("kind"))
    uhf, vhf = _band_flags(band)
    x0, y0, x1, y1 = bbox
    row = [1.0 if kind == k else 0.0 for k in KINDS]
    row.extend(
        [
            1.0 if part.get("rf_path") else 0.0,
            1.0 if str(part.get("side") or "").lower().startswith("b") else 0.0,
            float(index) / max(n_parts - 1, 1),
            math.log1p(n_parts),
            float(x1 - x0),
            float(y1 - y0),
            uhf,
            vhf,
        ]
    )
    return row


def sample_feature_row(parts: list[dict], bbox, band: str | None) -> list[float]:
    n = max(len(parts), 1)
    counts = {k: 0 for k in KINDS}
    rf = 0
    bottom = 0
    for part in parts:
        counts[_kind(part.get("kind"))] += 1
        if part.get("rf_path"):
            rf += 1
        if str(part.get("side") or "").lower().startswith("b"):
            bottom += 1
    uhf, vhf = _band_flags(band)
    x0, y0, x1, y1 = bbox
    row = [counts[k] / n for k in KINDS]
    row.extend(
        [
            math.log1p(len(parts)),
            rf / n,
            bottom / n,
            float(x1 - x0),
            float(y1 - y0),
            uhf,
            vhf,
        ]
    )
    return row


def placement_targets(part: dict, bbox) -> list[float] | None:
    if part.get("x_mm") is None or part.get("y_mm") is None:
        return None
    xn, yn = norm_xy(float(part["x_mm"]), float(part["y_mm"]), bbox)
    rot = float(part.get("rotation_deg") or 0.0) * math.pi / 180.0
    return [xn, yn, math.sin(rot), math.cos(rot)]


def pour_targets(pour: dict, bbox) -> list[float]:
    zones = [z for z in ((pour or {}).get("pours") or []) if isinstance(z, dict)]
    if not zones:
        zones = [z for z in ((pour or {}).get("zones") or []) if isinstance(z, dict) and not z.get("keepout")]
    layers = set()
    points: list[tuple[float, float]] = []
    for zone in zones:
        for layer in zone.get("layers") or []:
            layers.add(str(layer))
        for pt in zone.get("outline") or []:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                points.append((float(pt[0]), float(pt[1])))
    box = bbox_from_points(points) or bbox
    x0n, y0n = norm_xy(box[0], box[1], bbox)
    x1n, y1n = norm_xy(box[2], box[3], bbox)
    return [
        float(len(zones)),
        1.0 if any("F.Cu" in layer or layer == "F.Cu" for layer in layers) else 0.0,
        1.0 if any("B.Cu" in layer or layer == "B.Cu" for layer in layers) else 0.0,
        x0n,
        y0n,
        x1n,
        y1n,
    ]


def path_targets(paths: dict, bbox) -> list[float]:
    segs = [s for s in ((paths or {}).get("segments") or (paths or {}).get("traces") or []) if isinstance(s, dict)]
    vias = [v for v in ((paths or {}).get("vias") or []) if isinstance(v, dict)]
    row = [float(len(segs)), float(len(vias))]
    for i in range(MAX_SEGMENTS):
        if i < len(segs):
            seg = segs[i]
            x1, y1 = norm_xy(float(seg.get("x1_mm") or 0.0), float(seg.get("y1_mm") or 0.0), bbox)
            x2, y2 = norm_xy(float(seg.get("x2_mm") or 0.0), float(seg.get("y2_mm") or 0.0), bbox)
            width = float(seg.get("width_mm") or 0.3)
            row.extend([x1, y1, x2, y2, width])
        else:
            row.extend([0.0, 0.0, 0.0, 0.0, 0.0])
    for i in range(MAX_VIAS):
        if i < len(vias):
            via = vias[i]
            xn, yn = norm_xy(float(via.get("x_mm") or 0.0), float(via.get("y_mm") or 0.0), bbox)
            row.extend([xn, yn])
        else:
            row.extend([0.0, 0.0])
    return row


def decode_rotation(sin_v: float, cos_v: float) -> float:
    deg = math.degrees(math.atan2(float(sin_v), float(cos_v)))
    if deg < 0:
        deg += 360.0
    return deg


def decode_layout(
    parts: list[dict],
    bbox: tuple[float, float, float, float],
    place_pred: np.ndarray,
    pour_pred: dict[str, float],
    path_pred: dict[str, float],
) -> dict:
    placement = []
    rotation = []
    for i, part in enumerate(parts):
        ident = part_identity(part)
        xn, yn, rs, rc = [float(v) for v in place_pred[i]]
        x_mm, y_mm = denorm_xy(xn, yn, bbox)
        rot = decode_rotation(rs, rc)
        rec = dict(ident)
        rec["x_mm"] = x_mm
        rec["y_mm"] = y_mm
        rec["rotation_deg"] = rot
        placement.append(rec)
        rotation.append({"reference": ident["reference"], "rotation_deg": rot})

    n_zones = max(0, int(round(float(pour_pred["n_zones"]))))
    has_f = float(pour_pred["has_f_cu"]) >= 0.5
    has_b = float(pour_pred["has_b_cu"]) >= 0.5
    x0, y0 = denorm_xy(pour_pred["x0_norm"], pour_pred["y0_norm"], bbox)
    x1, y1 = denorm_xy(pour_pred["x1_norm"], pour_pred["y1_norm"], bbox)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    outline = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    zones = []
    if n_zones > 0:
        layers = []
        if has_f or not has_b:
            layers.append("F.Cu")
        if has_b:
            layers.append("B.Cu")
        n_emit = min(n_zones, MAX_POUR_ZONES)
        for i, layer in enumerate(layers):
            if i >= n_emit and zones:
                break
            zones.append(
                {
                    "net": 0,
                    "net_name": "GND",
                    "layers": [layer],
                    "name": "GND",
                    "keepout": False,
                    "filled": False,
                    "outline": outline,
                    "n_outline_pts": 4,
                    "filled_polygons": [],
                    "n_filled_polygons": 0,
                    "n_filled_pts": 0,
                }
            )
        while len(zones) < n_emit:
            zones.append(dict(zones[0]))
    pours = [z for z in zones if not z.get("keepout")]
    copper_pour = {
        "zones": zones,
        "pours": pours,
        "n_zones": len(zones),
        "n_pours": len(pours),
        "missing": len(pours) == 0,
        "source": "models/v22_layout",
        "present_in_simulated_copper": False,
        "note": "copper pour determined by the v22_layout neural model",
    }

    n_seg = max(0, min(MAX_SEGMENTS, int(round(float(path_pred["n_segments"])))))
    n_via = max(0, min(MAX_VIAS, int(round(float(path_pred["n_vias"])))))
    segments = []
    for i in range(n_seg):
        x1, y1 = denorm_xy(path_pred[f"seg{i}_x1"], path_pred[f"seg{i}_y1"], bbox)
        x2, y2 = denorm_xy(path_pred[f"seg{i}_x2"], path_pred[f"seg{i}_y2"], bbox)
        segments.append(
            {
                "x1_mm": x1,
                "y1_mm": y1,
                "x2_mm": x2,
                "y2_mm": y2,
                "width_mm": max(0.05, float(path_pred[f"seg{i}_w"])),
                "layer": "F.Cu",
                "net": None,
                "net_name": None,
                "kind": "model_trace",
            }
        )
    vias = []
    for i in range(n_via):
        x_mm, y_mm = denorm_xy(path_pred[f"via{i}_x"], path_pred[f"via{i}_y"], bbox)
        vias.append(
            {
                "x_mm": x_mm,
                "y_mm": y_mm,
                "size_mm": 0.6,
                "drill_mm": 0.3,
                "net": 0,
                "layers": ["F.Cu", "B.Cu"],
            }
        )
    rf_copper_paths = {
        "segments": segments,
        "traces": list(segments),
        "vias": vias,
        "n_segments": len(segments),
        "n_traces": len(segments),
        "n_vias": len(vias),
        "missing": not segments and not vias,
        "source": "models/v22_layout",
        "traces_source": "v22_layout model",
    }
    return {
        "component_placement": placement,
        "component_rotation": rotation,
        "copper_pour": copper_pour,
        "rf_copper_paths": rf_copper_paths,
    }


def load_json_field(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        return json.loads(value)
    return value


def load_manifest(model_dir: Path | None = None) -> dict:
    path = Path(model_dir or MODEL_DIR) / "manifest.json"
    return json.loads(path.read_text())
