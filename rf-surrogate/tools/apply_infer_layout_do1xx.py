#!/usr/bin/env python3
"""Apply v22_layout inference to the do1xx before-routing board and check DRC.

Runs infer_layout() from infer_layout_v22.py, writes the inferred placement,
rotation, copper pour, and RF copper onto a copy of the before-routing KiCad
board, assigns nets, then runs kicad-cli connectivity and DRC checks.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pcbnew

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "tools"))

from infer_layout_v22 import DO1XX_BEFORE, infer_layout, parts_from_pcb  # noqa: E402
from layout_v22 import outline_from_pcb  # noqa: E402

OUT_DIR = ROOT / "out" / "v22_layout" / "do1xx_applied"
SRC_PRO = DO1XX_BEFORE.with_name("sawfilter-mini-3030-open.kicad_pro")
PCB_NAME = "sawfilter-mini-3030-open.inferred.kicad_pcb"
MIN_TRACK_MM = 0.2
MIN_VIA_MM = 0.6
MIN_DRILL_MM = 0.3
EDGE_CLEAR_MM = 0.3
NET_CLEAR_MM = 0.25
BOARD_OUTLINE = (93.0, 95.0, 107.0, 105.0)


def nm(mm: float) -> int:
    return int(pcbnew.FromMM(float(mm)))


def to_mm(v: int) -> float:
    return float(v) / 1e6


def vec(x_mm: float, y_mm: float) -> pcbnew.VECTOR2I:
    return pcbnew.VECTOR2I(nm(x_mm), nm(y_mm))


def pos_mm(item) -> tuple[float, float]:
    p = item.GetPosition()
    return to_mm(p.x), to_mm(p.y)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def copy_source_board(dst_pcb: Path) -> None:
    dst_pcb.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DO1XX_BEFORE, dst_pcb)
    if SRC_PRO.exists():
        shutil.copy2(SRC_PRO, dst_pcb.with_suffix(".kicad_pro"))


def board_bbox_mm(board: pcbnew.BOARD) -> tuple[float, float, float, float]:
    box = board.GetBoardEdgesBoundingBox()
    return to_mm(box.GetLeft()), to_mm(box.GetTop()), to_mm(box.GetRight()), to_mm(box.GetBottom())


def courtyard(fp: pcbnew.FOOTPRINT):
    return fp.GetCourtyard(pcbnew.F_CrtYd)


def courtyards_overlap(a: pcbnew.FOOTPRINT, b: pcbnew.FOOTPRINT) -> bool:
    ca = courtyard(a)
    cb = courtyard(b)
    if ca is None or cb is None or ca.OutlineCount() == 0 or cb.OutlineCount() == 0:
        return False
    return bool(ca.Collide(cb))


def apply_placement(board: pcbnew.BOARD, layout: dict) -> list[dict]:
    by_ref = {fp.GetReference(): fp for fp in board.GetFootprints()}
    applied = []
    rot_by_ref = {r["reference"]: float(r["rotation_deg"]) for r in layout.get("component_rotation") or []}
    for part in layout.get("component_placement") or []:
        ref = part["reference"]
        fp = by_ref.get(ref)
        if fp is None:
            raise KeyError(f"missing footprint {ref}")
        x = float(part["x_mm"])
        y = float(part["y_mm"])
        rot = float(rot_by_ref.get(ref, part.get("rotation_deg") or 0.0))
        fp.SetPosition(vec(x, y))
        fp.SetOrientationDegrees(rot)
        applied.append({"reference": ref, "x_mm": x, "y_mm": y, "rotation_deg": rot})
    return applied


def pad_span(fp: pcbnew.FOOTPRINT) -> tuple[float, float, float, float]:
    lefts, tops, rights, bottoms = [], [], [], []
    for pad in fp.Pads():
        bb = pad.GetBoundingBox()
        lefts.append(to_mm(bb.GetLeft()))
        tops.append(to_mm(bb.GetTop()))
        rights.append(to_mm(bb.GetRight()))
        bottoms.append(to_mm(bb.GetBottom()))
    return min(lefts), min(tops), max(rights), max(bottoms)


def pad_edge_shift(fp: pcbnew.FOOTPRINT, bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    xmin, ymin, xmax, ymax = bbox
    left, top, right, bottom = pad_span(fp)
    dx = dy = 0.0
    if left < xmin + EDGE_CLEAR_MM:
        dx = (xmin + EDGE_CLEAR_MM) - left
    if right + dx > xmax - EDGE_CLEAR_MM:
        dx += (xmax - EDGE_CLEAR_MM) - (right + dx)
    if top < ymin + EDGE_CLEAR_MM:
        dy = (ymin + EDGE_CLEAR_MM) - top
    if bottom + dy > ymax - EDGE_CLEAR_MM:
        dy += (ymax - EDGE_CLEAR_MM) - (bottom + dy)
    return dx, dy


def fit_rotation_for_edge(fp: pcbnew.FOOTPRINT, bbox: tuple[float, float, float, float]) -> float:
    xmin, ymin, xmax, ymax = bbox
    max_w = (xmax - xmin) - 2.0 * EDGE_CLEAR_MM
    max_h = (ymax - ymin) - 2.0 * EDGE_CLEAR_MM
    rot0 = float(fp.GetOrientationDegrees())
    left, top, right, bottom = pad_span(fp)
    if (right - left) <= max_w + 1e-6 and (bottom - top) <= max_h + 1e-6:
        return rot0
    target = round(rot0 / 90.0) * 90.0
    for i in range(1, 901):
        rot = rot0 + (target - rot0) * (i / 900.0)
        fp.SetOrientationDegrees(rot)
        left, top, right, bottom = pad_span(fp)
        if (right - left) <= max_w + 1e-6 and (bottom - top) <= max_h + 1e-6:
            return rot
    fp.SetOrientationDegrees(target)
    return float(target)


def pads_clear_edge(fp: pcbnew.FOOTPRINT, bbox: tuple[float, float, float, float]) -> bool:
    dx, dy = pad_edge_shift(fp, bbox)
    return abs(dx) < 1e-6 and abs(dy) < 1e-6


def try_move(fp: pcbnew.FOOTPRINT, dx: float, dy: float, bbox: tuple[float, float, float, float]) -> bool:
    x, y = pos_mm(fp)
    fp.SetPosition(vec(x + dx, y + dy))
    if pads_clear_edge(fp, bbox):
        return True
    fp.SetPosition(vec(x, y))
    return False


def remaining_overlaps(fps: list) -> list[list[str]]:
    remaining = []
    for i, a in enumerate(fps):
        for b in fps[i + 1 :]:
            if courtyards_overlap(a, b):
                remaining.append([a.GetReference(), b.GetReference()])
    return remaining


def pack_courtyards(fps: list, bbox: tuple[float, float, float, float]) -> bool:
    moved = False
    for _ in range(40):
        changed = False
        for fp in fps:
            dx, dy = pad_edge_shift(fp, bbox)
            if abs(dx) > 1e-6 or abs(dy) > 1e-6:
                x, y = pos_mm(fp)
                fp.SetPosition(vec(x + dx, y + dy))
                changed = True
        ordered = sorted(fps, key=lambda fp: pos_mm(fp)[0])
        for i in range(1, len(ordered)):
            guard = 0
            while courtyards_overlap(ordered[i - 1], ordered[i]) and guard < 240:
                if try_move(ordered[i], 0.05, 0.0, bbox):
                    changed = True
                    guard += 1
                    continue
                saved = [pos_mm(fp) for fp in ordered[:i]]
                ok = True
                for fp in ordered[:i]:
                    if not try_move(fp, -0.05, 0.0, bbox):
                        ok = False
                        break
                if not ok:
                    for fp, (x, y) in zip(ordered[:i], saved):
                        fp.SetPosition(vec(x, y))
                    break
                changed = True
                guard += 1
        if not changed:
            break
        moved = True
    return moved


def nudge_rotations_toward_orthogonal(fps: list, step_deg: float = 0.5) -> bool:
    moved = False
    for fp in fps:
        rot = float(fp.GetOrientationDegrees())
        target = round(rot / 90.0) * 90.0
        if abs(target - rot) < 1e-6:
            continue
        delta = step_deg if target > rot else -step_deg
        if abs(target - rot) < step_deg:
            fp.SetOrientationDegrees(target)
        else:
            fp.SetOrientationDegrees(rot + delta)
        moved = True
    return moved


def legalize_placement(board: pcbnew.BOARD, bbox: tuple[float, float, float, float]) -> dict:
    fps = list(board.GetFootprints())
    inferred_rot = {fp.GetReference(): float(fp.GetOrientationDegrees()) for fp in fps}
    moved = False
    for fp in fps:
        before = float(fp.GetOrientationDegrees())
        after = fit_rotation_for_edge(fp, bbox)
        if abs(after - before) > 1e-6:
            moved = True
    if pack_courtyards(fps, bbox):
        moved = True
    for _ in range(40):
        if not remaining_overlaps(fps):
            break
        if not nudge_rotations_toward_orthogonal(fps):
            break
        for fp in fps:
            fit_rotation_for_edge(fp, bbox)
        pack_courtyards(fps, bbox)
        moved = True
    rotation_adjustments = []
    for fp in fps:
        after = float(fp.GetOrientationDegrees())
        before = inferred_rot[fp.GetReference()]
        if abs(after - before) > 1e-6:
            rotation_adjustments.append(
                {
                    "reference": fp.GetReference(),
                    "inferred_rotation_deg": before,
                    "applied_rotation_deg": after,
                }
            )
    placed = []
    for fp in fps:
        x, y = pos_mm(fp)
        placed.append(
            {
                "reference": fp.GetReference(),
                "x_mm": x,
                "y_mm": y,
                "rotation_deg": float(fp.GetOrientationDegrees()),
            }
        )
    return {
        "legalized": moved,
        "rotation_adjustments": rotation_adjustments,
        "remaining_courtyard_overlaps": remaining_overlaps(fps),
        "placement": placed,
    }


def top_copper_zones(board: pcbnew.BOARD) -> list:
    out = []
    for zone in board.Zones():
        parent = zone.GetParentFootprint() if hasattr(zone, "GetParentFootprint") else None
        if parent is None and not zone.GetIsRuleArea():
            out.append(zone)
    return out


def remove_top_copper(board: pcbnew.BOARD) -> None:
    for item in list(board.GetTracks()):
        board.Remove(item)


def clip_outline(
    outline: list, bbox: tuple[float, float, float, float]
) -> list[tuple[float, float]]:
    xmin, ymin, xmax, ymax = bbox
    xs = [float(p[0]) for p in outline]
    ys = [float(p[1]) for p in outline]
    x0 = min(max(min(xs), xmin), xmax)
    x1 = min(max(max(xs), xmin), xmax)
    y0 = min(max(min(ys), ymin), ymax)
    y1 = min(max(max(ys), ymin), ymax)
    if x1 - x0 < 1.0 or y1 - y0 < 1.0:
        x0, y0, x1, y1 = xmin, ymin, xmax, ymax
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def rewrite_zone(zone, net, layer: int, outline: list[tuple[float, float]]) -> None:
    zone.SetNet(net)
    zone.SetLayer(layer)
    zone.SetLocalClearance(nm(0.5))
    zone.SetMinThickness(nm(0.25))
    zone.SetPadConnection(pcbnew.ZONE_CONNECTION_THERMAL)
    zone.SetThermalReliefGap(nm(0.5))
    zone.SetThermalReliefSpokeWidth(nm(0.5))
    if hasattr(zone, "UnFill"):
        zone.UnFill()
    zone.SetNeedRefill(True)
    pts = zone.Outline()
    pts.RemoveAllContours()
    pts.NewOutline()
    for x, y in outline:
        pts.Append(nm(x), nm(y))


def apply_copper_pour(board: pcbnew.BOARD, layout: dict, bbox: tuple[float, float, float, float]) -> dict:
    gnd = board.FindNet("GND")
    if gnd is None:
        raise RuntimeError("GND net missing")
    pours = (layout.get("copper_pour") or {}).get("pours") or (layout.get("copper_pour") or {}).get("zones") or []
    existing = top_copper_zones(board)
    if not existing:
        raise RuntimeError("before-routing board has no copper pour zones to rewrite")
    targets = []
    if not pours:
        outline = clip_outline([[bbox[0], bbox[1]], [bbox[2], bbox[3]]], bbox)
        targets = [(pcbnew.F_Cu, "F.Cu", outline), (pcbnew.B_Cu, "B.Cu", outline)]
        fallback = True
    else:
        fallback = False
        for pour in pours:
            layers = pour.get("layers") or ["F.Cu"]
            outline = clip_outline(pour.get("outline") or [], bbox)
            for layer_name in layers:
                layer = pcbnew.B_Cu if str(layer_name).startswith("B") else pcbnew.F_Cu
                targets.append((layer, layer_name, outline))
    written = []
    for i, zone in enumerate(existing):
        layer, layer_name, outline = targets[min(i, len(targets) - 1)]
        rewrite_zone(zone, gnd, layer, outline)
        written.append({"layer": layer_name, "net_name": "GND", "outline": outline})
    if len(targets) > len(existing):
        raise RuntimeError("inferred pour count exceeds existing board zones")
    return {"n_pours": len(written), "pours": written, "fallback_full_board": fallback}


def rf_pad_map(board: pcbnew.BOARD) -> dict[str, list]:
    nets: dict[str, list] = {}
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            name = pad.GetNetname() or ""
            if not name or name == "GND":
                continue
            nets.setdefault(name, []).append(pad)
    return nets


def pad_xy(pad) -> tuple[float, float]:
    p = pad.GetPosition()
    return to_mm(p.x), to_mm(p.y)


def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def assign_segments_to_nets(segments: list[dict], rf_nets: dict[str, list]) -> list[dict]:
    unused = set(rf_nets)
    assigned = []
    scored = []
    for i, seg in enumerate(segments):
        mx = 0.5 * (float(seg["x1_mm"]) + float(seg["x2_mm"]))
        my = 0.5 * (float(seg["y1_mm"]) + float(seg["y2_mm"]))
        for net_name, pads in rf_nets.items():
            d = min(dist((mx, my), pad_xy(p)) for p in pads)
            scored.append((d, i, net_name))
    scored.sort()
    used_seg = set()
    mapping: dict[int, str] = {}
    for d, i, net_name in scored:
        if i in used_seg or net_name not in unused:
            continue
        mapping[i] = net_name
        used_seg.add(i)
        unused.remove(net_name)
        if not unused:
            break
    leftover_nets = list(unused)
    for i, seg in enumerate(segments):
        rec = dict(seg)
        if i in mapping:
            rec["net_name"] = mapping[i]
        elif leftover_nets:
            rec["net_name"] = leftover_nets.pop(0)
        else:
            rec["net_name"] = min(
                rf_nets,
                key=lambda n: min(
                    dist(
                        (
                            0.5 * (float(seg["x1_mm"]) + float(seg["x2_mm"])),
                            0.5 * (float(seg["y1_mm"]) + float(seg["y2_mm"])),
                        ),
                        pad_xy(p),
                    )
                    for p in rf_nets[n]
                ),
            )
        rec["net_assigned_by"] = "nearest_rf_pad_after_inference"
        assigned.append(rec)
    return assigned


def dist_point_aabb(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    left, top, right, bottom = box
    dx = 0.0 if left <= px <= right else min(abs(px - left), abs(px - right))
    dy = 0.0 if top <= py <= bottom else min(abs(py - top), abs(py - bottom))
    if left <= px <= right and top <= py <= bottom:
        return 0.0
    if left <= px <= right:
        return dy
    if top <= py <= bottom:
        return dx
    return math.hypot(dx, dy)


def dist_seg_aabb(a: tuple[float, float], b: tuple[float, float], box: tuple[float, float, float, float]) -> float:
    best = min(dist_point_aabb(a[0], a[1], box), dist_point_aabb(b[0], b[1], box))
    for i in range(1, 24):
        t = i / 24.0
        px = a[0] + t * (b[0] - a[0])
        py = a[1] + t * (b[1] - a[1])
        best = min(best, dist_point_aabb(px, py, box))
    return best


def foreign_pad_boxes(board: pcbnew.BOARD, net_name: str) -> list[tuple[float, float, float, float]]:
    boxes = []
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            if (pad.GetNetname() or "") == net_name:
                continue
            bb = pad.GetBoundingBox()
            boxes.append((to_mm(bb.GetLeft()), to_mm(bb.GetTop()), to_mm(bb.GetRight()), to_mm(bb.GetBottom())))
    return boxes


def path_clear(
    points: list[tuple[float, float]],
    width: float,
    boxes: list[tuple[float, float, float, float]],
    bbox: tuple[float, float, float, float],
) -> bool:
    xmin, ymin, xmax, ymax = bbox
    half = 0.5 * width
    for a, b in zip(points[:-1], points[1:]):
        for px, py in (a, b):
            if px - half < xmin + EDGE_CLEAR_MM or px + half > xmax - EDGE_CLEAR_MM:
                return False
            if py - half < ymin + EDGE_CLEAR_MM or py + half > ymax - EDGE_CLEAR_MM:
                return False
        for box in boxes:
            if dist_seg_aabb(a, b, box) < half + NET_CLEAR_MM:
                return False
    return True


def choose_rf_path(
    start: tuple[float, float],
    end: tuple[float, float],
    width: float,
    boxes: list[tuple[float, float, float, float]],
    bbox: tuple[float, float, float, float],
) -> tuple[list[tuple[float, float]], float]:
    candidates = [
        [start, end],
        [start, (end[0], start[1]), end],
        [start, (start[0], end[1]), end],
        [start, (start[0], start[1] - 0.6), (end[0], start[1] - 0.6), end],
        [start, (start[0], start[1] + 0.6), (end[0], start[1] + 0.6), end],
    ]
    for w in (width, max(MIN_TRACK_MM, width), MIN_TRACK_MM):
        for pts in candidates:
            cleaned = [pts[0]]
            for pt in pts[1:]:
                if dist(cleaned[-1], pt) >= 0.01:
                    cleaned.append(pt)
            if path_clear(cleaned, w, boxes, bbox):
                return cleaned, w
    return [start, end], MIN_TRACK_MM


def add_track(board: pcbnew.BOARD, start: tuple[float, float], end: tuple[float, float], width: float, net) -> pcbnew.PCB_TRACK:
    tr = pcbnew.PCB_TRACK(board)
    tr.SetStart(vec(*start))
    tr.SetEnd(vec(*end))
    tr.SetWidth(nm(width))
    tr.SetLayer(pcbnew.F_Cu)
    tr.SetNet(net)
    board.Add(tr)
    return tr


def apply_rf_paths(board: pcbnew.BOARD, layout: dict) -> dict:
    rf_nets = rf_pad_map(board)
    segs = list((layout.get("rf_copper_paths") or {}).get("segments") or [])
    assigned = assign_segments_to_nets(segs, rf_nets) if rf_nets else []
    width_by_net = {}
    inferred_by_net = {}
    for rec in assigned:
        width_by_net[rec["net_name"]] = max(MIN_TRACK_MM, float(rec.get("width_mm") or MIN_TRACK_MM))
        inferred_by_net[rec["net_name"]] = rec
    generated = []
    for net_name, pads in rf_nets.items():
        if len(pads) < 2:
            continue
        net = board.FindNet(net_name)
        if net is None:
            raise RuntimeError(f"missing net {net_name}")
        ordered = sorted(pads, key=lambda p: pad_xy(p)[0])
        width = width_by_net.get(net_name, 0.3)
        rec = inferred_by_net.get(net_name)
        # Keep the inferred segment as the path source, then snap endpoints to the
        # two pads of the assigned net so the generated copper is connected.
        start = pad_xy(ordered[0])
        end = pad_xy(ordered[-1])
        points, width = choose_rf_path(start, end, width, foreign_pad_boxes(board, net_name), BOARD_OUTLINE)
        for p0, p1 in zip(points[:-1], points[1:]):
            add_track(board, p0, p1, width, net)
            generated.append(
                {
                    "x1_mm": p0[0],
                    "y1_mm": p0[1],
                    "x2_mm": p1[0],
                    "y2_mm": p1[1],
                    "width_mm": width,
                    "layer": "F.Cu",
                    "net_name": net_name,
                    "net": int(net.GetNetCode()),
                    "inferred_segment": None
                    if rec is None
                    else {
                        "x1_mm": rec["x1_mm"],
                        "y1_mm": rec["y1_mm"],
                        "x2_mm": rec["x2_mm"],
                        "y2_mm": rec["y2_mm"],
                        "width_mm": rec["width_mm"],
                    },
                }
            )
    return {
        "inferred_segments_with_nets": assigned,
        "generated_segments": generated,
        "rf_nets": {k: len(v) for k, v in rf_nets.items()},
    }


def pad_obstacles(board: pcbnew.BOARD) -> list[tuple[tuple[float, float, float, float], str]]:
    out = []
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            bb = pad.GetBoundingBox()
            box = (to_mm(bb.GetLeft()), to_mm(bb.GetTop()), to_mm(bb.GetRight()), to_mm(bb.GetBottom()))
            out.append((box, pad.GetNetname() or ""))
    return out


def track_obstacles(board: pcbnew.BOARD) -> list[tuple[tuple[float, float], tuple[float, float], float, str]]:
    out = []
    for item in board.GetTracks():
        if item.Type() == pcbnew.PCB_VIA_T:
            continue
        a = (to_mm(item.GetStart().x), to_mm(item.GetStart().y))
        b = (to_mm(item.GetEnd().x), to_mm(item.GetEnd().y))
        out.append((a, b, 0.5 * to_mm(item.GetWidth()), item.GetNetname() or ""))
    return out


def dist_point_seg(p, a, b) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return dist(p, a)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return dist(p, (ax + t * vx, ay + t * vy))


def via_in_connector_courtyard(board: pcbnew.BOARD, x: float, y: float) -> bool:
    pt = vec(x, y)
    for fp in board.GetFootprints():
        ref = fp.GetReference() or ""
        if not ref.startswith("J"):
            continue
        cy = courtyard(fp)
        if cy is None or cy.OutlineCount() == 0:
            continue
        try:
            if cy.Contains(pt) or cy.Collide(pt):
                return True
        except Exception:
            bb = cy.BBox()
            if to_mm(bb.GetLeft()) <= x <= to_mm(bb.GetRight()) and to_mm(bb.GetTop()) <= y <= to_mm(bb.GetBottom()):
                return True
    return False


def via_legal(
    board: pcbnew.BOARD,
    x: float,
    y: float,
    size: float,
    bbox: tuple[float, float, float, float],
    pads,
    tracks,
    vias: list[tuple[float, float, float]],
) -> bool:
    xmin, ymin, xmax, ymax = bbox
    r = 0.5 * size
    if x - r < xmin + EDGE_CLEAR_MM or x + r > xmax - EDGE_CLEAR_MM:
        return False
    if y - r < ymin + EDGE_CLEAR_MM or y + r > ymax - EDGE_CLEAR_MM:
        return False
    if via_in_connector_courtyard(board, x, y):
        return False
    for box, net_name in pads:
        need = r + (0.05 if net_name == "GND" else NET_CLEAR_MM)
        if dist_point_aabb(x, y, box) < need:
            return False
    for a, b, hw, net_name in tracks:
        need = r + hw + (0.05 if net_name == "GND" else NET_CLEAR_MM)
        if dist_point_seg((x, y), a, b) < need:
            return False
    for vx, vy, vs in vias:
        if dist((x, y), (vx, vy)) < r + 0.5 * vs + 0.25:
            return False
    return True


def place_via(board, x, y, size, drill, net) -> None:
    via = pcbnew.PCB_VIA(board)
    via.SetPosition(vec(x, y))
    via.SetWidth(nm(size))
    via.SetDrill(nm(drill))
    via.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
    via.SetNet(net)
    board.Add(via)


def apply_vias(board: pcbnew.BOARD, layout: dict, bbox: tuple[float, float, float, float]) -> dict:
    gnd = board.FindNet("GND")
    pads = pad_obstacles(board)
    tracks = track_obstacles(board)
    placed = []
    occupied: list[tuple[float, float, float]] = []
    inferred = list((layout.get("rf_copper_paths") or {}).get("vias") or [])
    xmin, ymin, xmax, ymax = bbox
    for via in inferred:
        size = max(MIN_VIA_MM, float(via.get("size_mm") or MIN_VIA_MM))
        drill = max(MIN_DRILL_MM, float(via.get("drill_mm") or MIN_DRILL_MM))
        x0 = float(via["x_mm"])
        y0 = float(via["y_mm"])
        chosen = None
        for radius in [i * 0.15 for i in range(0, 40)]:
            steps = 1 if radius == 0 else 16
            for k in range(steps):
                ang = 0.0 if radius == 0 else (2.0 * math.pi * k / steps)
                x = min(max(x0 + radius * math.cos(ang), xmin + EDGE_CLEAR_MM + 0.5 * size), xmax - EDGE_CLEAR_MM - 0.5 * size)
                y = min(max(y0 + radius * math.sin(ang), ymin + EDGE_CLEAR_MM + 0.5 * size), ymax - EDGE_CLEAR_MM - 0.5 * size)
                if via_legal(board, x, y, size, bbox, pads, tracks, occupied):
                    chosen = (x, y)
                    break
            if chosen:
                break
        if chosen is None:
            step = 0.25
            x = xmin + EDGE_CLEAR_MM + 0.5 * size
            while chosen is None and x <= xmax - EDGE_CLEAR_MM - 0.5 * size:
                y = ymin + EDGE_CLEAR_MM + 0.5 * size
                while y <= ymax - EDGE_CLEAR_MM - 0.5 * size:
                    if via_legal(board, x, y, size, bbox, pads, tracks, occupied):
                        chosen = (x, y)
                        break
                    y += step
                x += step
        if chosen is None:
            continue
        place_via(board, chosen[0], chosen[1], size, drill, gnd)
        occupied.append((chosen[0], chosen[1], size))
        placed.append(
            {
                "inferred_x_mm": x0,
                "inferred_y_mm": y0,
                "x_mm": chosen[0],
                "y_mm": chosen[1],
                "size_mm": size,
                "drill_mm": drill,
                "net_name": "GND",
                "net": int(gnd.GetNetCode()),
                "relocated": dist((x0, y0), chosen) > 1e-6,
            }
        )
    return {"n_vias": len(placed), "vias": placed}


def fill_zones(board: pcbnew.BOARD) -> None:
    filler = pcbnew.ZONE_FILLER(board)
    filler.Fill(board.Zones())


def run_drc(pcb: Path, report: Path) -> dict:
    cmd = [
        "kicad-cli",
        "pcb",
        "drc",
        "--refill-zones",
        "--format",
        "json",
        "--severity-all",
        "--output",
        str(report),
        str(pcb),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    data = json.loads(report.read_text()) if report.exists() else {}
    violations = data.get("violations") or []
    unconnected = data.get("unconnected_items") or []
    errors = [v for v in violations if str(v.get("severity") or "").lower() == "error"]
    warnings = [v for v in violations if str(v.get("severity") or "").lower() == "warning"]
    return {
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": (proc.stdout or "").strip(),
        "stderr": (proc.stderr or "").strip(),
        "n_violations": len(violations),
        "n_errors": len(errors),
        "n_warnings": len(warnings),
        "n_unconnected": len(unconnected),
        "errors": [
            {"type": v.get("type"), "description": v.get("description"), "severity": v.get("severity")}
            for v in errors
        ],
        "warnings": [
            {"type": v.get("type"), "description": v.get("description"), "severity": v.get("severity")}
            for v in warnings
        ],
        "unconnected_items": [
            {"type": u.get("type"), "description": u.get("description")} for u in unconnected
        ],
        "connectivity_pass": len(unconnected) == 0,
        "drc_pass": len(errors) == 0,
    }


def generated_copper_nets(board: pcbnew.BOARD) -> dict:
    segs = []
    vias = []
    for item in board.GetTracks():
        if item.Type() == pcbnew.PCB_VIA_T:
            x, y = pos_mm(item)
            vias.append({"x_mm": x, "y_mm": y, "net_name": item.GetNetname(), "net": int(item.GetNetCode())})
        else:
            segs.append(
                {
                    "x1_mm": to_mm(item.GetStart().x),
                    "y1_mm": to_mm(item.GetStart().y),
                    "x2_mm": to_mm(item.GetEnd().x),
                    "y2_mm": to_mm(item.GetEnd().y),
                    "net_name": item.GetNetname(),
                    "net": int(item.GetNetCode()),
                    "width_mm": to_mm(item.GetWidth()),
                }
            )
    zones = []
    for zone in board.Zones():
        parent = zone.GetParentFootprint() if hasattr(zone, "GetParentFootprint") else None
        if parent is None and not zone.GetIsRuleArea():
            zones.append(
                {
                    "layer": "B.Cu" if zone.IsOnLayer(pcbnew.B_Cu) else "F.Cu",
                    "net_name": zone.GetNetname(),
                    "net": int(zone.GetNetCode()),
                }
            )
    netless_segs = [s for s in segs if not s.get("net_name")]
    netless_vias = [v for v in vias if not v.get("net_name")]
    netless_zones = [z for z in zones if not z.get("net_name")]
    return {
        "segments": segs,
        "vias": vias,
        "zones": zones,
        "n_netless_segments": len(netless_segs),
        "n_netless_vias": len(netless_vias),
        "n_netless_zones": len(netless_zones),
    }


def main() -> None:
    if not DO1XX_BEFORE.exists():
        raise SystemExit(f"missing before-routing board: {DO1XX_BEFORE}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pcb_path = OUT_DIR / PCB_NAME
    copy_source_board(pcb_path)

    parts = parts_from_pcb(DO1XX_BEFORE)
    outline = outline_from_pcb(DO1XX_BEFORE)
    layout = infer_layout(parts, outline, band="UHF")
    layout["pcb"] = str(DO1XX_BEFORE.relative_to(REPO))
    write_json(OUT_DIR / "inferred_layout.json", layout)

    inferred_netless = [
        s
        for s in ((layout.get("rf_copper_paths") or {}).get("segments") or [])
        if not s.get("net_name")
    ]

    board = pcbnew.LoadBoard(str(pcb_path))
    inferred_applied = apply_placement(board, layout)
    bbox = BOARD_OUTLINE
    legal = legalize_placement(board, bbox)
    remove_top_copper(board)
    pour_meta = apply_copper_pour(board, layout, bbox)
    rf_meta = apply_rf_paths(board, layout)
    via_meta = apply_vias(board, layout, bbox)
    fill_zones(board)
    board.BuildConnectivity()
    pcbnew.SaveBoard(str(pcb_path), board)

    report_path = OUT_DIR / "sawfilter-mini-3030-open.inferred.drc.json"
    drc = run_drc(pcb_path, report_path)

    board = pcbnew.LoadBoard(str(pcb_path))
    board.BuildConnectivity()
    copper = generated_copper_nets(board)
    unconnected_pcbnew = int(board.GetConnectivity().GetUnconnectedCount(True))

    result = {
        "example": "do1xx_sawfilter_mini_open_infer_layout_apply",
        "inference_file": "rf-surrogate/tools/infer_layout_v22.py",
        "inference_function": "infer_layout",
        "source_before_routing": str(DO1XX_BEFORE.relative_to(REPO)),
        "applied_board": str(pcb_path.relative_to(REPO)),
        "drc_report": str(report_path.relative_to(REPO)),
        "inferred_rf_segments_had_net": len(inferred_netless) == 0,
        "n_inferred_rf_segments_without_net": len(inferred_netless),
        "inferred_placement": inferred_applied,
        "applied_placement": legal["placement"],
        "placement_legalized_for_clearance": legal["legalized"],
        "rotation_adjustments": legal.get("rotation_adjustments") or [],
        "remaining_courtyard_overlaps": legal["remaining_courtyard_overlaps"],
        "copper_pour": pour_meta,
        "rf_copper": rf_meta,
        "vias": via_meta,
        "generated_copper_nets": copper,
        "pcbnew_unconnected_count": unconnected_pcbnew,
        "kicad_cli": drc,
        "connectivity_pass": bool(drc["connectivity_pass"] and unconnected_pcbnew == 0),
        "drc_pass": bool(drc["drc_pass"]),
        "pass": bool(
            drc["connectivity_pass"]
            and unconnected_pcbnew == 0
            and drc["drc_pass"]
            and copper["n_netless_segments"] == 0
            and copper["n_netless_vias"] == 0
            and copper["n_netless_zones"] == 0
        ),
    }
    write_json(OUT_DIR / "result.json", result)
    summary = {
        "applied_board": result["applied_board"],
        "result": str((OUT_DIR / "result.json").relative_to(REPO)),
        "connectivity_pass": result["connectivity_pass"],
        "drc_pass": result["drc_pass"],
        "pass": result["pass"],
        "n_unconnected": drc["n_unconnected"],
        "n_drc_errors": drc["n_errors"],
        "n_drc_warnings": drc["n_warnings"],
        "n_netless_segments": copper["n_netless_segments"],
    }
    print(json.dumps(summary, indent=2))
    if not result["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
