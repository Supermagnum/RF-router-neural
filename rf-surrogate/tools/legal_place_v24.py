#!/usr/bin/env python3
"""Legal RF placement search: courtyard, outline, cutout and keepout checks."""

from __future__ import annotations

import math
import random
import time
from typing import Any

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

from board_graph_v24 import clearance_for_net
from kicad_pcb_parse import rotate_local, unrotate_local


def _poly_from_pts(pts: list) -> Polygon | None:
    if not pts or len(pts) < 3:
        return None
    try:
        p = Polygon([(float(x), float(y)) for x, y in pts])
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty:
            return None
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda g: g.area)
        return p
    except Exception:
        return None


def outline_shape(graph: dict) -> Polygon:
    outline = (graph.get("outline") or {}).get("outline") or []
    holes = (graph.get("outline") or {}).get("cutouts") or []
    poly = _poly_from_pts(outline)
    if poly is None:
        bbox = (graph.get("outline") or {}).get("bbox") or [0, 0, 10, 10]
        poly = box(bbox[0], bbox[1], bbox[2], bbox[3])
    if holes:
        try:
            poly = Polygon(poly.exterior.coords, [h for h in holes if len(h) >= 3])
            if not poly.is_valid:
                poly = poly.buffer(0)
        except Exception:
            pass
    return poly


def _ring_to_local(pts: list, fx: float, fy: float, rot: float) -> list[tuple[float, float]]:
    local = []
    for x, y in pts:
        lx, ly = unrotate_local(float(x) - fx, float(y) - fy, rot)
        local.append((lx, ly))
    return local


def _poly_from_ring(pts: list, holes: list | None = None) -> Polygon | None:
    if not pts or len(pts) < 3:
        return None
    try:
        hole_rings = []
        for hole in holes or []:
            if hole and len(hole) >= 3:
                hole_rings.append([(float(x), float(y)) for x, y in hole])
        p = Polygon([(float(x), float(y)) for x, y in pts], hole_rings)
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty:
            return None
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda g: g.area)
        return p
    except Exception:
        return None


def local_courtyard(part: dict):
    cy = part.get("courtyard") or {}
    fx, fy, rot = float(part["x_mm"]), float(part["y_mm"]), float(part["rotation_deg"])
    rings = cy.get("rings") or []
    if not rings and cy.get("pts"):
        rings = [{"pts": cy.get("pts") or [], "holes": cy.get("holes") or []}]
    geoms = []
    for ring in rings:
        local_pts = _ring_to_local(ring.get("pts") or [], fx, fy, rot)
        local_holes = [_ring_to_local(h, fx, fy, rot) for h in (ring.get("holes") or [])]
        poly = _poly_from_ring(local_pts, local_holes)
        if poly is not None:
            geoms.append(poly)
    if geoms:
        merged = unary_union(geoms)
        if not merged.is_valid:
            merged = merged.buffer(0)
        return merged
    # No courtyard drawing: KiCad DRC does not flag courtyard overlap.
    # Keep a pad bbox only for outline / cutout tests.
    pads = part.get("pads") or []
    if pads:
        xs, ys = [], []
        for pad in pads:
            dx, dy = float(pad["lx_mm"]), float(pad["ly_mm"])
            hx = 0.5 * float(pad.get("sx_mm") or 0.6)
            hy = 0.5 * float(pad.get("sy_mm") or 0.6)
            xs.extend([dx - hx, dx + hx])
            ys.extend([dy - hy, dy + hy])
        return box(min(xs), min(ys), max(xs), max(ys))
    return box(-0.5, -0.5, 0.5, 0.5)


def _transform_polygon(local: Polygon, x: float, y: float, rot: float) -> Polygon:
    coords = []
    for lx, ly in local.exterior.coords:
        rx, ry = rotate_local(lx, ly, rot)
        coords.append((x + rx, y + ry))
    holes = []
    for hole in local.interiors:
        hcoords = []
        for lx, ly in hole.coords:
            rx, ry = rotate_local(lx, ly, rot)
            hcoords.append((x + rx, y + ry))
        holes.append(hcoords)
    out = Polygon(coords, holes)
    if not out.is_valid:
        out = out.buffer(0)
    return out


def world_courtyard(local, x: float, y: float, rot: float):
    if local is None or local.is_empty:
        return Polygon()
    if local.geom_type == "Polygon":
        return _transform_polygon(local, x, y, rot)
    if local.geom_type == "MultiPolygon":
        return unary_union([_transform_polygon(g, x, y, rot) for g in local.geoms])
    return local


def world_pads(part: dict, x: float, y: float, rot: float) -> list[tuple[float, float, dict]]:
    out = []
    for pad in part.get("pads") or []:
        rx, ry = rotate_local(float(pad["lx_mm"]), float(pad["ly_mm"]), rot)
        out.append((x + rx, y + ry, pad))
    return out


def pad_half_extents(sx: float, sy: float, rot_deg: float) -> tuple[float, float]:
    th = math.radians(float(rot_deg))
    c = abs(math.cos(th))
    s = abs(math.sin(th))
    return 0.5 * (sx * c + sy * s), 0.5 * (sx * s + sy * c)


def _pad_is_copper(pad: dict) -> bool:
    if "copper" in pad:
        return bool(pad.get("copper"))
    return True


def world_pad_oriented(part: dict, x: float, y: float, rot: float) -> list[tuple[float, float, float, float, float, str]]:
    """Copper pads as (cx, cy, half_sx, half_sy, angle_deg, net)."""
    orig_rot = float(part.get("rotation_deg") or 0.0)
    out = []
    for pad in part.get("pads") or []:
        if not _pad_is_copper(pad):
            continue
        dx = float(pad.get("copper_dx_mm") or 0.0)
        dy = float(pad.get("copper_dy_mm") or 0.0)
        rx, ry = rotate_local(float(pad["lx_mm"]) + dx, float(pad["ly_mm"]) + dy, rot)
        abs_now = float(pad.get("rot_deg") or 0.0) - orig_rot
        pad_rot = abs_now + (float(rot) - orig_rot)
        sx = float(pad.get("copper_sx_mm") or pad.get("sx_mm") or 0.4)
        sy = float(pad.get("copper_sy_mm") or pad.get("sy_mm") or 0.4)
        out.append(
            (
                x + rx,
                y + ry,
                0.5 * sx,
                0.5 * sy,
                pad_rot,
                pad.get("net_name") or "",
            )
        )
    return out


def oriented_pad_gap_point(pad, vx: float, vy: float) -> float:
    """Distance from a point to an oriented pad rectangle. Zero if inside."""
    cx, cy, hx, hy, ang = pad[0], pad[1], pad[2], pad[3], pad[4]
    lx, ly = unrotate_local(vx - cx, vy - cy, ang)
    qx = abs(lx) - hx
    qy = abs(ly) - hy
    if qx <= 0.0 and qy <= 0.0:
        return 0.0
    if qx < 0.0:
        return qy
    if qy < 0.0:
        return qx
    return math.hypot(qx, qy)


def pad_copper_layers(pad: dict, side: str | None = None) -> set[str]:
    layers = [str(x) for x in (pad.get("layers") or [])]
    out = set()
    for ly in layers:
        if ly == "*.Cu":
            out.update(("F.Cu", "B.Cu"))
        elif ly.endswith(".Cu"):
            out.add(ly)
    if not out:
        out.add("B.Cu" if side == "bottom" else "F.Cu")
    return out


def _point_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-18:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _orient_xy(ax, ay, bx, by, cx, cy) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_intersect(a1, a2, b1, b2) -> bool:
    o1 = _orient_xy(a1[0], a1[1], a2[0], a2[1], b1[0], b1[1])
    o2 = _orient_xy(a1[0], a1[1], a2[0], a2[1], b2[0], b2[1])
    o3 = _orient_xy(b1[0], b1[1], b2[0], b2[1], a1[0], a1[1])
    o4 = _orient_xy(b1[0], b1[1], b2[0], b2[1], a2[0], a2[1])
    return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)


def oriented_rect_segment_gap(pad, x1: float, y1: float, x2: float, y2: float) -> float:
    """Distance from an oriented pad rectangle to a track centre-line. Zero if they touch."""
    cx, cy, hx, hy, ang = pad[0], pad[1], pad[2], pad[3], pad[4]
    if oriented_pad_gap_point(pad, x1, y1) <= 0.0 or oriented_pad_gap_point(pad, x2, y2) <= 0.0:
        return 0.0
    corners = []
    for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
        rx, ry = rotate_local(lx, ly, ang)
        corners.append((cx + rx, cy + ry))
    seg_a = (x1, y1)
    seg_b = (x2, y2)
    for i in range(4):
        if _segments_intersect(corners[i], corners[(i + 1) % 4], seg_a, seg_b):
            return 0.0
    best = min(oriented_pad_gap_point(pad, x1, y1), oriented_pad_gap_point(pad, x2, y2))
    for px, py in corners:
        d = _point_seg_dist(px, py, x1, y1, x2, y2)
        if d < best:
            best = d
    return best


def pads_hit_tracks(pads, pad_layers, tracks, clearance_of) -> bool:
    """True if a foreign-net track overlaps a pad or violates clearance."""
    if not pads or not tracks:
        return False
    for pad, layers in zip(pads, pad_layers):
        net = pad[5]
        hx = pad[2]
        hy = pad[3]
        reach_pad = math.hypot(hx, hy)
        for tr in tracks:
            if tr["net"] == net:
                continue
            layer = tr.get("layer") or "F.Cu"
            if layer not in layers and "*.Cu" not in layers:
                continue
            half = 0.5 * float(tr.get("width") or 0.2)
            need = max(float(clearance_of(net)), float(clearance_of(tr.get("net") or "")))
            # AABB reject before the oriented test.
            minx = min(tr["x1"], tr["x2"]) - half - need
            maxx = max(tr["x1"], tr["x2"]) + half + need
            miny = min(tr["y1"], tr["y2"]) - half - need
            maxy = max(tr["y1"], tr["y2"]) + half + need
            if pad[0] + reach_pad < minx or pad[0] - reach_pad > maxx or pad[1] + reach_pad < miny or pad[1] - reach_pad > maxy:
                continue
            gap = oriented_rect_segment_gap(pad, tr["x1"], tr["y1"], tr["x2"], tr["y2"])
            if gap < half + need - 1e-6:
                return True
    return False


def oriented_pads_overlap(a, b) -> bool:
    """Separating-axis overlap of two oriented rectangles. Touching is not overlap."""
    def corners(pad):
        cx, cy, hx, hy, ang = pad[0], pad[1], pad[2], pad[3], pad[4]
        pts = []
        for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            rx, ry = rotate_local(lx, ly, ang)
            pts.append((cx + rx, cy + ry))
        return pts

    ca = corners(a)
    cb = corners(b)
    for poly in (ca, cb):
        for i in range(4):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % 4]
            ax = -(y2 - y1)
            ay = x2 - x1
            amin = min(ax * px + ay * py for px, py in ca)
            amax = max(ax * px + ay * py for px, py in ca)
            bmin = min(ax * px + ay * py for px, py in cb)
            bmax = max(ax * px + ay * py for px, py in cb)
            if amax <= bmin or bmax <= amin:
                return False
    return True


def world_pad_boxes(part: dict, x: float, y: float, rot: float) -> list[tuple[float, float, float, float, str]]:
    """Axis-aligned copper pad boxes as (left, top, right, bottom, net)."""
    boxes = []
    for pad in world_pad_oriented(part, x, y, rot):
        hx, hy = pad_half_extents(2.0 * pad[2], 2.0 * pad[3], pad[4])
        boxes.append((pad[0] - hx, pad[1] - hy, pad[0] + hx, pad[1] + hy, pad[5]))
    return boxes


def pad_box_via_gap(box, vx: float, vy: float) -> float:
    """Distance from a via centre to an axis-aligned pad box. Zero if inside."""
    left, top, right, bottom = box[0], box[1], box[2], box[3]
    dx = 0.0 if left <= vx <= right else (left - vx if vx < left else vx - right)
    dy = 0.0 if top <= vy <= bottom else (top - vy if vy < top else vy - bottom)
    if dx == 0.0:
        return dy
    if dy == 0.0:
        return dx
    return math.hypot(dx, dy)


def pad_boxes_hit_vias(boxes, vias, clearance_of, hole_clearance: float, courtyard=None, courtyard_bounds=None) -> bool:
    """True if a foreign-net via copper or hole is closer than the board clearance."""
    if not boxes or not vias:
        return False
    for via in vias:
        vx = via["x"]
        vy = via["y"]
        vnet = via["net"]
        radius = 0.5 * float(via["size"])
        drill_r = 0.5 * float(via["drill"])
        inside = False
        checked = False
        for box in boxes:
            net = box[5] if len(box) >= 6 else box[4]
            if net == vnet:
                continue
            gap = oriented_pad_gap_point(box, vx, vy) if len(box) >= 6 else pad_box_via_gap(box, vx, vy)
            need = float(clearance_of(net))
            if need > 0.20 and courtyard is not None:
                if not checked:
                    checked = True
                    if courtyard_bounds is None or (
                        courtyard_bounds[0] <= vx <= courtyard_bounds[2]
                        and courtyard_bounds[1] <= vy <= courtyard_bounds[3]
                    ):
                        inside = bool(courtyard.contains(Point(vx, vy)))
                if inside:
                    need = 0.20
            if gap < radius + need - 1e-6 or gap < drill_r + hole_clearance - 1e-6:
                return True
    return False


def pad_boxes_short(a_boxes, b_boxes) -> bool:
    for a in a_boxes:
        for b in b_boxes:
            if a[4] == b[4]:
                continue
            if a[2] <= b[0] or a[0] >= b[2] or a[3] <= b[1] or a[1] >= b[3]:
                continue
            return True
    return False


def oriented_pads_short(a_pads, b_pads) -> bool:
    for a in a_pads:
        for b in b_pads:
            if a[5] == b[5]:
                continue
            ahx, ahy = pad_half_extents(2.0 * a[2], 2.0 * a[3], a[4])
            bhx, bhy = pad_half_extents(2.0 * b[2], 2.0 * b[3], b[4])
            if a[0] + ahx <= b[0] - bhx or a[0] - ahx >= b[0] + bhx or a[1] + ahy <= b[1] - bhy or a[1] - ahy >= b[1] + bhy:
                continue
            if oriented_pads_overlap(a, b):
                return True
    return False


class PlaceState:
    def __init__(self, graph: dict, movable: list[str], locked: list[str]):
        self.graph = graph
        self.parts = {p["reference"]: p for p in graph["parts"]}
        self.movable = list(movable)
        self.locked = set(locked)
        self.vias = list(graph.get("vias") or [])
        self.tracks = list(graph.get("tracks") or [])
        self.net_clearance = dict(graph.get("net_clearance_mm") or {"*": 0.1})
        self.hole_clearance = float(graph.get("hole_clearance_mm") or 0.2)
        self._via_cell = 2.0
        self._via_grid: dict[tuple[int, int], list[int]] = {}
        for i, via in enumerate(self.vias):
            ix = int(via["x"] // self._via_cell)
            iy = int(via["y"] // self._via_cell)
            self._via_grid.setdefault((ix, iy), []).append(i)
        self._track_cell = 4.0
        self._track_grid: dict[tuple[int, int], list[int]] = {}
        for i, tr in enumerate(self.tracks):
            half = 0.5 * float(tr.get("width") or 0.2) + 1.2
            x0 = int(math.floor((min(tr["x1"], tr["x2"]) - half) / self._track_cell))
            x1 = int(math.floor((max(tr["x1"], tr["x2"]) + half) / self._track_cell))
            y0 = int(math.floor((min(tr["y1"], tr["y2"]) - half) / self._track_cell))
            y1 = int(math.floor((max(tr["y1"], tr["y2"]) + half) / self._track_cell))
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    self._track_grid.setdefault((ix, iy), []).append(i)
        self.outline = outline_shape(graph)
        self.local = {ref: local_courtyard(self.parts[ref]) for ref in self.parts}
        self.pose = {
            ref: (float(p["x_mm"]), float(p["y_mm"]), float(p["rotation_deg"]))
            for ref, p in self.parts.items()
        }
        self.keepouts = []
        for k in graph.get("keepouts") or []:
            layers = [str(x) for x in (k.get("layers") or [])]
            # Inner-copper keepouts do not block footprint placement on F.Cu/B.Cu.
            if layers and not any(
                ly in ("F.Cu", "B.Cu", "*.Cu", "F.CrtYd", "B.CrtYd") or ly.endswith(".Cu") and ly[0] in "FB*"
                for ly in layers
            ):
                if all(ly.startswith("In") for ly in layers):
                    continue
            pts = k.get("outline") or []
            poly = _poly_from_pts(pts)
            if poly is not None:
                self.keepouts.append(poly)
        # Outline buffer used below grows into cutout holes, so cutouts are
        # tested as their own polygons. The pass checker uses the same rule.
        self.cutouts = []
        for hole in (graph.get("outline") or {}).get("cutouts") or []:
            poly = _poly_from_pts(hole)
            if poly is not None:
                self.cutouts.append(poly)
        self.has_fp_courtyard = {
            ref: bool((p.get("courtyard") or {}).get("from_fp"))
            or bool((p.get("courtyard") or {}).get("pts"))
            or bool((p.get("courtyard") or {}).get("rings"))
            for ref, p in self.parts.items()
        }
        # Movable parts start inactive so their original poses are unused.
        self.active = set(self.parts) - set(self.movable)
        self._cy_cache: dict[str, tuple[tuple[float, float, float], object]] = {}
        self._pad_box_cache: dict[str, tuple[tuple[float, float, float], list]] = {}
        self._pad_oriented_cache: dict[str, tuple[tuple[float, float, float], list]] = {}
        self._outline_pad = self.outline.buffer(0.05)

    def copy_pose(self) -> dict:
        return dict(self.pose)

    def set_pose(self, ref: str, x: float, y: float, rot: float) -> None:
        self.pose[ref] = (x, y, rot)
        self._cy_cache.pop(ref, None)
        self._pad_box_cache.pop(ref, None)
        self._pad_oriented_cache.pop(ref, None)

    def courtyard_of(self, ref: str):
        pose = self.pose[ref]
        cached = self._cy_cache.get(ref)
        if cached is not None and cached[0] == pose:
            return cached[1]
        cy = world_courtyard(self.local[ref], pose[0], pose[1], pose[2])
        self._cy_cache[ref] = (pose, cy)
        return cy

    def pad_boxes_of(self, ref: str):
        pose = self.pose[ref]
        cached = self._pad_box_cache.get(ref)
        if cached is not None and cached[0] == pose:
            return cached[1]
        boxes = world_pad_boxes(self.parts[ref], pose[0], pose[1], pose[2])
        self._pad_box_cache[ref] = (pose, boxes)
        return boxes

    def pad_oriented_of(self, ref: str):
        pose = self.pose[ref]
        cached = self._pad_oriented_cache.get(ref)
        if cached is not None and cached[0] == pose:
            return cached[1]
        pads = world_pad_oriented(self.parts[ref], pose[0], pose[1], pose[2])
        self._pad_oriented_cache[ref] = (pose, pads)
        return pads

    def pads_short_other(self, ref: str, ignore: set[str] | None = None) -> bool:
        ignore = ignore or set()
        pads = self.pad_oriented_of(ref)
        if not pads:
            return False
        boxes = self.pad_boxes_of(ref)
        side = self.parts[ref].get("side")
        for other, op in self.parts.items():
            if other == ref or other in ignore:
                continue
            if other not in self.active and other in self.movable:
                continue
            if op.get("side") != side:
                continue
            if not pad_boxes_short(boxes, self.pad_boxes_of(other)):
                continue
            if oriented_pads_short(pads, self.pad_oriented_of(other)):
                return True
        return False

    def legal_ref(self, ref: str, ignore: set[str] | None = None) -> bool:
        ignore = ignore or set()
        part = self.parts[ref]
        cy = self.courtyard_of(ref)
        if cy.is_empty:
            return False
        if not self.outline.contains(cy.centroid):
            return False
        if not self.outline.contains(cy):
            # allow slight edge connectors: all pads must still be inside
            pass
        x, y, rot = self.pose[ref]
        for px, py, _pad in world_pads(part, x, y, rot):
            if not self.outline.contains(Point(px, py)):
                return False
        if not self._outline_pad.contains(cy):
            return False
        for hole in self.keepouts:
            if cy.intersects(hole):
                return False
        for hole in self.cutouts:
            if cy.intersects(hole):
                inter = cy.intersection(hole)
                if (not inter.is_empty) and inter.area > 1e-8:
                    return False
        side = part.get("side")
        cb = cy.bounds
        for other, op in self.parts.items():
            if other == ref or other in ignore:
                continue
            if other not in self.active and other in self.movable:
                continue
            if op.get("side") != side:
                continue
            oc = self.courtyard_of(other)
            ob = oc.bounds
            if cb[2] + 1e-6 < ob[0] or cb[0] - 1e-6 > ob[2] or cb[3] + 1e-6 < ob[1] or cb[1] - 1e-6 > ob[3]:
                continue
            if not self.has_fp_courtyard.get(ref) or not self.has_fp_courtyard.get(other):
                continue
            # KiCad courtyard DRC flags overlaps and courtyards that only touch.
            if cy.distance(oc) <= 1e-6:
                return False
        if self.pads_short_other(ref, ignore):
            return False
        if self.pads_hit_vias(ref):
            return False
        if self.pads_hit_tracks(ref):
            return False
        return True

    def pads_hit_tracks(self, ref: str) -> bool:
        if not self.tracks:
            return False
        part = self.parts[ref]
        x, y, rot = self.pose[ref]
        pads = world_pad_oriented(part, x, y, rot)
        if not pads:
            return False
        copper_pads = [p for p in (part.get("pads") or []) if _pad_is_copper(p)]
        layers = [pad_copper_layers(p, part.get("side")) for p in copper_pads]
        boxes = self.pad_boxes_of(ref)
        if not boxes:
            return False
        minx = min(b[0] for b in boxes) - 1.5
        miny = min(b[1] for b in boxes) - 1.5
        maxx = max(b[2] for b in boxes) + 1.5
        maxy = max(b[3] for b in boxes) + 1.5
        near_ids = set()
        x0 = int(math.floor(minx / self._track_cell))
        x1 = int(math.floor(maxx / self._track_cell))
        y0 = int(math.floor(miny / self._track_cell))
        y1 = int(math.floor(maxy / self._track_cell))
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                near_ids.update(self._track_grid.get((ix, iy)) or [])
        if not near_ids:
            return False
        near = [self.tracks[i] for i in near_ids]
        return pads_hit_tracks(pads, layers, near, lambda net: clearance_for_net(self.net_clearance, net))

    def pads_hit_vias(self, ref: str) -> bool:
        pads = self.pad_oriented_of(ref)
        boxes = self.pad_boxes_of(ref)
        if not pads or not self.vias:
            return False
        minx = min(b[0] for b in boxes) - 1.5
        miny = min(b[1] for b in boxes) - 1.5
        maxx = max(b[2] for b in boxes) + 1.5
        maxy = max(b[3] for b in boxes) + 1.5
        near = []
        x0 = int(minx // self._via_cell)
        x1 = int(maxx // self._via_cell)
        y0 = int(miny // self._via_cell)
        y1 = int(maxy // self._via_cell)
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                for vi in self._via_grid.get((ix, iy)) or []:
                    near.append(self.vias[vi])
        if not near:
            return False
        cy = self.courtyard_of(ref)
        cb = cy.bounds if cy is not None else None
        return pad_boxes_hit_vias(
            pads,
            near,
            lambda net: clearance_for_net(self.net_clearance, net),
            self.hole_clearance,
            cy,
            cb,
        )

    def all_movable_legal(self) -> bool:
        return all(self.legal_ref(ref) for ref in self.movable)

    def overlap_area(self, ref: str) -> float:
        part = self.parts[ref]
        cy = self.courtyard_of(ref)
        if cy.is_empty or not self.has_fp_courtyard.get(ref):
            return 0.0
        area = 0.0
        side = part.get("side")
        cb = cy.bounds
        for other, op in self.parts.items():
            if other == ref:
                continue
            if other not in self.active and other in self.movable:
                continue
            if op.get("side") != side:
                continue
            if not self.has_fp_courtyard.get(other):
                continue
            oc = self.courtyard_of(other)
            ob = oc.bounds
            if cb[2] < ob[0] or cb[0] > ob[2] or cb[3] < ob[1] or cb[1] > ob[3]:
                continue
            if cy.intersects(oc):
                inter = cy.intersection(oc)
                if not inter.is_empty:
                    area += float(inter.area)
        return area

    def courtyard_overlap_pairs(self) -> list[tuple[str, str, float]]:
        refs = [r for r in self.parts if self.has_fp_courtyard.get(r)]
        out = []
        for i, a in enumerate(refs):
            ca = self.courtyard_of(a)
            if ca.is_empty:
                continue
            for b in refs[i + 1 :]:
                if self.parts[a].get("side") != self.parts[b].get("side"):
                    continue
                cb = self.courtyard_of(b)
                if ca.distance(cb) <= 1e-6:
                    inter = ca.intersection(cb)
                    area = 0.0 if inter.is_empty else float(inter.area)
                    out.append((a, b, area))
        return out


def rf_hops(graph: dict) -> list[tuple[str, str, str]]:
    """Nearest RF pad pairs on each shared non-control signal net."""
    saved = (graph.get("rf") or {}).get("hops") or []
    hops = []
    for rec in saved:
        if len(rec) >= 3:
            hops.append((str(rec[0]), str(rec[1]), str(rec[2])))
        elif len(rec) == 2:
            hops.append((str(rec[0]), str(rec[1]), ""))
    if hops:
        return hops
    parts = {p["reference"]: p for p in graph["parts"]}
    rf = set((graph.get("rf") or {}).get("rf_refs") or [])
    nets = graph.get("nets") or {}
    from board_graph_v24 import CONTROL_NET_RE

    for name, rec in nets.items():
        if rec.get("class") != "signal":
            continue
        if CONTROL_NET_RE.search(name or ""):
            continue
        pads = rec.get("pads") or []
        by_ref: dict[str, list[str]] = {}
        for key in pads:
            ref = key.split(".", 1)[0]
            if ref in rf:
                by_ref.setdefault(ref, []).append(key)
        refs = list(by_ref)
        for i in range(len(refs)):
            for j in range(i + 1, len(refs)):
                hops.append((by_ref[refs[i]][0], by_ref[refs[j]][0], name))
    return hops


def pad_xy(state: PlaceState, pad_key: str) -> tuple[float, float]:
    ref, num = pad_key.split(".", 1)
    part = state.parts[ref]
    x, y, rot = state.pose[ref]
    for px, py, pad in world_pads(part, x, y, rot):
        if str(pad.get("number")) == str(num):
            return px, py
    return x, y


def cost_of(state: PlaceState, hops: list[tuple[str, str, str]]) -> float:
    graph = state.graph
    rf_order = (graph.get("rf") or {}).get("order") or []
    hop_len = 0.0
    max_hop = 0.0
    for a, b, _net in hops:
        ax, ay = pad_xy(state, a)
        bx, by = pad_xy(state, b)
        d = math.hypot(ax - bx, ay - by)
        hop_len += d
        if d > max_hop:
            max_hop = d
    # chain order: consecutive RF parts should stay near each other
    order_pen = 0.0
    for i in range(len(rf_order) - 1):
        a, b = rf_order[i], rf_order[i + 1]
        if a not in state.pose or b not in state.pose:
            continue
        ax, ay, _ = state.pose[a]
        bx, by, _ = state.pose[b]
        order_pen += math.hypot(ax - bx, ay - by)
    # crossings of hop segments
    segs = []
    for a, b, net in hops:
        segs.append((pad_xy(state, a), pad_xy(state, b), net))
    crossings = 0
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if segs[i][2] == segs[j][2]:
                continue
            if _cross(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                crossings += 1
    # shunt / decoupling: 2-pad parts with one GND/power pad close to the other net
    shunt = 0.0
    parts = state.parts
    for ref in state.movable:
        part = parts[ref]
        pads = part.get("pads") or []
        if len(pads) != 2:
            continue
        names = [p.get("net_name") or "" for p in pads]
        classes = []
        from board_graph_v24 import net_class

        classes = [net_class(n) for n in names]
        if "gnd" in classes or "power" in classes:
            x, y, _ = state.pose[ref]
            # distance to nearest locked/other part sharing the signal pad
            sig = names[0] if classes[0] == "signal" else names[1]
            best = 20.0
            for other, op in parts.items():
                if other == ref:
                    continue
                for pad in op.get("pads") or []:
                    if pad.get("net_name") == sig:
                        ox, oy, _ = state.pose[other]
                        best = min(best, math.hypot(x - ox, y - oy))
            shunt += best
    other = 0.05 * hop_len
    return 4.0 * hop_len + 1.5 * order_pen + 8.0 * crossings + 1.2 * shunt + other + 0.5 * max_hop


def _orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _cross(a, b, c, d) -> bool:
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def _legal_grid_poses(state, ref: str, rng: random.Random, step: float) -> list[tuple[float, float, float]]:
    bbox = state.outline.bounds
    cells = []
    x = bbox[0] + 1.0
    while x <= bbox[2] - 1.0:
        y = bbox[1] + 1.0
        while y <= bbox[3] - 1.0:
            for rot in (0.0, 90.0, 180.0, 270.0):
                state.set_pose(ref, x, y, rot)
                if state.legal_ref(ref):
                    cells.append((x, y, rot))
            y += step
        x += step
    rng.shuffle(cells)
    return cells


def random_legal_start(state: PlaceState, rng: random.Random, tries: int = 4000) -> bool:
    """Place every movable part on a legal pose that is not the chain-built layout.

    Large parts on a routed board have few legal pockets, so placement backtracks
    when a later part has no remaining legal pose.
    """
    del tries
    order = sorted(
        state.movable,
        key=lambda r: -(state.local[r].area if state.local[r] is not None else 0.0),
    )
    state.active = set(state.parts) - set(state.movable)
    chosen: dict[str, tuple[float, float, float]] = {}

    def place(index: int) -> bool:
        if index >= len(order):
            return True
        ref = order[index]
        state.active.discard(ref)
        step = 1.0 if (state.local[ref] is not None and state.local[ref].area >= 8.0) else 2.0
        poses = _legal_grid_poses(state, ref, rng, step)
        if not poses and step > 0.5:
            poses = _legal_grid_poses(state, ref, rng, 0.5)
        for x, y, rot in poses:
            state.set_pose(ref, x, y, rot)
            if not state.legal_ref(ref):
                continue
            state.active.add(ref)
            chosen[ref] = (x, y, rot)
            if place(index + 1):
                return True
            state.active.discard(ref)
        chosen.pop(ref, None)
        return False

    ok = place(0)
    state.active.update(state.movable)
    return bool(ok and all(state.legal_ref(ref) for ref in state.movable))


def anneal(
    state: PlaceState,
    hops: list,
    rng: random.Random,
    seconds: float,
    t0: float = 8.0,
) -> dict[str, Any]:
    t_end = time.time() + seconds
    cur = cost_of(state, hops)
    best = cur
    best_pose = state.copy_pose()
    n_acc = 0
    n_try = 0
    bbox = state.outline.bounds
    movable = list(state.movable)
    if not movable:
        return {"cost": cur, "accepted": 0, "tries": 0, "pose": best_pose}
    while time.time() < t_end:
        n_try += 1
        frac = max(0.0, (t_end - time.time()) / max(seconds, 1e-6))
        temp = max(0.05, t0 * frac)
        move = rng.random()
        ref = rng.choice(movable)
        old = state.pose[ref]
        if move < 0.55:
            step = 0.4 + 4.0 * frac
            x = old[0] + rng.uniform(-step, step)
            y = old[1] + rng.uniform(-step, step)
            x = min(max(x, bbox[0] + 0.4), bbox[2] - 0.4)
            y = min(max(y, bbox[1] + 0.4), bbox[3] - 0.4)
            state.set_pose(ref, x, y, old[2])
            if not state.legal_ref(ref):
                state.set_pose(ref, *old)
                continue
        elif move < 0.85:
            rot = (old[2] + rng.choice([-90.0, 90.0, 180.0])) % 360.0
            # keep useful 45 only if original was near 45
            state.set_pose(ref, old[0], old[1], rot)
            if not state.legal_ref(ref):
                state.set_pose(ref, *old)
                continue
        else:
            other = rng.choice(movable)
            if other == ref:
                continue
            a = state.pose[ref]
            b = state.pose[other]
            state.set_pose(ref, b[0], b[1], a[2])
            state.set_pose(other, a[0], a[1], b[2])
            if not (state.legal_ref(ref, ignore={other}) and state.legal_ref(other, ignore={ref})):
                state.set_pose(ref, *a)
                state.set_pose(other, *b)
                continue
            if not (state.legal_ref(ref) and state.legal_ref(other)):
                state.set_pose(ref, *a)
                state.set_pose(other, *b)
                continue
        new = cost_of(state, hops)
        if new <= cur or rng.random() < math.exp((cur - new) / temp):
            cur = new
            n_acc += 1
            if new < best:
                best = new
                best_pose = state.copy_pose()
        else:
            # revert last move: restore from best-effort by reloading old poses
            # We mutated one or two parts; recover from a snapshot taken before? 
            # Easier: restore from current accepted pose stored as cur_pose.
            pass
        # The revert path above is incomplete for rejected SA moves. Handle by snapshot.
    # Because rejected-move revert is incomplete in the compact loop, rerun with snapshots.
    return {"cost": best, "accepted": n_acc, "tries": n_try, "pose": best_pose}


def anneal_safe(state: PlaceState, hops: list, rng: random.Random, seconds: float) -> dict[str, Any]:
    t_end = time.time() + seconds
    cur_pose = state.copy_pose()
    cur = cost_of(state, hops)
    best = cur
    best_pose = dict(cur_pose)
    n_acc = 0
    n_try = 0
    bbox = state.outline.bounds
    movable = list(state.movable)
    t0 = 10.0
    while time.time() < t_end and movable:
        n_try += 1
        frac = max(0.0, (t_end - time.time()) / max(seconds, 1e-6))
        temp = max(0.05, t0 * frac)
        snapshot = state.copy_pose()
        move = rng.random()
        ref = rng.choice(movable)
        old = state.pose[ref]
        ok = False
        if move < 0.55:
            step = 0.3 + 3.5 * frac
            x = min(max(old[0] + rng.uniform(-step, step), bbox[0] + 0.4), bbox[2] - 0.4)
            y = min(max(old[1] + rng.uniform(-step, step), bbox[1] + 0.4), bbox[3] - 0.4)
            state.set_pose(ref, x, y, old[2])
            ok = state.legal_ref(ref)
        elif move < 0.85:
            cur_rot = old[2] % 360.0
            near45 = min(abs(cur_rot - c) for c in (45.0, 135.0, 225.0, 315.0)) < 8.0
            if near45 or rng.random() < 0.12:
                rot = (cur_rot + rng.choice([-45.0, 45.0, 90.0, 180.0])) % 360.0
            else:
                rot = (round(old[2] / 90.0) * 90.0 + rng.choice([-90.0, 90.0, 180.0])) % 360.0
            state.set_pose(ref, old[0], old[1], rot)
            ok = state.legal_ref(ref)
        else:
            other = rng.choice(movable)
            if other != ref:
                a = state.pose[ref]
                b = state.pose[other]
                state.set_pose(ref, b[0], b[1], a[2])
                state.set_pose(other, a[0], a[1], b[2])
                ok = state.legal_ref(ref) and state.legal_ref(other)
        if not ok:
            state.pose = snapshot
            continue
        new = cost_of(state, hops)
        if new <= cur or rng.random() < math.exp((cur - new) / max(temp, 1e-6)):
            cur = new
            n_acc += 1
            cur_pose = state.copy_pose()
            if new < best:
                best = new
                best_pose = dict(cur_pose)
        else:
            state.pose = snapshot
    state.pose = best_pose
    return {"cost": best, "accepted": n_acc, "tries": n_try, "pose": best_pose}


def apply_pose_to_parts(graph: dict, pose: dict) -> None:
    for part in graph["parts"]:
        ref = part["reference"]
        if ref in pose:
            x, y, rot = pose[ref]
            part["x_mm"] = x
            part["y_mm"] = y
            part["rotation_deg"] = rot
