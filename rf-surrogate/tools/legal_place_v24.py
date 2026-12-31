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


class PlaceState:
    def __init__(self, graph: dict, movable: list[str], locked: list[str]):
        self.graph = graph
        self.parts = {p["reference"]: p for p in graph["parts"]}
        self.movable = list(movable)
        self.locked = set(locked)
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
        self.has_fp_courtyard = {
            ref: bool((p.get("courtyard") or {}).get("from_fp"))
            or bool((p.get("courtyard") or {}).get("pts"))
            or bool((p.get("courtyard") or {}).get("rings"))
            for ref, p in self.parts.items()
        }
        # Movable parts start inactive so their original poses are unused.
        self.active = set(self.parts) - set(self.movable)
        self._cy_cache: dict[str, tuple[tuple[float, float, float], object]] = {}
        self._outline_pad = self.outline.buffer(0.05)

    def copy_pose(self) -> dict:
        return dict(self.pose)

    def set_pose(self, ref: str, x: float, y: float, rot: float) -> None:
        self.pose[ref] = (x, y, rot)
        self._cy_cache.pop(ref, None)

    def courtyard_of(self, ref: str):
        pose = self.pose[ref]
        cached = self._cy_cache.get(ref)
        if cached is not None and cached[0] == pose:
            return cached[1]
        cy = world_courtyard(self.local[ref], pose[0], pose[1], pose[2])
        self._cy_cache[ref] = (pose, cy)
        return cy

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
            if cb[2] < ob[0] or cb[0] > ob[2] or cb[3] < ob[1] or cb[1] > ob[3]:
                continue
            if not self.has_fp_courtyard.get(ref) or not self.has_fp_courtyard.get(other):
                continue
            # KiCad courtyard DRC flags any positive-area intersection.
            if cy.intersects(oc):
                inter = cy.intersection(oc)
                if (not inter.is_empty) and inter.area > 1e-8:
                    return False
        return True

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
                if ca.intersects(cb):
                    inter = ca.intersection(cb)
                    if (not inter.is_empty) and inter.area > 1e-8:
                        out.append((a, b, float(inter.area)))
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


def random_legal_start(state: PlaceState, rng: random.Random, tries: int = 400) -> bool:
    bbox = state.outline.bounds
    rots = [0.0, 90.0, 180.0, 270.0]
    # Place larger parts first.
    order = sorted(
        state.movable,
        key=lambda r: -(state.local[r].area if state.local[r] is not None else 0),
    )
    for ref in order:
        placed = False
        for _ in range(tries):
            x = rng.uniform(bbox[0] + 1.0, bbox[2] - 1.0)
            y = rng.uniform(bbox[1] + 1.0, bbox[3] - 1.0)
            rot = rng.choice(rots)
            state.set_pose(ref, x, y, rot)
            if state.legal_ref(ref):
                state.active.add(ref)
                placed = True
                break
        if not placed:
            return False
    state.active.update(state.movable)
    return True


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
