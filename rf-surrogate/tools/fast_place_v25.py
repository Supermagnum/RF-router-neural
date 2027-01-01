#!/usr/bin/env python3
"""Fast legal RF placement: cached courtyards, AABB index, incremental cost."""

from __future__ import annotations

import math
import random
import time
from typing import Any

import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon
from shapely.prepared import prep

from board_graph_v24 import clearance_for_net, net_class
from kicad_pcb_parse import rotate_local
from legal_place_v24 import (
    PlaceState,
    local_courtyard,
    outline_shape,
    world_courtyard,
    pad_half_extents,
    oriented_pad_gap_point,
    oriented_pads_overlap,
    oriented_rect_segment_gap,
    pad_copper_layers,
    pads_hit_tracks,
)
from search_place_v24 import (
    _cross,
    _shunt_targets,
    chain_built_start,
    connected_pad_targets,
    cost_terms,
    hop_distances,
    mean_hop,
    nearest_legal_pose,
    place_pad_near,
    rf_movable_refs,
)

HOP_W = 10.0
MAX_HOP_W = 2.0
SHUNT_W = 3.0
CROSS_W = 4.0
CORRIDOR_W = 2.5
VIA_ROOM_W = 2.0
TXRX_W = 3.0
PA_RX_W = 4.0
DECAP_W = 2.0
OVERLAP_W = 80.0


def _poly_bounds(poly) -> tuple[float, float, float, float]:
    if poly is None or poly.is_empty:
        return (0.0, 0.0, 0.0, 0.0)
    b = poly.bounds
    return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))


def _aabb_rect(poly) -> bool:
    if poly is None or poly.is_empty or poly.geom_type != "Polygon":
        return False
    coords = list(poly.exterior.coords)
    if len(coords) != 5 or poly.interiors:
        return False
    xs = {round(float(c[0]), 6) for c in coords[:-1]}
    ys = {round(float(c[1]), 6) for c in coords[:-1]}
    return len(xs) == 2 and len(ys) == 2


def _rot90(rot: float) -> bool:
    r = float(rot) % 90.0
    return r < 1e-6 or r > 90.0 - 1e-6


def pad_arrays_short(a: np.ndarray, a_nets: list[str], b: np.ndarray, b_nets: list[str]) -> bool:
    """True if any different-net pad boxes overlap. Touching edges are not a short."""
    na = int(a.shape[0])
    nb = int(b.shape[0])
    if na == 0 or nb == 0:
        return False
    if na * nb <= 24:
        for i in range(na):
            ai = a[i]
            an = a_nets[i]
            for j in range(nb):
                if an == b_nets[j]:
                    continue
                bj = b[j]
                if ai[2] <= bj[0] or ai[0] >= bj[2] or ai[3] <= bj[1] or ai[1] >= bj[3]:
                    continue
                return True
        return False
    overlap = (
        (a[:, 2][:, None] > b[:, 0][None, :])
        & (a[:, 0][:, None] < b[:, 2][None, :])
        & (a[:, 3][:, None] > b[:, 1][None, :])
        & (a[:, 1][:, None] < b[:, 3][None, :])
    )
    if not bool(np.any(overlap)):
        return False
    rows, cols = np.nonzero(overlap)
    for i, j in zip(rows.tolist(), cols.tolist()):
        if a_nets[i] != b_nets[j]:
            return True
    return False


class FastPlaceState:
    """Drop-in faster PlaceState. Full polygon tests, neighbour-only queries."""

    def __init__(self, graph: dict, movable: list[str], locked: list[str]):
        self.graph = graph
        self.parts = {p["reference"]: p for p in graph["parts"]}
        self.refs = list(self.parts)
        self.ref_index = {r: i for i, r in enumerate(self.refs)}
        self.movable = list(movable)
        self.movable_set = set(movable)
        self.locked = set(locked)
        self.outline = outline_shape(graph)
        self._outline_prep = prep(self.outline)
        self._outline_pad = self.outline.buffer(0.05)
        self._outline_pad_prep = prep(self._outline_pad)
        self.local = {ref: local_courtyard(self.parts[ref]) for ref in self.refs}
        self.pose = {
            ref: (float(p["x_mm"]), float(p["y_mm"]), float(p["rotation_deg"]))
            for ref, p in self.parts.items()
        }
        self.cutouts = []
        for hole in (graph.get("outline") or {}).get("cutouts") or []:
            pts = hole or []
            if pts and len(pts) >= 3:
                try:
                    poly = Polygon([(float(x), float(y)) for x, y in pts])
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    if not poly.is_empty:
                        self.cutouts.append(poly)
                except Exception:
                    pass
        self.keepouts = []
        for k in graph.get("keepouts") or []:
            layers = [str(x) for x in (k.get("layers") or [])]
            if layers and not any(
                ly in ("F.Cu", "B.Cu", "*.Cu", "F.CrtYd", "B.CrtYd") or ly.endswith(".Cu") and ly[0] in "FB*"
                for ly in layers
            ):
                if all(ly.startswith("In") for ly in layers):
                    continue
            pts = k.get("outline") or []
            if pts and len(pts) >= 3:
                try:
                    poly = Polygon([(float(x), float(y)) for x, y in pts])
                    if not poly.is_valid:
                        poly = poly.buffer(0)
                    if not poly.is_empty:
                        self.keepouts.append(poly)
                except Exception:
                    pass
        self.has_fp_courtyard = {
            ref: bool((p.get("courtyard") or {}).get("from_fp"))
            or bool((p.get("courtyard") or {}).get("pts"))
            or bool((p.get("courtyard") or {}).get("rings"))
            for ref, p in self.parts.items()
        }
        self._aabb_local = {ref: _aabb_rect(self.local[ref]) for ref in self.refs}
        n = len(self.refs)
        self._cy_aabb = np.zeros(n, dtype=bool)
        ob = self.outline.bounds
        self._outline_bounds = (float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3]))
        self._rect_outline = bool(
            self.outline.area > 0
            and abs(self.outline.area - (ob[2] - ob[0]) * (ob[3] - ob[1])) < 1e-6
        )
        self._fast_outline = (
            (not self.keepouts)
            and (not list(self.outline.interiors))
            and bool(self.outline.equals(self.outline.convex_hull))
        )
        self.side = {ref: p.get("side") for ref, p in self.parts.items()}
        self.active = set(self.parts) - set(self.movable)
        self._cy = [None] * n
        self._world_xy = [None] * n
        self._bounds = np.zeros((n, 4), dtype=np.float64)
        self._bounds_l = [(0.0, 0.0, 0.0, 0.0)] * n
        self._local_xy = {}
        for ref in self.refs:
            loc = self.local[ref]
            if loc is None or loc.is_empty or loc.geom_type != "Polygon":
                self._local_xy[ref] = None
            else:
                self._local_xy[ref] = (
                    np.asarray(loc.exterior.coords, dtype=np.float64),
                    [np.asarray(h.coords, dtype=np.float64) for h in loc.interiors],
                )
        self._pad_xy: dict[str, tuple[float, float]] = {}
        self._pads_world: dict[str, list[tuple[float, float]]] = {ref: [] for ref in self.refs}
        self._pad_xs: dict[str, list[float]] = {ref: [] for ref in self.refs}
        self._pad_ys: dict[str, list[float]] = {ref: [] for ref in self.refs}
        self._pad_boxes: dict[str, list[tuple[float, float, float, float, str]]] = {ref: [] for ref in self.refs}
        self._pad_np: dict[str, np.ndarray | None] = {ref: None for ref in self.refs}
        self._pad_oriented: dict[str, np.ndarray | None] = {ref: None for ref in self.refs}
        self._pad_nets: dict[str, list[str]] = {ref: [] for ref in self.refs}
        self._pad_layers: dict[str, list[set[str]]] = {ref: [] for ref in self.refs}
        self._pad_bounds: dict[str, tuple[float, float, float, float] | None] = {ref: None for ref in self.refs}
        self._pad_keys: dict[str, list[str]] = {ref: [] for ref in self.refs}
        self._pad_local: dict[str, tuple[float, float]] = {}
        self._pad_local_by_ref: dict[str, list[tuple[str, float, float]]] = {ref: [] for ref in self.refs}
        self._pad_geom: dict[str, tuple[list, list, list, list, list] | None] = {}
        for ref, part in self.parts.items():
            pads = part.get("pads") or []
            orig_rot = float(part.get("rotation_deg") or 0.0)
            lx_a = []
            ly_a = []
            sx_a = []
            sy_a = []
            dx_a = []
            dy_a = []
            drot_a = []
            nets = []
            layer_sets = []
            for pad in pads:
                key = f"{ref}.{pad.get('number')}"
                lx = float(pad["lx_mm"])
                ly = float(pad["ly_mm"])
                if key not in self._pad_keys[ref]:
                    self._pad_keys[ref].append(key)
                    self._pad_local[key] = (lx, ly)
                    self._pad_local_by_ref[ref].append((key, lx, ly))
                if pad.get("copper") is False:
                    continue
                lx_a.append(lx)
                ly_a.append(ly)
                dx_a.append(float(pad.get("copper_dx_mm") or 0.0))
                dy_a.append(float(pad.get("copper_dy_mm") or 0.0))
                sx_a.append(float(pad.get("copper_sx_mm") or pad.get("sx_mm") or 0.4))
                sy_a.append(float(pad.get("copper_sy_mm") or pad.get("sy_mm") or 0.4))
                # Parser rot_deg includes an extra footprint angle on KiCad 10.
                abs_now = float(pad.get("rot_deg") or 0.0) - orig_rot
                drot_a.append(abs_now - orig_rot)
                nets.append(pad.get("net_name") or "")
                layer_sets.append(pad_copper_layers(pad, part.get("side")))
            self._pad_nets[ref] = nets
            self._pad_layers[ref] = layer_sets
            if lx_a:
                self._pad_geom[ref] = (lx_a, ly_a, sx_a, sy_a, drot_a, dx_a, dy_a)
                self._pad_np[ref] = np.zeros((len(lx_a), 4), dtype=np.float64)
                self._pad_oriented[ref] = np.zeros((len(lx_a), 5), dtype=np.float64)
            else:
                self._pad_geom[ref] = None
                self._pad_np[ref] = None
                self._pad_oriented[ref] = None
        self.vias = list(graph.get("vias") or [])
        self.tracks = list(graph.get("tracks") or [])
        self.net_clearance = dict(graph.get("net_clearance_mm") or {"*": 0.1})
        self.hole_clearance = float(graph.get("hole_clearance_mm") or 0.2)
        self._via_cell = 2.0
        self._via_grid: dict[tuple[int, int], list[int]] = {}
        self._via_reach = []
        self._via_x = np.array([float(v["x"]) for v in self.vias], dtype=np.float64) if self.vias else np.zeros(0)
        self._via_y = np.array([float(v["y"]) for v in self.vias], dtype=np.float64) if self.vias else np.zeros(0)
        self._via_r = np.array([0.5 * float(v.get("size") or 0.6) for v in self.vias], dtype=np.float64) if self.vias else np.zeros(0)
        self._via_dr = np.array([0.5 * float(v.get("drill") or 0.3) for v in self.vias], dtype=np.float64) if self.vias else np.zeros(0)
        self._via_net = [v.get("net") or "" for v in self.vias]
        for i, via in enumerate(self.vias):
            self._via_reach.append(0.5 * float(via.get("size") or 0.6) + 1.2)
            ix = int(math.floor(float(via["x"]) / self._via_cell))
            iy = int(math.floor(float(via["y"]) / self._via_cell))
            self._via_grid.setdefault((ix, iy), []).append(i)
        self._track_cell = 4.0
        self._track_grid: dict[tuple[int, int], list[int]] = {}
        nt = len(self.tracks)
        self._tr_x1 = np.zeros(nt, dtype=np.float64)
        self._tr_y1 = np.zeros(nt, dtype=np.float64)
        self._tr_x2 = np.zeros(nt, dtype=np.float64)
        self._tr_y2 = np.zeros(nt, dtype=np.float64)
        self._tr_half = np.zeros(nt, dtype=np.float64)
        self._tr_clear = np.zeros(nt, dtype=np.float64)
        self._tr_net = [""] * nt
        self._tr_layer = [""] * nt
        self._tr_minx = np.zeros(nt, dtype=np.float64)
        self._tr_miny = np.zeros(nt, dtype=np.float64)
        self._tr_maxx = np.zeros(nt, dtype=np.float64)
        self._tr_maxy = np.zeros(nt, dtype=np.float64)
        for i, tr in enumerate(self.tracks):
            x1 = float(tr["x1"])
            y1 = float(tr["y1"])
            x2 = float(tr["x2"])
            y2 = float(tr["y2"])
            half = 0.5 * float(tr.get("width") or 0.2)
            net = tr.get("net") or ""
            clear = float(clearance_for_net(self.net_clearance, net))
            self._tr_x1[i] = x1
            self._tr_y1[i] = y1
            self._tr_x2[i] = x2
            self._tr_y2[i] = y2
            self._tr_half[i] = half
            self._tr_clear[i] = clear
            self._tr_net[i] = net
            self._tr_layer[i] = str(tr.get("layer") or "F.Cu")
            pad = half + max(clear, 0.6) + 0.05
            self._tr_minx[i] = min(x1, x2) - pad
            self._tr_miny[i] = min(y1, y2) - pad
            self._tr_maxx[i] = max(x1, x2) + pad
            self._tr_maxy[i] = max(y1, y2) + pad
            grid_half = half + 1.2
            gx0 = int(math.floor((min(x1, x2) - grid_half) / self._track_cell))
            gx1 = int(math.floor((max(x1, x2) + grid_half) / self._track_cell))
            gy0 = int(math.floor((min(y1, y2) - grid_half) / self._track_cell))
            gy1 = int(math.floor((max(y1, y2) + grid_half) / self._track_cell))
            for ix in range(gx0, gx1 + 1):
                for iy in range(gy0, gy1 + 1):
                    self._track_grid.setdefault((ix, iy), []).append(i)
        self._clear_cache: dict[str, float] = {}
        self._cy_hist: dict[str, list[tuple[tuple[float, float, float], object]]] = {ref: [] for ref in self.refs}
        self._cy_prep = [None] * n
        self._cy_bounds = np.zeros((n, 4), dtype=np.float64)
        side_id: dict[object, int] = {}
        codes = []
        for ref in self.refs:
            side = self.side[ref]
            if side not in side_id:
                side_id[side] = len(side_id)
            codes.append(side_id[side])
        self._side_code = np.asarray(codes, dtype=np.int16)
        self._active_mask = np.ones(n, dtype=bool)
        self._active_key = None
        self._overlap_cache: dict[str, float] = {}
        self._overlap_prev_neigh: dict[str, list[str]] = {}
        self.illegal_movable: set[str] = set()
        self._refresh_all()
        self.illegal_movable = {ref for ref in self.movable if not self.legal_ref(ref)}

    def copy_pose(self) -> dict:
        return dict(self.pose)

    def _world_courtyard_fast(self, ref: str, x: float, y: float, rot: float):
        packed = self._local_xy.get(ref)
        if packed is None:
            return world_courtyard(self.local[ref], x, y, rot)
        exterior, holes = packed
        th = math.radians(float(rot))
        c = math.cos(th)
        s = math.sin(th)
        lx = exterior[:, 0]
        ly = exterior[:, 1]
        coords = np.column_stack((x + lx * c + ly * s, y - lx * s + ly * c))
        hole_coords = []
        for hole in holes:
            hx = hole[:, 0]
            hy = hole[:, 1]
            hole_coords.append(np.column_stack((x + hx * c + hy * s, y - hx * s + hy * c)))
        poly = Polygon(coords, hole_coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly

    def _refresh_ref(self, ref: str) -> None:
        i = self.ref_index[ref]
        x, y, rot = self.pose[ref]
        packed = self._local_xy.get(ref)
        th = math.radians(float(rot))
        c = math.cos(th)
        s = math.sin(th)
        if packed is None:
            cy = world_courtyard(self.local[ref], x, y, rot)
            self._cy[i] = cy
            self._world_xy[i] = None
            b = _poly_bounds(cy)
            self._cy_prep[i] = None
        else:
            exterior, holes = packed
            lx = exterior[:, 0]
            ly = exterior[:, 1]
            wx = x + lx * c + ly * s
            wy = y - lx * s + ly * c
            hole_xy = []
            for hole in holes:
                hx = hole[:, 0]
                hy = hole[:, 1]
                hole_xy.append((x + hx * c + hy * s, y - hx * s + hy * c))
            self._world_xy[i] = (wx, wy, hole_xy)
            self._cy[i] = None
            self._cy_prep[i] = None
            b = (float(wx.min()), float(wy.min()), float(wx.max()), float(wy.max()))
        self._cy_bounds[i] = b
        geom = self._pad_geom.get(ref)
        if geom is None:
            self._pad_bounds[ref] = None
            pb = None
        else:
            lx_a, ly_a, sx_a, sy_a, drot_a, dx_a, dy_a = geom
            arr = self._pad_np[ref]
            minx = 1e99
            miny = 1e99
            maxx = -1e99
            maxy = -1e99
            n_pad = len(lx_a)
            for k in range(n_pad):
                lx = lx_a[k] + dx_a[k]
                ly = ly_a[k] + dy_a[k]
                px = x + lx * c + ly * s
                py = y - lx * s + ly * c
                pad_ang = float(rot) + drot_a[k]
                hx, hy = pad_half_extents(sx_a[k], sy_a[k], pad_ang)
                oriented = self._pad_oriented[ref]
                oriented[k, 0] = px
                oriented[k, 1] = py
                oriented[k, 2] = 0.5 * sx_a[k]
                oriented[k, 3] = 0.5 * sy_a[k]
                oriented[k, 4] = pad_ang
                left = px - hx
                top = py - hy
                right = px + hx
                bot = py + hy
                arr[k, 0] = left
                arr[k, 1] = top
                arr[k, 2] = right
                arr[k, 3] = bot
                if left < minx:
                    minx = left
                if top < miny:
                    miny = top
                if right > maxx:
                    maxx = right
                if bot > maxy:
                    maxy = bot
            pb = (minx, miny, maxx, maxy)
            self._pad_bounds[ref] = pb
        if pb is not None:
            if b[2] < b[0] or b[3] < b[1] or (b[0] == 0.0 and b[1] == 0.0 and b[2] == 0.0 and b[3] == 0.0):
                b = pb
            else:
                b = (min(b[0], pb[0]), min(b[1], pb[1]), max(b[2], pb[2]), max(b[3], pb[3]))
        pose = (x, y, rot)
        for old_pose, old_cy in self._cy_hist[ref]:
            if old_pose == pose:
                self._cy[i] = old_cy
                break
        self._bounds[i] = b
        self._bounds_l[i] = b
        self._cy_aabb[i] = bool(self._aabb_local.get(ref)) and _rot90(rot)
        pts = []
        xs = []
        ys = []
        for key, lx, ly in self._pad_local_by_ref[ref]:
            px = x + lx * c + ly * s
            py = y - lx * s + ly * c
            self._pad_xy[key] = (px, py)
            pts.append((px, py))
            xs.append(px)
            ys.append(py)
        self._pads_world[ref] = pts
        self._pad_xs[ref] = xs
        self._pad_ys[ref] = ys

    def _ensure_courtyard(self, ref: str):
        i = self.ref_index[ref]
        cy = self._cy[i]
        if cy is not None:
            return cy
        pose = self.pose[ref]
        for old_pose, old_cy in self._cy_hist[ref]:
            if old_pose == pose:
                self._cy[i] = old_cy
                return old_cy
        packed = self._world_xy[i]
        if packed is None:
            x, y, rot = pose
            cy = world_courtyard(self.local[ref], x, y, rot)
        else:
            wx, wy, hole_xy = packed
            coords = np.column_stack((wx, wy))
            holes = [np.column_stack((hx, hy)) for hx, hy in hole_xy]
            cy = Polygon(coords, holes)
            if not cy.is_valid:
                cy = cy.buffer(0)
        self._cy[i] = cy
        hist = self._cy_hist[ref]
        hist.append((pose, cy))
        if len(hist) > 4:
            hist.pop(0)
        return cy

    def _refresh_all(self) -> None:
        for ref in self.refs:
            self._refresh_ref(ref)

    def set_pose(self, ref: str, x: float, y: float, rot: float) -> None:
        if self._overlap_cache:
            self._overlap_prev_neigh[ref] = self._neighbour_refs(ref)
        self.pose[ref] = (x, y, rot)
        self._refresh_ref(ref)

    def restore_pose(self, pose: dict, refs: list[str] | None = None) -> None:
        if refs is None:
            self.pose = dict(pose)
            self._refresh_all()
            self._overlap_cache = {}
            self._overlap_prev_neigh = {}
            return
        for ref in refs:
            self.pose[ref] = pose[ref]
            self._refresh_ref(ref)

    def snapshot_overlap(self) -> dict[str, float]:
        return dict(self._overlap_cache)

    def restore_overlap(self, snap: dict[str, float]) -> None:
        self._overlap_cache = dict(snap)
        self._overlap_prev_neigh = {}

    def mark_overlap_dirty(self, refs: list[str]) -> None:
        if not self._overlap_cache:
            self._overlap_prev_neigh = {}
            return
        dirty = set(refs)
        for ref in refs:
            dirty.update(self._overlap_prev_neigh.get(ref) or [])
            dirty.update(self._neighbour_refs(ref))
        for other in dirty:
            self._overlap_cache.pop(other, None)
        self._overlap_prev_neigh = {}

    def _sync_active_mask(self) -> None:
        key = (id(self.active), len(self.active), len(self.refs))
        if key == self._active_key:
            return
        self._active_key = key
        n = len(self.refs)
        if len(self.active) == n:
            self._active_mask = np.ones(n, dtype=bool)
            return
        mask = np.ones(n, dtype=bool)
        for j, other in enumerate(self.refs):
            if other not in self.active and other in self.movable_set:
                mask[j] = False
        self._active_mask = mask

    def courtyard_of(self, ref: str):
        return self._ensure_courtyard(ref)

    def pad_xy(self, pad_key: str) -> tuple[float, float]:
        if pad_key in self._pad_xy:
            return self._pad_xy[pad_key]
        ref = pad_key.split(".", 1)[0]
        x, y, _ = self.pose[ref]
        return x, y

    def _neighbour_refs(self, ref: str, ignore: set[str] | None = None) -> list[str]:
        ignore = ignore or set()
        self._sync_active_mask()
        i = self.ref_index[ref]
        b = self._bounds[i]
        ob = self._bounds
        gap = 1e-6
        hit = ~((b[2] + gap < ob[:, 0]) | (b[0] - gap > ob[:, 2]) | (b[3] + gap < ob[:, 1]) | (b[1] - gap > ob[:, 3]))
        hit[i] = False
        hit &= self._side_code == self._side_code[i]
        hit &= self._active_mask
        if ignore:
            for other in ignore:
                j = self.ref_index.get(other)
                if j is not None:
                    hit[j] = False
        idx = np.nonzero(hit)[0]
        self._neigh_idx = idx
        return [self.refs[j] for j in idx.tolist()]

    def legal_ref(self, ref: str, ignore: set[str] | None = None) -> bool:
        ignore = ignore or set()
        part = self.parts[ref]
        i = self.ref_index[ref]
        cb = self._cy_bounds[i]
        use_aabb = bool(self._fast_outline and self._cy_aabb[i] and self.has_fp_courtyard.get(ref))
        cy = None
        if use_aabb:
            if self._rect_outline:
                ob = self._outline_bounds
                if cb[0] < ob[0] - 0.05 or cb[1] < ob[1] - 0.05 or cb[2] > ob[2] + 0.05 or cb[3] > ob[3] + 0.05:
                    return False
            else:
                corners_x = (float(cb[0]), float(cb[2]), float(cb[2]), float(cb[0]))
                corners_y = (float(cb[1]), float(cb[1]), float(cb[3]), float(cb[3]))
                if not bool(np.all(contains_xy(self._outline_pad, corners_x, corners_y))):
                    return False
        else:
            cy = self.courtyard_of(ref)
            if cy is None or cy.is_empty:
                return False
            if not self._outline_prep.contains(cy.centroid):
                return False
        xs = self._pad_xs.get(ref) or []
        if xs:
            if self._rect_outline:
                ob = self._outline_bounds
                ys = self._pad_ys.get(ref) or []
                for px, py in zip(xs, ys):
                    if px < ob[0] or px > ob[2] or py < ob[1] or py > ob[3]:
                        return False
            else:
                inside = contains_xy(self.outline, xs, self._pad_ys.get(ref) or [])
                if not bool(np.all(inside)):
                    return False
        if not use_aabb:
            if not self._outline_pad_prep.contains(cy):
                return False
            for hole in self.keepouts:
                if cy.intersects(hole):
                    return False
        if self.cutouts:
            if cy is None:
                cy = self.courtyard_of(ref)
            for hole in self.cutouts:
                if cy.intersects(hole):
                    inter = cy.intersection(hole)
                    if (not inter.is_empty) and inter.area > 1e-8:
                        return False
        arr = self._pad_np.get(ref)
        nets = self._pad_nets.get(ref) or []
        pb = self._pad_bounds.get(ref)
        has_cy = bool(self.has_fp_courtyard.get(ref))
        self._neighbour_refs(ref, ignore)
        for j in self._neigh_idx.tolist():
            other = self.refs[j]
            if has_cy and self.has_fp_courtyard.get(other):
                j = self.ref_index[other]
                ocb = self._cy_bounds[j]
                if not (cb[2] + 1e-6 < ocb[0] or cb[0] - 1e-6 > ocb[2] or cb[3] + 1e-6 < ocb[1] or cb[1] - 1e-6 > ocb[3]):
                    if use_aabb and self._cy_aabb[j]:
                        ix = min(float(cb[2]), float(ocb[2])) - max(float(cb[0]), float(ocb[0]))
                        iy = min(float(cb[3]), float(ocb[3])) - max(float(cb[1]), float(ocb[1]))
                        # KiCad courtyard DRC also flags courtyards that only touch.
                        if ix >= -1e-6 and iy >= -1e-6:
                            return False
                    else:
                        if cy is None:
                            cy = self.courtyard_of(ref)
                        oc = self.courtyard_of(other)
                        if cy.distance(oc) <= 1e-6:
                            return False
            if arr is None:
                continue
            ob = self._pad_bounds.get(other)
            other_arr = self._pad_np.get(other)
            if pb is None or ob is None or other_arr is None:
                continue
            if pb[2] <= ob[0] or pb[0] >= ob[2] or pb[3] <= ob[1] or pb[1] >= ob[3]:
                continue
            if self._oriented_short(ref, other):
                return False
        if self._pads_hit_vias(ref):
            return False
        if self._pads_hit_tracks(ref):
            return False
        return True

    def _pads_hit_tracks(self, ref: str) -> bool:
        if not self.tracks:
            return False
        oriented = self._pad_oriented.get(ref)
        boxes = self._pad_np.get(ref)
        nets = self._pad_nets.get(ref) or []
        layers = self._pad_layers.get(ref) or []
        pb = self._pad_bounds.get(ref)
        if oriented is None or boxes is None or pb is None:
            return False
        reach = 1.5
        x0 = int(math.floor((pb[0] - reach) / self._track_cell))
        x1 = int(math.floor((pb[2] + reach) / self._track_cell))
        y0 = int(math.floor((pb[1] - reach) / self._track_cell))
        y1 = int(math.floor((pb[3] + reach) / self._track_cell))
        near_ids = []
        seen = set()
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                for ti in self._track_grid.get((ix, iy)) or []:
                    if ti not in seen:
                        seen.add(ti)
                        near_ids.append(ti)
        if not near_ids:
            return False
        tr_minx = self._tr_minx
        tr_miny = self._tr_miny
        tr_maxx = self._tr_maxx
        tr_maxy = self._tr_maxy
        tr_net = self._tr_net
        tr_layer = self._tr_layer
        tr_half = self._tr_half
        tr_clear = self._tr_clear
        tr_x1 = self._tr_x1
        tr_y1 = self._tr_y1
        tr_x2 = self._tr_x2
        tr_y2 = self._tr_y2
        for k in range(oriented.shape[0]):
            net = nets[k] if k < len(nets) else ""
            pad_layers = layers[k] if k < len(layers) else None
            need_pad = self._net_clearance(net)
            left = float(boxes[k, 0])
            top = float(boxes[k, 1])
            right = float(boxes[k, 2])
            bot = float(boxes[k, 3])
            pad = (
                float(oriented[k, 0]),
                float(oriented[k, 1]),
                float(oriented[k, 2]),
                float(oriented[k, 3]),
                float(oriented[k, 4]),
                net,
            )
            for ti in near_ids:
                if tr_net[ti] == net:
                    continue
                if pad_layers is not None and tr_layer[ti] not in pad_layers:
                    continue
                if right < tr_minx[ti] or left > tr_maxx[ti] or bot < tr_miny[ti] or top > tr_maxy[ti]:
                    continue
                half = float(tr_half[ti])
                clear_tr = float(tr_clear[ti])
                need = need_pad if need_pad > clear_tr else clear_tr
                tx1 = float(tr_x1[ti])
                ty1 = float(tr_y1[ti])
                tx2 = float(tr_x2[ti])
                ty2 = float(tr_y2[ti])
                if right < (tx1 if tx1 < tx2 else tx2) - half - need or left > (tx2 if tx2 > tx1 else tx1) + half + need:
                    continue
                if bot < (ty1 if ty1 < ty2 else ty2) - half - need or top > (ty2 if ty2 > ty1 else ty1) + half + need:
                    continue
                gap = oriented_rect_segment_gap(pad, tx1, ty1, tx2, ty2)
                if gap < half + need - 1e-6:
                    return True
        return False

    def _oriented_short(self, ref: str, other: str) -> bool:
        a = self._pad_oriented.get(ref)
        b = self._pad_oriented.get(other)
        a_nets = self._pad_nets.get(ref) or []
        b_nets = self._pad_nets.get(other) or []
        a_box = self._pad_np.get(ref)
        b_box = self._pad_np.get(other)
        if a is None or b is None or a_box is None or b_box is None:
            return False
        for i, an in enumerate(a_nets):
            ai = a_box[i]
            for j, bn in enumerate(b_nets):
                if an == bn:
                    continue
                bj = b_box[j]
                if ai[2] <= bj[0] or ai[0] >= bj[2] or ai[3] <= bj[1] or ai[1] >= bj[3]:
                    continue
                pa = (float(a[i, 0]), float(a[i, 1]), float(a[i, 2]), float(a[i, 3]), float(a[i, 4]), an)
                pb = (float(b[j, 0]), float(b[j, 1]), float(b[j, 2]), float(b[j, 3]), float(b[j, 4]), bn)
                if oriented_pads_overlap(pa, pb):
                    return True
        return False

    def _net_clearance(self, net: str) -> float:
        cached = self._clear_cache.get(net)
        if cached is not None:
            return cached
        val = float(clearance_for_net(self.net_clearance, net))
        self._clear_cache[net] = val
        return val

    def _pads_hit_vias(self, ref: str) -> bool:
        if not self.vias:
            return False
        arr = self._pad_np.get(ref)
        nets = self._pad_nets.get(ref) or []
        pb = self._pad_bounds.get(ref)
        if arr is None or pb is None:
            return False
        reach = 1.5
        x0 = int(math.floor((pb[0] - reach) / self._via_cell))
        x1 = int(math.floor((pb[2] + reach) / self._via_cell))
        y0 = int(math.floor((pb[1] - reach) / self._via_cell))
        y1 = int(math.floor((pb[3] + reach) / self._via_cell))
        near = []
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                near.extend(self._via_grid.get((ix, iy)) or [])
        if not near:
            return False
        i = self.ref_index[ref]
        cb = self._cy_bounds[i]
        cy = None
        hole = self.hole_clearance
        for vi in near:
            vx = float(self._via_x[vi])
            vy = float(self._via_y[vi])
            vnet = self._via_net[vi]
            radius = float(self._via_r[vi])
            drill_r = float(self._via_dr[vi])
            inside = False
            checked_inside = False
            for k, net in enumerate(nets):
                if net == vnet:
                    continue
                oriented = self._pad_oriented.get(ref)
                if oriented is None:
                    continue
                gap = oriented_pad_gap_point(
                    (
                        float(oriented[k, 0]),
                        float(oriented[k, 1]),
                        float(oriented[k, 2]),
                        float(oriented[k, 3]),
                        float(oriented[k, 4]),
                    ),
                    vx,
                    vy,
                )
                need = self._net_clearance(net)
                if need > 0.20:
                    if not checked_inside:
                        checked_inside = True
                        if self._cy_aabb[i] and cb[0] <= vx <= cb[2] and cb[1] <= vy <= cb[3]:
                            inside = True
                        elif not self._cy_aabb[i]:
                            if cb[0] <= vx <= cb[2] and cb[1] <= vy <= cb[3]:
                                if cy is None:
                                    cy = self.courtyard_of(ref)
                                inside = bool(contains_xy(cy, vx, vy))
                    if inside:
                        need = 0.20
                if gap < radius + need - 1e-6 or gap < drill_r + hole - 1e-6:
                    return True
        return False

    def pad_xy_at(self, pad_key: str, x: float, y: float, rot: float) -> tuple[float, float]:
        local = self._pad_local.get(pad_key)
        if local is None:
            return x, y
        th = math.radians(float(rot))
        c = math.cos(th)
        s = math.sin(th)
        return x + local[0] * c + local[1] * s, y - local[0] * s + local[1] * c

    def refresh_illegal(self, refs: list[str] | None = None) -> None:
        todo = refs if refs is not None else list(self.movable)
        for ref in todo:
            if ref not in self.movable_set:
                continue
            if self.legal_ref(ref):
                self.illegal_movable.discard(ref)
            else:
                self.illegal_movable.add(ref)
        # A neighbour of a moved part can become illegal without moving.
        if refs is not None:
            neigh = set()
            for ref in refs:
                neigh.update(self._neighbour_refs(ref))
            for other in neigh:
                if other in self.movable_set:
                    if self.legal_ref(other):
                        self.illegal_movable.discard(other)
                    else:
                        self.illegal_movable.add(other)

    def all_movable_legal(self) -> bool:
        return not self.illegal_movable

    def overlap_area(self, ref: str) -> float:
        cached = self._overlap_cache.get(ref)
        if cached is not None:
            return cached
        if not self.has_fp_courtyard.get(ref):
            self._overlap_cache[ref] = 0.0
            return 0.0
        cy = self.courtyard_of(ref)
        if cy is None or cy.is_empty:
            self._overlap_cache[ref] = 0.0
            return 0.0
        area = 0.0
        cb = self._cy_bounds[self.ref_index[ref]]
        for other in self._neighbour_refs(ref):
            if not self.has_fp_courtyard.get(other):
                continue
            ocb = self._cy_bounds[self.ref_index[other]]
            if cb[2] < ocb[0] or cb[0] > ocb[2] or cb[3] < ocb[1] or cb[1] > ocb[3]:
                continue
            oc = self.courtyard_of(other)
            if cy.intersects(oc):
                inter = cy.intersection(oc)
                if not inter.is_empty:
                    area += float(inter.area)
        self._overlap_cache[ref] = area
        return area

    def courtyard_overlap_pairs(self) -> list[tuple[str, str, float]]:
        refs = [r for r in self.refs if self.has_fp_courtyard.get(r)]
        out = []
        for i, a in enumerate(refs):
            ca = self.courtyard_of(a)
            if ca is None or ca.is_empty:
                continue
            ba = self._bounds[self.ref_index[a]]
            for b in refs[i + 1 :]:
                if self.side[a] != self.side[b]:
                    continue
                bb = self._bounds[self.ref_index[b]]
                if ba[2] + 1e-6 < bb[0] or ba[0] - 1e-6 > bb[2] or ba[3] + 1e-6 < bb[1] or ba[1] - 1e-6 > bb[3]:
                    continue
                cb = self.courtyard_of(b)
                if ca.distance(cb) <= 1e-6:
                    inter = ca.intersection(cb)
                    area = 0.0 if inter.is_empty else float(inter.area)
                    out.append((a, b, area))
        return out


def _pad_extent(part: dict, pad_num: str) -> float:
    for pad in part.get("pads") or []:
        if str(pad.get("number")) == str(pad_num):
            return 0.5 * math.hypot(float(pad.get("sx_mm") or 0.6), float(pad.get("sy_mm") or 0.6))
    return 0.4


class FastCost:
    def __init__(
        self,
        state: FastPlaceState,
        hops: list[tuple[str, str, str]],
        tx_refs: set[str] | None = None,
        rx_refs: set[str] | None = None,
        trace_w: float = 0.3,
        gnd_gap: float = 0.25,
        via_need: float = 0.8,
        txrx_need: float = 3.0,
        pa_rx_need: float = 6.0,
    ):
        self.state = state
        self.hops = list(hops)
        self.tx_refs = set(tx_refs or [])
        self.rx_refs = set(rx_refs or [])
        self.trace_w = float(trace_w)
        self.gnd_gap = float(gnd_gap)
        self.corridor_need = self.trace_w + 2.0 * self.gnd_gap
        self.via_need = float(via_need)
        self.txrx_need = float(txrx_need)
        self.pa_rx_need = float(pa_rx_need)
        self.shunts = _shunt_targets(state.graph)
        self.hop_refs = []
        for a, b, _n in self.hops:
            self.hop_refs.append((a.split(".", 1)[0], b.split(".", 1)[0]))
        self.rf_refs = sorted(
            set((state.graph.get("rf") or {}).get("rf_refs") or [])
            | set((state.graph.get("rf") or {}).get("shunt_refs") or [])
        )
        self.shunt_refs = list((state.graph.get("rf") or {}).get("shunt_refs") or [])
        self.decaps = self._find_decaps()
        self.pa_pads, self.rx_in_pads = self._find_pa_rx_pads()
        self._hop_ext = []
        for a, b, _n in self.hops:
            ra, rb = a.split(".", 1)[0], b.split(".", 1)[0]
            self._hop_ext.append(
                (
                    ra,
                    rb,
                    _pad_extent(state.parts[ra], a.split(".", 1)[1]),
                    _pad_extent(state.parts[rb], b.split(".", 1)[1]),
                )
            )
        self._tx_idx = [state.ref_index[r] for r in self.tx_refs if r in state.ref_index]
        self._rx_idx = [state.ref_index[r] for r in self.rx_refs if r in state.ref_index]
        self._corridor_refs = {ra for ra, _rb in self.hop_refs} | {rb for _ra, rb in self.hop_refs}
        self._txrx_refs = set(self.tx_refs) | set(self.rx_refs)
        self._pa_refs = {p.split(".", 1)[0] for p in self.pa_pads} | {p.split(".", 1)[0] for p in self.rx_in_pads}
        self._hop_d = [0.0] * len(self.hops)
        self._segs = [None] * len(self.hops)
        m = len(self.hops)
        self._ax = [0.0] * m
        self._ay = [0.0] * m
        self._bx = [0.0] * m
        self._by = [0.0] * m
        self._hop_net = [n for _a, _b, n in self.hops]
        self._hop_of_ref: dict[str, list[int]] = {}
        for i, (ra, rb) in enumerate(self.hop_refs):
            self._hop_of_ref.setdefault(ra, []).append(i)
            if rb != ra:
                self._hop_of_ref.setdefault(rb, []).append(i)
        self._cross_n = 0
        self._via_pen = 0.0
        self._via_best = {ref: 1e9 for ref in self.rf_refs}
        self._last_bounds = {}
        self._via_dirty = True
        self._cached_terms = None
        self._overlap_cache: dict[str, float] = {}
        self._shunt_pairs = []
        self._shunt_d = []
        for shunt_pad, node_pad, net in self.shunts:
            sref = shunt_pad.split(".", 1)[0]
            nref = node_pad.split(".", 1)[0]
            self._shunt_pairs.append((shunt_pad, node_pad, sref, nref, net))
            self._shunt_d.append(0.0)
        self._shunt_of_ref: dict[str, list[int]] = {}
        for i, (_sp, _np, sref, nref, _net) in enumerate(self._shunt_pairs):
            self._shunt_of_ref.setdefault(sref, []).append(i)
            if nref != sref:
                self._shunt_of_ref.setdefault(nref, []).append(i)
        self._shunt_sum = 0.0
        self._decap_d = [0.0] * len(self.decaps)
        self._decap_of_ref: dict[str, list[int]] = {}
        for i, (cap_pad, ic_pad, _net) in enumerate(self.decaps):
            self._decap_of_ref.setdefault(cap_pad.split(".", 1)[0], []).append(i)
            self._decap_of_ref.setdefault(ic_pad.split(".", 1)[0], []).append(i)
        self._decap_sum = 0.0
        self._targets = {}
        self._corridor_cache = None
        self._txrx_cache = None
        self._pa_cache = None
        self.rebuild_targets()
        self.recompute_all()

    def rebuild_targets(self) -> None:
        state = self.state
        movable_set = state.movable_set
        self._targets = {}
        for ref in state.refs:
            recs = []
            for a, b, _n in self.hops:
                ra, rb = a.split(".", 1)[0], b.split(".", 1)[0]
                if ra == ref and (rb in state.active or rb not in movable_set):
                    recs.append((a, b))
                elif rb == ref and (ra in state.active or ra not in movable_set):
                    recs.append((b, a))
            self._targets[ref] = recs

    def _find_decaps(self) -> list[tuple[str, str, str]]:
        parts = self.state.parts
        ic_pads = []
        for ref, part in parts.items():
            kind = (part.get("kind") or "")
            if kind not in ("ic", "transistor") and not str(ref).startswith("U"):
                continue
            for pad in part.get("pads") or []:
                net = pad.get("net_name") or ""
                if net_class(net) == "power":
                    ic_pads.append((f"{ref}.{pad.get('number')}", net, ref))
        out = []
        for ref, part in parts.items():
            if ref not in self.state.movable_set:
                continue
            pads = part.get("pads") or []
            if len(pads) != 2:
                continue
            names = [p.get("net_name") or "" for p in pads]
            classes = [net_class(n) for n in names]
            if "power" not in classes:
                continue
            pwr_i = 0 if classes[0] == "power" else 1
            cap_pad = f"{ref}.{pads[pwr_i].get('number')}"
            net = names[pwr_i]
            best = None
            best_d = 1e18
            cx, cy = self.state.pad_xy(cap_pad)
            for ip, inet, iref in ic_pads:
                if inet != net or iref == ref:
                    continue
                ix, iy = self.state.pad_xy(ip)
                d = math.hypot(cx - ix, cy - iy)
                if d < best_d:
                    best_d = d
                    best = ip
            if best:
                out.append((cap_pad, best, net))
        return out

    def _find_pa_rx_pads(self) -> tuple[list[str], list[str]]:
        pa, rx = [], []
        for ref, part in self.state.parts.items():
            for pad in part.get("pads") or []:
                net = (pad.get("net_name") or "").upper()
                key = f"{ref}.{pad.get('number')}"
                if "PA_" in net and "OUT" in net:
                    pa.append(key)
                if net in {"RF_IN", "/RF/RF_IN"} or net.endswith("RF_IN"):
                    rx.append(key)
        return pa, rx

    def recompute_all(self) -> dict[str, float]:
        st = self.state
        for i, (a, b, _n) in enumerate(self.hops):
            ax, ay = st.pad_xy(a)
            bx, by = st.pad_xy(b)
            self._hop_d[i] = math.hypot(ax - bx, ay - by)
            self._ax[i] = ax
            self._ay[i] = ay
            self._bx[i] = bx
            self._by[i] = by
            self._segs[i] = ((ax, ay), (bx, by), self._hop_net[i])
        self._cached_terms = None
        self._corridor_cache = None
        self._txrx_cache = None
        self._pa_cache = None
        self._crossings()
        self._via_pen = self._via_room_penalty()
        for ref in self.rf_refs:
            if ref in st.ref_index:
                self._via_best[ref] = self._best_gap_for(ref)
                self._last_bounds[ref] = tuple(st._bounds_l[st.ref_index[ref]])
        self._recompute_shunts()
        self._recompute_decaps()
        self._overlap_cache = {}
        return self.terms()

    def _seg(self, i: int):
        return self._segs[i]

    def _seg_now(self, i: int):
        a, b, net = self.hops[i]
        st = self.state
        return (st.pad_xy(a), st.pad_xy(b), net)

    def _fill_seg(self, i: int) -> None:
        a, b, net = self.hops[i]
        st = self.state
        ax, ay = st.pad_xy(a)
        bx, by = st.pad_xy(b)
        self._ax[i] = ax
        self._ay[i] = ay
        self._bx[i] = bx
        self._by[i] = by
        self._hop_d[i] = math.hypot(ax - bx, ay - by)
        self._segs[i] = ((ax, ay), (bx, by), net)

    def _crossings(self) -> int:
        n = 0
        m = len(self.hops)
        ax, ay, bx, by = self._ax, self._ay, self._bx, self._by
        nets = self._hop_net
        for i in range(m):
            axi = ax[i]
            ayi = ay[i]
            bxi = bx[i]
            byi = by[i]
            ni = nets[i]
            dxi = bxi - axi
            dyi = byi - ayi
            for j in range(i + 1, m):
                if ni == nets[j]:
                    continue
                axj = ax[j]
                ayj = ay[j]
                bxj = bx[j]
                byj = by[j]
                o1 = dxi * (ayj - ayi) - dyi * (axj - axi)
                o2 = dxi * (byj - ayi) - dyi * (bxj - axi)
                dxj = bxj - axj
                dyj = byj - ayj
                o3 = dxj * (ayi - ayj) - dyj * (axi - axj)
                o4 = dxj * (byi - ayj) - dyj * (bxi - axj)
                if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
                    n += 1
        self._cross_n = n
        return n

    def _cross_with(self, i: int, j: int) -> bool:
        if self._hop_net[i] == self._hop_net[j]:
            return False
        axi = self._ax[i]
        ayi = self._ay[i]
        bxi = self._bx[i]
        byi = self._by[i]
        axj = self._ax[j]
        ayj = self._ay[j]
        bxj = self._bx[j]
        byj = self._by[j]
        dxi = bxi - axi
        dyi = byi - ayi
        o1 = dxi * (ayj - ayi) - dyi * (axj - axi)
        o2 = dxi * (byj - ayi) - dyi * (bxj - axi)
        dxj = bxj - axj
        dyj = byj - ayj
        o3 = dxj * (ayi - ayj) - dyj * (axi - axj)
        o4 = dxj * (byi - ayj) - dyj * (bxi - axj)
        return (o1 * o2 < 0.0) and (o3 * o4 < 0.0)

    def _update_crossings_for_hops(self, changed: list[int]) -> None:
        if not changed:
            return
        m = len(self.hops)
        flag = [False] * m
        for i in changed:
            flag[i] = True
        ax, ay, bx, by = self._ax, self._ay, self._bx, self._by
        nets = self._hop_net
        n = self._cross_n
        for i in changed:
            axi = ax[i]
            ayi = ay[i]
            bxi = bx[i]
            byi = by[i]
            ni = nets[i]
            dxi = bxi - axi
            dyi = byi - ayi
            for j in range(m):
                if j == i or (flag[j] and j < i) or ni == nets[j]:
                    continue
                axj = ax[j]
                ayj = ay[j]
                bxj = bx[j]
                byj = by[j]
                o1 = dxi * (ayj - ayi) - dyi * (axj - axi)
                o2 = dxi * (byj - ayi) - dyi * (bxj - axi)
                dxj = bxj - axj
                dyj = byj - ayj
                o3 = dxj * (ayi - ayj) - dyj * (axi - axj)
                o4 = dxj * (byi - ayj) - dyj * (bxi - axj)
                if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
                    n -= 1
        for i in changed:
            self._fill_seg(i)
        ax, ay, bx, by = self._ax, self._ay, self._bx, self._by
        for i in changed:
            axi = ax[i]
            ayi = ay[i]
            bxi = bx[i]
            byi = by[i]
            ni = nets[i]
            dxi = bxi - axi
            dyi = byi - ayi
            for j in range(m):
                if j == i or (flag[j] and j < i) or ni == nets[j]:
                    continue
                axj = ax[j]
                ayj = ay[j]
                bxj = bx[j]
                byj = by[j]
                o1 = dxi * (ayj - ayi) - dyi * (axj - axi)
                o2 = dxi * (byj - ayi) - dyi * (bxj - axi)
                dxj = bxj - axj
                dyj = byj - ayj
                o3 = dxj * (ayi - ayj) - dyj * (axi - axj)
                o4 = dxj * (byi - ayj) - dyj * (bxi - axj)
                if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
                    n += 1
        self._cross_n = n
        if n < 0:
            self._crossings()

    def _refresh_crossings(self, changed: set[int]) -> None:
        if not changed:
            return
        self._crossings()

    def _shunt_active(self, sref: str) -> bool:
        st = self.state
        if sref not in st.pose:
            return False
        if sref in st.movable_set and sref not in st.active:
            return False
        return True

    def _recompute_shunts(self) -> None:
        st = self.state
        total = 0.0
        for i, (shunt_pad, node_pad, sref, nref, _net) in enumerate(self._shunt_pairs):
            if nref not in st.pose or not self._shunt_active(sref):
                self._shunt_d[i] = 0.0
                continue
            sx, sy = st.pad_xy(shunt_pad)
            nx, ny = st.pad_xy(node_pad)
            d = math.hypot(sx - nx, sy - ny)
            self._shunt_d[i] = d
            total += d
        self._shunt_sum = total

    def _update_shunts_for_refs(self, moved: set[str]) -> None:
        st = self.state
        seen = set()
        for ref in moved:
            for i in self._shunt_of_ref.get(ref, ()):
                if i in seen:
                    continue
                seen.add(i)
                shunt_pad, node_pad, sref, nref, _net = self._shunt_pairs[i]
                old = self._shunt_d[i]
                if nref not in st.pose or not self._shunt_active(sref):
                    self._shunt_d[i] = 0.0
                    self._shunt_sum -= old
                    continue
                sx, sy = st.pad_xy(shunt_pad)
                nx, ny = st.pad_xy(node_pad)
                d = math.hypot(sx - nx, sy - ny)
                self._shunt_d[i] = d
                self._shunt_sum += d - old

    def _recompute_decaps(self) -> None:
        st = self.state
        total = 0.0
        for i, (cap_pad, ic_pad, _net) in enumerate(self.decaps):
            ax, ay = st.pad_xy(cap_pad)
            bx, by = st.pad_xy(ic_pad)
            d = math.hypot(ax - bx, ay - by)
            self._decap_d[i] = d
            total += d
        self._decap_sum = total

    def _update_decaps_for_refs(self, moved: set[str]) -> None:
        st = self.state
        seen = set()
        for ref in moved:
            for i in self._decap_of_ref.get(ref, ()):
                if i in seen:
                    continue
                seen.add(i)
                cap_pad, ic_pad, _net = self.decaps[i]
                ax, ay = st.pad_xy(cap_pad)
                bx, by = st.pad_xy(ic_pad)
                d = math.hypot(ax - bx, ay - by)
                self._decap_sum += d - self._decap_d[i]
                self._decap_d[i] = d

    def _corridor_penalty(self) -> float:
        st = self.state
        pen = 0.0
        need = self.corridor_need
        gneed = self.gnd_gap
        bounds = st._bounds_l
        index = st.ref_index
        for i, dist in enumerate(self._hop_d):
            ra, rb, ea, eb = self._hop_ext[i]
            free = dist - ea - eb
            if 0.15 < free < need:
                pen += need - free
            gap = self._aabb_gap(bounds[index[ra]], bounds[index[rb]])
            if 0.0 < gap < gneed:
                pen += gneed - gap
        return pen

    def _aabb_gap(self, a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        dx = 0.0
        if a[2] < b[0]:
            dx = b[0] - a[2]
        elif b[2] < a[0]:
            dx = a[0] - b[2]
        dy = 0.0
        if a[3] < b[1]:
            dy = b[1] - a[3]
        elif b[3] < a[1]:
            dy = a[1] - b[3]
        if dx == 0.0 and dy == 0.0:
            return 0.0
        if dx == 0.0:
            return dy
        if dy == 0.0:
            return dx
        return math.hypot(dx, dy)

    def _via_room_penalty(self) -> float:
        st = self.state
        bounds = st._bounds
        n = len(st.refs)
        if not hasattr(self, "_rf_idx"):
            self._rf_idx = np.array([st.ref_index[r] for r in self.rf_refs if r in st.ref_index], dtype=np.int32)
            self._rf_need = np.array(
                [self.via_need + (0.15 if r in self.shunt_refs else 0.0) for r in self.rf_refs if r in st.ref_index],
                dtype=np.float64,
            )
            self._side_code = np.array([0 if st.side[r] == "bottom" else 1 for r in st.refs], dtype=np.int8)
        active = np.ones(n, dtype=bool)
        if len(st.active) != n:
            for j, other in enumerate(st.refs):
                if other not in st.active and other in st.movable_set:
                    active[j] = False
        rf = bounds[self._rf_idx]
        dx = np.maximum(0.0, np.maximum(bounds[None, :, 0] - rf[:, None, 2], rf[:, None, 0] - bounds[None, :, 2]))
        dy = np.maximum(0.0, np.maximum(bounds[None, :, 1] - rf[:, None, 3], rf[:, None, 1] - bounds[None, :, 3]))
        gap = np.hypot(dx, dy)
        same = (self._side_code[None, :] == self._side_code[self._rf_idx][:, None]) & active[None, :]
        # A part is not a neighbour of itself.
        for row, idx in enumerate(self._rf_idx):
            same[row, idx] = False
            gap[row, idx] = 1e9
        gap = np.where(same, gap, 1e9)
        best_all = gap.min(axis=1)
        short = self._rf_need - best_all
        pen = float(np.sum(short[short > 0.0]))
        self._via_pen = pen
        self._via_dirty = False
        return pen

    def _via_need_of(self, ref: str) -> float:
        return self.via_need if ref not in self.shunt_refs else self.via_need + 0.15

    def _best_gap_for(self, ref: str) -> float:
        st = self.state
        i = st.ref_index[ref]
        b = st._bounds[i]
        bounds = st._bounds
        dx = np.maximum(0.0, np.maximum(bounds[:, 0] - b[2], b[0] - bounds[:, 2]))
        dy = np.maximum(0.0, np.maximum(bounds[:, 1] - b[3], b[1] - bounds[:, 3]))
        gap = np.hypot(dx, dy)
        gap[i] = 1e9
        if not hasattr(self, "_side_code"):
            self._side_code = np.array([0 if st.side[r] == "bottom" else 1 for r in st.refs], dtype=np.int8)
        same = self._side_code == self._side_code[i]
        if len(st.active) != len(st.refs):
            active = np.ones(len(st.refs), dtype=bool)
            for j, other in enumerate(st.refs):
                if other not in st.active and other in st.movable_set:
                    active[j] = False
            same = same & active
        gap = np.where(same, gap, 1e9)
        return float(gap.min())

    def _refresh_via_incremental(self, moved: list[str]) -> None:
        st = self.state
        pad = self.via_need + 1.2
        boxes = []
        moved_set = set()
        for ref in moved:
            if ref in st.ref_index:
                boxes.append(st._bounds_l[st.ref_index[ref]])
                moved_set.add(ref)
            if ref in self._last_bounds:
                boxes.append(self._last_bounds[ref])
        if not hasattr(self, "_rf_need_map"):
            self._rf_need_map = {ref: self._via_need_of(ref) for ref in self.rf_refs}
        touch_refs = []
        if not hasattr(self, "_rf_idx"):
            self._rf_idx = np.array([st.ref_index[r] for r in self.rf_refs if r in st.ref_index], dtype=np.int32)
        if not hasattr(self, "_rf_idx_refs"):
            self._rf_idx_refs = [r for r in self.rf_refs if r in st.ref_index]
        rf_bounds = st._bounds[self._rf_idx]
        hit = np.zeros(len(self._rf_idx), dtype=bool)
        for ob in boxes:
            hit |= ~(
                (rf_bounds[:, 2] + pad < ob[0])
                | (rf_bounds[:, 0] - pad > ob[2])
                | (rf_bounds[:, 3] + pad < ob[1])
                | (rf_bounds[:, 1] - pad > ob[3])
            )
        touch_refs = [self._rf_idx_refs[i] for i, flag in enumerate(hit.tolist()) if flag]
        for ref in moved_set:
            if ref in self._via_best and ref not in touch_refs:
                touch_refs.append(ref)
        if touch_refs:
            if not hasattr(self, "_side_code"):
                self._side_code = np.array([0 if st.side[r] == "bottom" else 1 for r in st.refs], dtype=np.int8)
            st._sync_active_mask()
            bounds = st._bounds
            idx = np.array([st.ref_index[r] for r in touch_refs], dtype=np.int32)
            rf = bounds[idx]
            dx = np.maximum(0.0, np.maximum(bounds[None, :, 0] - rf[:, None, 2], rf[:, None, 0] - bounds[None, :, 2]))
            dy = np.maximum(0.0, np.maximum(bounds[None, :, 1] - rf[:, None, 3], rf[:, None, 1] - bounds[None, :, 3]))
            d2 = dx * dx + dy * dy
            same = (self._side_code[None, :] == self._side_code[idx][:, None]) & st._active_mask[None, :]
            for row, j in enumerate(idx.tolist()):
                same[row, j] = False
            d2 = np.where(same, d2, 1e18)
            best_all = np.sqrt(d2.min(axis=1))
            need_map = self._rf_need_map
            for ref, best in zip(touch_refs, best_all.tolist()):
                best = float(best)
                old = self._via_best.get(ref, 1e9)
                need = need_map[ref]
                old_pen = need - old if old < need else 0.0
                new_pen = need - best if best < need else 0.0
                self._via_pen += new_pen - old_pen
                self._via_best[ref] = best
        for ref in moved:
            if ref in st.ref_index:
                self._last_bounds[ref] = st._bounds_l[st.ref_index[ref]]
        self._via_dirty = False

    def _txrx_penalty(self) -> float:
        if not self._tx_idx or not self._rx_idx:
            return 0.0
        b = self.state._bounds
        tb = b[self._tx_idx]
        rb = b[self._rx_idx]
        dx = np.maximum(0.0, np.maximum(rb[None, :, 0] - tb[:, None, 2], tb[:, None, 0] - rb[None, :, 2]))
        dy = np.maximum(0.0, np.maximum(rb[None, :, 1] - tb[:, None, 3], tb[:, None, 1] - rb[None, :, 3]))
        gap = np.hypot(dx, dy)
        short = self.txrx_need - gap
        return float(np.sum(short[short > 0.0]))

    def _pa_rx_penalty(self) -> float:
        st = self.state
        if not self.pa_pads or not self.rx_in_pads:
            return 0.0
        best = 1e9
        for a in self.pa_pads:
            ax, ay = st.pad_xy(a)
            for b in self.rx_in_pads:
                bx, by = st.pad_xy(b)
                best = min(best, math.hypot(ax - bx, ay - by))
        if best < self.pa_rx_need:
            return self.pa_rx_need - best
        return 0.0

    def _decap_penalty(self) -> float:
        st = self.state
        s = 0.0
        for cap_pad, ic_pad, _net in self.decaps:
            ax, ay = st.pad_xy(cap_pad)
            bx, by = st.pad_xy(ic_pad)
            s += math.hypot(ax - bx, ay - by)
        return s

    def terms(self, overlap_penalty: float = 0.0) -> dict[str, float]:
        if overlap_penalty == 0.0 and self._cached_terms is not None:
            return self._cached_terms
        st = self.state
        hop_sum = float(sum(self._hop_d))
        max_hop = float(max(self._hop_d) if self._hop_d else 0.0)
        shunt_sum = float(self._shunt_sum)
        crossings = float(self._cross_n)
        if self._via_dirty:
            self._via_room_penalty()
        via_room = float(self._via_pen)
        if self._corridor_cache is None:
            self._corridor_cache = self._corridor_penalty()
        if self._txrx_cache is None:
            self._txrx_cache = self._txrx_penalty()
        if self._pa_cache is None:
            self._pa_cache = self._pa_rx_penalty()
        corridor = float(self._corridor_cache)
        txrx = float(self._txrx_cache)
        pa_rx = float(self._pa_cache)
        decap = float(self._decap_sum)
        overlap = 0.0
        if overlap_penalty > 0:
            for ref in st.movable:
                if ref in st.active:
                    if ref not in self._overlap_cache:
                        self._overlap_cache[ref] = st.overlap_area(ref)
                    overlap += self._overlap_cache[ref]
        out = {
            "hop_sum_mm": hop_sum,
            "max_hop_mm": max_hop,
            "shunt_sum_mm": shunt_sum,
            "crossings": crossings,
            "corridor_pen_mm": corridor,
            "via_room_pen_mm": via_room,
            "txrx_pen_mm": txrx,
            "pa_rx_pen_mm": pa_rx,
            "decap_sum_mm": decap,
            "overlap_area_mm2": overlap,
            "w_hop": HOP_W * hop_sum,
            "w_max_hop": MAX_HOP_W * max_hop,
            "w_shunt": SHUNT_W * shunt_sum,
            "w_cross": CROSS_W * crossings,
            "w_corridor": CORRIDOR_W * corridor,
            "w_via_room": VIA_ROOM_W * via_room,
            "w_txrx": TXRX_W * txrx,
            "w_pa_rx": PA_RX_W * pa_rx,
            "w_decap": DECAP_W * decap,
            "w_overlap": overlap_penalty * overlap,
        }
        out["cost"] = (
            out["w_hop"]
            + out["w_max_hop"]
            + out["w_shunt"]
            + out["w_cross"]
            + out["w_corridor"]
            + out["w_via_room"]
            + out["w_txrx"]
            + out["w_pa_rx"]
            + out["w_decap"]
            + out["w_overlap"]
        )
        if overlap_penalty == 0.0:
            self._cached_terms = out
        return out

    def cost(self, overlap_penalty: float = 0.0) -> float:
        return float(self.terms(overlap_penalty)["cost"])

    def snapshot_cost(self) -> tuple:
        return (
            list(self._hop_d),
            list(self._segs),
            list(self._ax),
            list(self._ay),
            list(self._bx),
            list(self._by),
            self._cross_n,
            self._via_pen,
            self._via_dirty,
            dict(self._via_best),
            dict(self._last_bounds),
            list(self._shunt_d),
            self._shunt_sum,
            list(self._decap_d),
            self._decap_sum,
        )

    def restore_cost(self, snap: tuple) -> None:
        (
            hop_d,
            segs,
            ax,
            ay,
            bx,
            by,
            cross_n,
            via_pen,
            via_dirty,
            via_best,
            last_bounds,
            shunt_d,
            shunt_sum,
            decap_d,
            decap_sum,
        ) = snap
        self._hop_d = list(hop_d)
        self._segs = list(segs)
        self._ax = list(ax)
        self._ay = list(ay)
        self._bx = list(bx)
        self._by = list(by)
        self._cross_n = cross_n
        self._via_pen = via_pen
        self._via_dirty = via_dirty
        self._via_best = dict(via_best)
        self._last_bounds = dict(last_bounds)
        self._shunt_d = list(shunt_d)
        self._shunt_sum = shunt_sum
        self._decap_d = list(decap_d)
        self._decap_sum = decap_sum
        self._cached_terms = None
        self._overlap_cache = {}
        self._corridor_cache = None
        self._txrx_cache = None
        self._pa_cache = None

    def refresh_after_move(self, moved: list[str]) -> None:
        self.state.mark_overlap_dirty(moved)
        moved_now = set(moved)
        if moved_now & self._corridor_refs:
            self._corridor_cache = None
        if moved_now & self._txrx_refs:
            self._txrx_cache = None
        if moved_now & self._pa_refs:
            self._pa_cache = None
        moved_set = set(moved)
        changed = []
        seen = set()
        for ref in moved:
            for i in self._hop_of_ref.get(ref, ()):
                if i not in seen:
                    seen.add(i)
                    changed.append(i)
        self._update_crossings_for_hops(changed)
        self._update_shunts_for_refs(moved_set)
        self._update_decaps_for_refs(moved_set)
        self._refresh_via_incremental(moved)
        self._overlap_cache = {}
        self._cached_terms = None


def slow_legal_equal(full: PlaceState, fast: FastPlaceState, ref: str) -> bool:
    return bool(full.legal_ref(ref)) == bool(fast.legal_ref(ref))


def apply_poses(state, poses: dict) -> None:
    for ref, rec in poses.items():
        if ref in state.pose:
            if isinstance(rec, dict):
                state.set_pose(ref, rec["x_mm"], rec["y_mm"], rec["rotation_deg"])
            else:
                state.set_pose(ref, rec[0], rec[1], rec[2])
    state.active = set(state.parts)
    if hasattr(state, "illegal_movable"):
        state.illegal_movable = {ref for ref in state.movable if not state.legal_ref(ref)}


def pose_map(state) -> dict:
    return {ref: {"x_mm": x, "y_mm": y, "rotation_deg": rot} for ref, (x, y, rot) in state.pose.items()}


def search_anneal_fast(
    state: FastPlaceState,
    hops: list[tuple[str, str, str]],
    rng: random.Random,
    seconds: float,
    cost: FastCost,
    allow_chain_fallback: bool = True,
    log_every: int = 2000,
) -> dict[str, Any]:
    movable = list(state.movable)
    bbox = state.outline.bounds
    diag = math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])
    t_end = time.time() + seconds
    t0_wall = time.time()
    cost.rebuild_targets()
    if hasattr(state, "illegal_movable"):
        state.illegal_movable = {ref for ref in state.movable if not state.legal_ref(ref)}
    cost.recompute_all()
    deltas = []
    base = cost.cost()
    for _ in range(60):
        if not movable:
            break
        ref = rng.choice(movable)
        old = state.pose[ref]
        state.set_pose(ref, old[0] + rng.uniform(-2.0, 2.0), old[1] + rng.uniform(-2.0, 2.0), old[2])
        cost.refresh_after_move([ref])
        if state.legal_ref(ref):
            deltas.append(abs(cost.cost() - base))
        state.set_pose(ref, *old)
        cost.refresh_after_move([ref])
    pos = [d for d in deltas if d > 1e-6]
    t_start = max(1.0, (sorted(pos)[len(pos) // 2] if pos else 8.0) * 1.5)
    t_end_temp = max(0.05, t_start * 0.02)
    step_start = max(2.0, 0.22 * diag)
    step_end = 0.25
    cur = base
    start_cost = base
    start_legal = state.all_movable_legal()
    best_legal_cost = cur if start_legal else 1e18
    best_legal_pose = state.copy_pose() if start_legal else None
    best_any_cost = cur
    best_any_pose = state.copy_pose()
    n_try = 0
    n_acc = 0
    reasons = {"illegal": 0, "reject_sa": 0, "accept": 0, "better": 0}
    history = []
    movable_set = set(movable)

    def group_refs(ref: str) -> list[str]:
        group = {ref}
        for rec in hops:
            a, b = rec[0].split(".", 1)[0], rec[1].split(".", 1)[0]
            if a == ref and b in movable_set:
                group.add(b)
            if b == ref and a in movable_set:
                group.add(a)
        return list(group)

    while time.time() < t_end and movable:
        n_try += 1
        frac = max(0.0, (t_end - time.time()) / max(seconds, 1e-6))
        temp = t_end_temp + (t_start - t_end_temp) * frac
        step = step_end + (step_start - step_end) * frac
        overlap_penalty = 0.0 if state.all_movable_legal() else (8.0 + 80.0 * (1.0 - frac))
        snapshot = state.copy_pose()
        cost_snap = cost.snapshot_cost()
        overlap_snap = state.snapshot_overlap()
        move = rng.random()
        if state.illegal_movable and rng.random() < 0.75:
            ref = rng.choice(sorted(state.illegal_movable))
        else:
            ref = rng.choice(movable)
        moved = [ref]
        if move < 0.28:
            old = state.pose[ref]
            x = min(max(old[0] + rng.uniform(-step, step), bbox[0] + 0.3), bbox[2] - 0.3)
            y = min(max(old[1] + rng.uniform(-step, step), bbox[1] + 0.3), bbox[3] - 0.3)
            state.set_pose(ref, x, y, old[2])
        elif move < 0.46:
            targets = cost._targets.get(ref) or connected_pad_targets(state, ref, hops)
            if not targets:
                reasons["illegal"] += 1
                continue
            own_pad, other_pad = rng.choice(targets)
            tx, ty = state.pad_xy(other_pad)
            rot = state.pose[ref][2]
            jitter = rng.uniform(0.0, max(0.3, 0.35 * step))
            ang = rng.uniform(0.0, 2 * math.pi)
            local = state._pad_local.get(own_pad)
            if local is None:
                state.set_pose(ref, tx, ty, rot)
            else:
                th = math.radians(float(rot))
                c = math.cos(th)
                s = math.sin(th)
                rx = local[0] * c + local[1] * s
                ry = -local[0] * s + local[1] * c
                state.set_pose(
                    ref,
                    tx + jitter * math.cos(ang) - rx,
                    ty + jitter * math.sin(ang) - ry,
                    rot,
                )
        elif move < 0.62:
            targets = cost._targets.get(ref) or connected_pad_targets(state, ref, hops)
            old = state.pose[ref]
            best_rot = old[2]
            best_d = 1e18
            for rot in (0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0):
                th = math.radians(float(rot))
                c = math.cos(th)
                s = math.sin(th)
                d = 0.0
                for own_pad, other_pad in targets or []:
                    local = state._pad_local.get(own_pad)
                    if local is None:
                        ax, ay = old[0], old[1]
                    else:
                        ax = old[0] + local[0] * c + local[1] * s
                        ay = old[1] - local[0] * s + local[1] * c
                    bx, by = state.pad_xy(other_pad)
                    d += math.hypot(ax - bx, ay - by)
                if d < best_d:
                    best_d = d
                    best_rot = rot
            if best_rot != old[2]:
                state.set_pose(ref, old[0], old[1], best_rot)
        elif move < 0.78:
            other = rng.choice(movable)
            if other == ref:
                continue
            a = state.pose[ref]
            b = state.pose[other]
            state.set_pose(ref, b[0], b[1], a[2])
            state.set_pose(other, a[0], a[1], b[2])
            moved = [ref, other]
        elif move < 0.90:
            group = group_refs(ref)
            dx = rng.uniform(-step, step)
            dy = rng.uniform(-step, step)
            for gref in group:
                x, y, rot = state.pose[gref]
                state.set_pose(gref, x + dx, y + dy, rot)
            moved = list(group)
        else:
            old = state.pose[ref]
            rot = (old[2] + rng.choice([-90.0, 90.0, 180.0, 45.0, -45.0])) % 360.0
            state.set_pose(ref, old[0], old[1], rot)
        legal_now = all(state.legal_ref(r) for r in moved)
        if not legal_now:
            reasons["illegal"] += 1
            state.restore_pose(snapshot, moved)
            state.restore_overlap(overlap_snap)
            continue
        cost.refresh_after_move(moved)
        new = cost.cost(overlap_penalty)
        accept = new <= cur or rng.random() < math.exp((cur - new) / max(temp, 1e-6))
        if accept:
            n_acc += 1
            reasons["accept"] += 1
            if new < cur:
                reasons["better"] += 1
            state.refresh_illegal(moved)
            cur = cost.cost(0.0)
            if new < best_any_cost:
                best_any_cost = new
                best_any_pose = state.copy_pose()
            if not state.illegal_movable:
                legal_cost = cost.cost(0.0)
                if legal_cost < best_legal_cost:
                    best_legal_cost = legal_cost
                    best_legal_pose = state.copy_pose()
        else:
            reasons["reject_sa"] += 1
            state.restore_pose(snapshot, moved)
            cost.restore_cost(cost_snap)
            state.restore_overlap(overlap_snap)
        if n_try % log_every == 0 or n_try == 1:
            history.append(
                {
                    "try": n_try,
                    "cost": cost.cost(0.0),
                    "best_legal": None if best_legal_pose is None else best_legal_cost,
                    "temp": temp,
                    "step": step,
                }
            )
    anneal_elapsed = max(1e-6, time.time() - t0_wall)
    saved = state.copy_pose()
    if allow_chain_fallback:
        chain_built_start(state, hops, rng)
        if hasattr(state, "refresh_illegal"):
            state.refresh_illegal()
        cost.recompute_all()
        if state.all_movable_legal():
            chain_cost = cost.cost(0.0)
            if chain_cost < best_legal_cost:
                best_legal_cost = chain_cost
                best_legal_pose = state.copy_pose()
    if best_legal_pose is not None:
        state.restore_pose(best_legal_pose)
    else:
        state.restore_pose(saved if start_legal else best_any_pose)
    if hasattr(state, "refresh_illegal"):
        state.refresh_illegal()
    cost.recompute_all()
    elapsed = max(1e-6, time.time() - t0_wall)
    return {
        "cost": cost.cost(0.0),
        "start_cost": start_cost,
        "best_legal_cost": None if best_legal_pose is None else best_legal_cost,
        "accepted": n_acc,
        "tries": n_try,
        "moves_per_s": n_try / anneal_elapsed,
        "anneal_moves_per_s": n_try / anneal_elapsed,
        "anneal_elapsed_s": anneal_elapsed,
        "reasons": reasons,
        "history": history,
        "t_start": t_start,
        "t_end": t_end_temp,
        "step_start": step_start,
        "step_end": step_end,
        "legal": state.all_movable_legal(),
        "elapsed_s": elapsed,
        "pose": state.copy_pose(),
        "start_legal": start_legal,
        "terms": cost.terms(),
        "chain_fallback": allow_chain_fallback,
    }


def mean_hop_fast(state: FastPlaceState, hops) -> float:
    ds = []
    for a, b, _n in hops:
        ax, ay = state.pad_xy(a)
        bx, by = state.pad_xy(b)
        ds.append(math.hypot(ax - bx, ay - by))
    return float(sum(ds) / len(ds)) if ds else 0.0
