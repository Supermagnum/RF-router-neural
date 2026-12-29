#!/usr/bin/env python3
"""Measure RF-chain inputs from a KiCad board.

The only inputs are the board file, the start pad, and the end pad.
This tool never reads features.json, placement.json, or generator settings.
Definitions are in rf-surrogate/MEASURING.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path

try:
    import pcbnew
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pcbnew is required to measure a KiCad board") from exc

SIM_H_MM = 0.635
SIM_ER = 3.66
SIM_T_MM = 0.035
CONTACT_MM = 0.05
BEND_DEG = 15.0
RETURN_VIA_RADIUS_MM = 3.0
COLLINEAR_DEG = 1.0
POWER_NET_PREFIXES = (
    "GND",
    "VCC",
    "VDD",
    "VSS",
    "VEE",
    "VIN",
    "VBUS",
    "VBAT",
    "3V3",
    "3.3V",
    "5V",
    "+3V3",
    "+5V",
    "+VIN",
)

INPUT_KEYS = [
    "path_length_mm",
    "chain_copper_length_mm",
    "bend_count",
    "stub_count",
    "stub_length_total_mm",
    "return_via_count",
    "return_via_min_mm",
    "return_via_mean_mm",
    "ground_gap_min_mm",
    "ground_gap_mean_mm",
    "width_mean_mm",
    "width_min_mm",
    "width_max_mm",
    "z0_mean_ohm",
    "z0_std_ohm",
    "z0_min_ohm",
    "z0_max_ohm",
    "start_end_distance_mm",
    "n_signal_vias",
    "series_hop_count",
    "path_connected",
    "dielectric_height_mm",
    "epsilon_r",
    "copper_thickness_mm",
]


def mm(value) -> float:
    return float(pcbnew.ToMM(value))


def parse_pad_id(text: str) -> tuple[str, str]:
    raw = (text or "").strip()
    if "." not in raw:
        raise ValueError(f"pad id must be REF.PAD, got {text!r}")
    ref, pad = raw.split(".", 1)
    if not ref or not pad:
        raise ValueError(f"pad id must be REF.PAD, got {text!r}")
    return ref, pad


def is_power_net(name: str | None) -> bool:
    n = (name or "").strip().upper()
    if not n:
        return False
    if n == "GND" or n.endswith("GND") or n.startswith("GND"):
        return True
    return any(n == p or n.startswith(p) for p in POWER_NET_PREFIXES)


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_to_segment(px, py, x1, y1, x2, y2) -> float:
    vx, vy = x2 - x1, y2 - y1
    c2 = vx * vx + vy * vy
    if c2 < 1e-18:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / c2))
    return math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


def heading_deg(x1, y1, x2, y2) -> float:
    return math.degrees(math.atan2(y2 - y1, x2 - x1))


def angle_delta_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return d if d <= 180.0 else 360.0 - d


def effective_width_mm(w: float, h: float, t: float) -> float:
    if t <= 0.0 or h <= 0.0 or w <= 0.0:
        return w
    u = w / h
    if u > 1.0 / (2.0 * math.pi):
        dw = (t / math.pi) * (1.0 + math.log(2.0 * h / t))
    else:
        dw = (t / math.pi) * (1.0 + math.log(4.0 * math.pi * w / t))
    return w + dw


def hammerstad_jensen_z0(w_mm: float, h_mm: float, t_mm: float, er: float) -> float | None:
    if w_mm is None or h_mm is None or er is None:
        return None
    if w_mm <= 0.0 or h_mm <= 0.0 or er <= 1.0:
        return None
    t = 0.0 if t_mm is None else max(float(t_mm), 0.0)
    we = effective_width_mm(float(w_mm), float(h_mm), t)
    u = we / float(h_mm)
    if u <= 0.0:
        return None
    a = (
        1.0
        + math.log((u ** 4 + (u / 52.0) ** 2) / (u ** 4 + 0.432)) / 49.0
        + math.log(1.0 + (u / 18.1) ** 3) / 18.7
    )
    b = 0.564 * ((er - 0.9) / (er + 3.0)) ** 0.053
    eeff = (er + 1.0) / 2.0 + (er - 1.0) / 2.0 * (1.0 + 10.0 / u) ** (-a * b)
    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u) ** 0.7528))
    z01 = 60.0 * math.log(f_u / u + math.sqrt(1.0 + (2.0 / u) ** 2))
    return z01 / math.sqrt(eeff)


def _parse_stackup_from_text(text: str) -> dict:
    thickness = None
    import re

    m = re.search(r"\(general\b[\s\S]{0,400}?\(thickness\s+([-+0-9.eE]+)\)", text)
    if m:
        thickness = float(m.group(1))
    if "(stackup" not in text:
        return {
            "stackup_source": "simulation",
            "dielectric_height_mm": SIM_H_MM,
            "epsilon_r": SIM_ER,
            "copper_thickness_mm": SIM_T_MM,
            "board_thickness_mm": thickness,
            "has_stackup_block": False,
        }
    i = text.find("(stackup")
    depth = 0
    end = None
    for j, ch in enumerate(text[i:], i):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end = j + 1
                break
    block = text[i:end] if end else text[i : i + 8000]
    layers = []
    for lm in re.finditer(
        r'\(layer\s+"([^"]+)"\s+\(type\s+"([^"]+)"\)([\s\S]*?)(?=\(layer\s+"|\(copper_finish|\Z)',
        block,
    ):
        name, typ, rest = lm.group(1), lm.group(2), lm.group(3)
        th = re.search(r"\(thickness\s+([-+0-9.eE]+)\)", rest)
        eps = re.search(r"\(epsilon_r\s+([-+0-9.eE]+)\)", rest)
        layers.append(
            {
                "name": name,
                "type": typ,
                "thickness_mm": float(th.group(1)) if th else None,
                "epsilon_r": float(eps.group(1)) if eps else None,
            }
        )
    fcu_t = None
    diel_h = 0.0
    eps_acc = 0.0
    eps_w = 0.0
    seen_fcu = False
    for ly in layers:
        name = ly["name"]
        typ = (ly["type"] or "").lower()
        if name == "F.Cu" or (not seen_fcu and "copper" in typ and "F." in name):
            seen_fcu = True
            fcu_t = ly["thickness_mm"]
            continue
        if not seen_fcu:
            continue
        if name.endswith(".Cu") or "copper" in typ:
            break
        if ly["thickness_mm"]:
            diel_h += ly["thickness_mm"]
            if ly["epsilon_r"]:
                eps_acc += ly["epsilon_r"] * ly["thickness_mm"]
                eps_w += ly["thickness_mm"]
    if diel_h <= 0.0:
        return {
            "stackup_source": "simulation",
            "dielectric_height_mm": SIM_H_MM,
            "epsilon_r": SIM_ER,
            "copper_thickness_mm": fcu_t if fcu_t else SIM_T_MM,
            "board_thickness_mm": thickness,
            "has_stackup_block": True,
            "stackup_incomplete": True,
        }
    return {
        "stackup_source": "board",
        "dielectric_height_mm": diel_h,
        "epsilon_r": (eps_acc / eps_w) if eps_w else None,
        "copper_thickness_mm": fcu_t,
        "board_thickness_mm": thickness,
        "has_stackup_block": True,
    }


def load_stackup(board_path: Path) -> dict:
    text = board_path.read_text(encoding="utf-8", errors="replace")
    return _parse_stackup_from_text(text)


def _pad_record(fp, pad) -> dict:
    pos = pad.GetPosition()
    size = pad.GetSize()
    net = pad.GetNetname() or ""
    return {
        "ref": fp.GetReference(),
        "num": str(pad.GetNumber()),
        "net": net,
        "x": mm(pos.x),
        "y": mm(pos.y),
        "sx": mm(size.x),
        "sy": mm(size.y),
        "id": f"{fp.GetReference()}.{pad.GetNumber()}",
    }


def load_copper(board_path: Path) -> dict:
    board = pcbnew.LoadBoard(str(board_path))
    pads = []
    footprints = []
    for fp in board.GetFootprints():
        rec_pads = [_pad_record(fp, pad) for pad in fp.Pads()]
        pads.extend(rec_pads)
        footprints.append({"ref": fp.GetReference(), "pads": rec_pads})
    tracks = []
    vias = []
    for item in board.GetTracks():
        net = item.GetNetname() or ""
        if item.GetClass() == "PCB_VIA":
            pos = item.GetPosition()
            try:
                size = mm(item.GetWidth(pcbnew.F_Cu))
            except Exception:
                size = mm(item.GetFrontWidth()) if hasattr(item, "GetFrontWidth") else 0.6
            vias.append(
                {
                    "x": mm(pos.x),
                    "y": mm(pos.y),
                    "size": size,
                    "drill": mm(item.GetDrillValue()),
                    "net": net,
                }
            )
        else:
            tracks.append(
                {
                    "x1": mm(item.GetStart().x),
                    "y1": mm(item.GetStart().y),
                    "x2": mm(item.GetEnd().x),
                    "y2": mm(item.GetEnd().y),
                    "width": mm(item.GetWidth()),
                    "layer": item.GetLayerName(),
                    "net": net,
                }
            )
    zones = []
    for zone in board.Zones():
        net = zone.GetNetname() or ""
        outline = []
        try:
            poly = zone.Outline()
            for i in range(poly.VertexCount()):
                v = poly.CVertex(i)
                outline.append((mm(v.x), mm(v.y)))
        except Exception:
            outline = []
        zones.append({"net": net, "outline": outline, "keepout": bool(zone.GetIsRuleArea())})
    return {
        "pads": pads,
        "footprints": footprints,
        "tracks": tracks,
        "vias": vias,
        "zones": zones,
        "nets": dict(board.GetNetInfo().NetsByName()) if hasattr(board.GetNetInfo(), "NetsByName") else {},
    }


def find_pad(copper: dict, pad_id: str) -> dict | None:
    ref, num = parse_pad_id(pad_id)
    hits = [p for p in copper["pads"] if p["ref"] == ref and p["num"] == num]
    if not hits:
        return None
    signal = [p for p in hits if not is_power_net(p["net"])]
    return signal[0] if signal else hits[0]


def _pad_radius(pad: dict) -> float:
    return 0.5 * math.hypot(pad["sx"], pad["sy"]) + CONTACT_MM


def tracks_touch_pad(track: dict, pad: dict) -> bool:
    r = _pad_radius(pad)
    if point_to_segment(pad["x"], pad["y"], track["x1"], track["y1"], track["x2"], track["y2"]) <= r + 0.5 * track["width"]:
        return True
    return False


def via_touches_pad(via: dict, pad: dict) -> bool:
    return dist((via["x"], via["y"]), (pad["x"], pad["y"])) <= _pad_radius(pad) + 0.5 * via["size"]


def via_touches_track(via: dict, track: dict) -> bool:
    return point_to_segment(via["x"], via["y"], track["x1"], track["y1"], track["x2"], track["y2"]) <= 0.5 * (
        via["size"] + track["width"]
    ) + CONTACT_MM


def walk_chain_nets(copper: dict, start: dict, end: dict) -> tuple[list[str], int, bool]:
    """Return ordered unique nets from start pad to end pad, hop count, reached."""
    pads_by_ref = {fp["ref"]: fp["pads"] for fp in copper["footprints"]}
    net_to_pads = defaultdict(list)
    for pad in copper["pads"]:
        if pad["net"]:
            net_to_pads[pad["net"]].append(pad)
    track_nets = {t["net"] for t in copper["tracks"] if t.get("net")}

    start_net = start["net"]
    end_net = end["net"]
    if not start_net or is_power_net(start_net):
        return [], 0, False
    if start_net == end_net:
        return [start_net], 0, True

    prev = {start_net: None}
    hop_from = {start_net: 0}
    q = deque([start_net])
    while q:
        net = q.popleft()
        if net == end_net:
            break
        for pad in net_to_pads.get(net, []):
            partners = pads_by_ref.get(pad["ref"], [])
            signal_partners = [p for p in partners if p["net"] and not is_power_net(p["net"])]
            large = len({p["num"] for p in signal_partners}) > 4
            for other in signal_partners:
                onet = other["net"]
                if not onet or onet == net:
                    continue
                # Large ICs may hop only onto the end net or a net that already has copper.
                if large and onet != end_net and onet not in track_nets:
                    continue
                if onet not in prev:
                    prev[onet] = net
                    hop_from[onet] = hop_from[net] + 1
                    q.append(onet)
    if end_net not in prev:
        # Keep start net copper even if the end pad is not reached.
        return [start_net], 0, False
    nets = []
    cur = end_net
    while cur is not None:
        nets.append(cur)
        cur = prev[cur]
    nets.reverse()
    return nets, hop_from[end_net], True


def _quantize(x, y, grid=0.001):
    return (round(x / grid) * grid, round(y / grid) * grid)


def build_contact_graph(copper: dict, nets: set[str]):
    nodes = {}
    graph = defaultdict(list)

    def add_node(key, xy):
        if key not in nodes:
            nodes[key] = xy
        return key

    tracks = [t for t in copper["tracks"] if t["net"] in nets]
    vias = [v for v in copper["vias"] if v["net"] in nets]
    pads = [p for p in copper["pads"] if p["net"] in nets]

    track_ends = []
    for i, t in enumerate(tracks):
        a = add_node(("t", i, 0), (t["x1"], t["y1"]))
        b = add_node(("t", i, 1), (t["x2"], t["y2"]))
        length = dist((t["x1"], t["y1"]), (t["x2"], t["y2"]))
        graph[a].append((b, length, ("track", i)))
        graph[b].append((a, length, ("track", i)))
        track_ends.append((a, (t["x1"], t["y1"]), t))
        track_ends.append((b, (t["x2"], t["y2"]), t))

    for i, p in enumerate(pads):
        pk = add_node(("p", p["id"], i), (p["x"], p["y"]))
        for key, xy, t in track_ends:
            if tracks_touch_pad(t, p) or dist(xy, (p["x"], p["y"])) <= _pad_radius(p):
                d = dist(xy, (p["x"], p["y"]))
                graph[pk].append((key, d, ("pad_track", p["id"])))
                graph[key].append((pk, d, ("pad_track", p["id"])))
        for j, v in enumerate(vias):
            if via_touches_pad(v, p):
                vk = add_node(("v", j), (v["x"], v["y"]))
                d = dist((v["x"], v["y"]), (p["x"], p["y"]))
                graph[pk].append((vk, d, ("pad_via", p["id"])))
                graph[vk].append((pk, d, ("pad_via", p["id"])))

    for j, v in enumerate(vias):
        vk = add_node(("v", j), (v["x"], v["y"]))
        for key, xy, t in track_ends:
            if via_touches_track(v, t) or dist(xy, (v["x"], v["y"])) <= 0.5 * v["size"] + CONTACT_MM:
                d = dist(xy, (v["x"], v["y"]))
                graph[vk].append((key, d, ("via_track", j)))
                graph[key].append((vk, d, ("via_track", j)))

    # Snap nearly coincident track endpoints on the same net.
    items = list(track_ends)
    for i, (k1, xy1, t1) in enumerate(items):
        for k2, xy2, t2 in items[i + 1 :]:
            if t1["net"] != t2["net"]:
                continue
            d = dist(xy1, xy2)
            if 0.0 < d <= CONTACT_MM or (
                d <= 0.5 * (t1["width"] + t2["width"]) + CONTACT_MM and d <= 0.2
            ):
                graph[k1].append((k2, d, ("snap",)))
                graph[k2].append((k1, d, ("snap",)))
            elif d <= CONTACT_MM:
                graph[k1].append((k2, d, ("snap",)))
                graph[k2].append((k1, d, ("snap",)))
    # Always snap endpoints within CONTACT_MM.
    for i, (k1, xy1, t1) in enumerate(items):
        for k2, xy2, t2 in items[i + 1 :]:
            if dist(xy1, xy2) <= CONTACT_MM:
                graph[k1].append((k2, dist(xy1, xy2), ("snap",)))
                graph[k2].append((k1, dist(xy1, xy2), ("snap",)))

    # Series hop: non-power pads of the same footprint on chain nets.
    pads_by_ref = defaultdict(list)
    for i, p in enumerate(pads):
        pads_by_ref[p["ref"]].append((i, p))
    for ref, group in pads_by_ref.items():
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                i, p = group[a]
                j, q = group[b]
                if p["net"] == q["net"]:
                    continue
                pk = ("p", p["id"], i)
                qk = ("p", q["id"], j)
                if pk not in nodes or qk not in nodes:
                    continue
                d = dist((p["x"], p["y"]), (q["x"], q["y"]))
                graph[pk].append((qk, d, ("hop", ref)))
                graph[qk].append((pk, d, ("hop", ref)))
    return nodes, graph, tracks, vias, pads


def shortest_path(graph, start_keys, end_keys):
    distmap = {}
    prev = {}
    pq = []
    import heapq

    for sk in start_keys:
        distmap[sk] = 0.0
        heapq.heappush(pq, (0.0, sk))
    end_set = set(end_keys)
    found = None
    while pq:
        d, node = heapq.heappop(pq)
        if d > distmap.get(node, 1e99):
            continue
        if node in end_set:
            found = node
            break
        for nxt, w, _meta in graph.get(node, []):
            nd = d + w
            if nd < distmap.get(nxt, 1e99):
                distmap[nxt] = nd
                prev[nxt] = node
                heapq.heappush(pq, (nd, nxt))
    if found is None:
        return None, None
    path = [found]
    while path[-1] not in start_keys:
        path.append(prev[path[-1]])
    path.reverse()
    return path, distmap[found]


def merge_polyline(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(points) <= 2:
        return points
    out = [points[0]]
    for i in range(1, len(points) - 1):
        x0, y0 = out[-1]
        x1, y1 = points[i]
        x2, y2 = points[i + 1]
        h1 = heading_deg(x0, y0, x1, y1)
        h2 = heading_deg(x1, y1, x2, y2)
        if dist((x0, y0), (x1, y1)) < 1e-9:
            continue
        if angle_delta_deg(h1, h2) <= COLLINEAR_DEG:
            continue
        out.append(points[i])
    if dist(out[-1], points[-1]) >= 1e-9:
        out.append(points[-1])
    return out


def polyline_length(pts) -> float:
    return sum(dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def longest_track_polyline(track_list: list[dict]) -> list[tuple[float, float]]:
    if not track_list:
        return []
    unused = set(range(len(track_list)))
    best: list[tuple[float, float]] = []
    best_len = -1.0
    while unused:
        i = unused.pop()
        left = (track_list[i]["x1"], track_list[i]["y1"])
        right = (track_list[i]["x2"], track_list[i]["y2"])
        pts_fwd = [left, right]
        changed = True
        while changed:
            changed = False
            for j in list(unused):
                t = track_list[j]
                a = (t["x1"], t["y1"])
                b = (t["x2"], t["y2"])
                if dist(pts_fwd[-1], a) <= CONTACT_MM:
                    pts_fwd.append(b)
                    unused.remove(j)
                    changed = True
                elif dist(pts_fwd[-1], b) <= CONTACT_MM:
                    pts_fwd.append(a)
                    unused.remove(j)
                    changed = True
                elif dist(pts_fwd[0], a) <= CONTACT_MM:
                    pts_fwd.insert(0, b)
                    unused.remove(j)
                    changed = True
                elif dist(pts_fwd[0], b) <= CONTACT_MM:
                    pts_fwd.insert(0, a)
                    unused.remove(j)
                    changed = True
        plen = polyline_length(pts_fwd)
        if plen > best_len:
            best_len = plen
            best = pts_fwd
    return best


def track_on_path(track: dict, pts: list[tuple[float, float]]) -> bool:
    if len(pts) < 2:
        return False
    mx = 0.5 * (track["x1"] + track["x2"])
    my = 0.5 * (track["y1"] + track["y2"])
    tol = 0.5 * track["width"] + CONTACT_MM
    d1 = min(
        point_to_segment(track["x1"], track["y1"], pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        for i in range(len(pts) - 1)
    )
    d2 = min(
        point_to_segment(track["x2"], track["y2"], pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        for i in range(len(pts) - 1)
    )
    dm = min(
        point_to_segment(mx, my, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1])
        for i in range(len(pts) - 1)
    )
    return d1 <= tol and d2 <= tol and dm <= tol


def bend_count(pts) -> int:
    merged = merge_polyline(pts)
    n = 0
    for i in range(1, len(merged) - 1):
        h1 = heading_deg(merged[i - 1][0], merged[i - 1][1], merged[i][0], merged[i][1])
        h2 = heading_deg(merged[i][0], merged[i][1], merged[i + 1][0], merged[i + 1][1])
        if angle_delta_deg(h1, h2) >= BEND_DEG:
            n += 1
    return n


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _std(xs):
    if not xs:
        return None
    if len(xs) == 1:
        return 0.0
    mu = _mean(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))


def point_in_poly(x, y, poly) -> bool:
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def dist_to_poly(x, y, poly) -> float | None:
    if len(poly) < 2:
        return None
    best = 1e99
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        best = min(best, point_to_segment(x, y, x1, y1, x2, y2))
    if point_in_poly(x, y, poly):
        return 0.0
    return best


def measure_from_copper(copper: dict, start_id: str, end_id: str, stackup: dict) -> dict:
    missing = {k: None for k in INPUT_KEYS}
    out = {
        "ok": False,
        "reason": None,
        "start_pad": start_id,
        "end_pad": end_id,
        "stackup": stackup,
        "inputs": missing,
        "units": {
            "path_length_mm": "mm",
            "chain_copper_length_mm": "mm",
            "bend_count": "1",
            "stub_count": "1",
            "stub_length_total_mm": "mm",
            "return_via_count": "1",
            "return_via_min_mm": "mm",
            "return_via_mean_mm": "mm",
            "ground_gap_min_mm": "mm",
            "ground_gap_mean_mm": "mm",
            "width_mean_mm": "mm",
            "width_min_mm": "mm",
            "width_max_mm": "mm",
            "z0_mean_ohm": "ohm",
            "z0_std_ohm": "ohm",
            "z0_min_ohm": "ohm",
            "z0_max_ohm": "ohm",
            "start_end_distance_mm": "mm",
            "n_signal_vias": "1",
            "series_hop_count": "1",
            "path_connected": "1",
            "dielectric_height_mm": "mm",
            "epsilon_r": "1",
            "copper_thickness_mm": "mm",
        },
    }
    start = find_pad(copper, start_id)
    end = find_pad(copper, end_id)
    if start is None:
        out["reason"] = "start_pad_not_found"
        return out
    if end is None:
        out["reason"] = "end_pad_not_found"
        return out
    if not copper["pads"]:
        out["reason"] = "board_has_no_pads"
        return out

    nets, hops, reached = walk_chain_nets(copper, start, end)
    netset = set(nets)
    chain_tracks = [t for t in copper["tracks"] if t["net"] in netset]
    chain_length = sum(dist((t["x1"], t["y1"]), (t["x2"], t["y2"])) for t in chain_tracks)
    signal_vias = [v for v in copper["vias"] if v["net"] in netset]
    gnd_vias = [v for v in copper["vias"] if is_power_net(v["net"]) and "GND" in (v["net"] or "").upper()]
    if not gnd_vias:
        gnd_vias = [v for v in copper["vias"] if is_power_net(v["net"])]

    inputs = dict(missing)
    inputs["chain_copper_length_mm"] = chain_length if chain_tracks else None
    inputs["n_signal_vias"] = float(len(signal_vias)) if chain_tracks or signal_vias else None
    inputs["series_hop_count"] = float(hops)
    inputs["start_end_distance_mm"] = dist((start["x"], start["y"]), (end["x"], end["y"]))
    inputs["dielectric_height_mm"] = stackup.get("dielectric_height_mm")
    inputs["epsilon_r"] = stackup.get("epsilon_r")
    inputs["copper_thickness_mm"] = stackup.get("copper_thickness_mm")
    inputs["path_connected"] = 1.0 if reached else 0.0

    widths = [t["width"] for t in chain_tracks if t["width"] > 0]
    if widths:
        inputs["width_mean_mm"] = _mean(widths)
        inputs["width_min_mm"] = min(widths)
        inputs["width_max_mm"] = max(widths)
        zs = []
        h = stackup.get("dielectric_height_mm")
        er = stackup.get("epsilon_r")
        tcu = stackup.get("copper_thickness_mm")
        for t in chain_tracks:
            z = hammerstad_jensen_z0(t["width"], h, tcu, er if er is not None else SIM_ER)
            if z is not None:
                zs.append(z)
        if zs:
            inputs["z0_mean_ohm"] = _mean(zs)
            inputs["z0_std_ohm"] = _std(zs)
            inputs["z0_min_ohm"] = min(zs)
            inputs["z0_max_ohm"] = max(zs)

    nodes, graph, tracks, vias, pads = build_contact_graph(copper, netset)
    start_keys = [k for k in nodes if k[0] == "p" and k[1] == start["id"]]
    end_keys = [k for k in nodes if k[0] == "p" and k[1] == end["id"]]
    # Also allow start/end keys by coordinate match if duplicate pad ids exist.
    if not start_keys:
        start_keys = [k for k, xy in nodes.items() if k[0] == "p" and dist(xy, (start["x"], start["y"])) < 1e-6]
    if not end_keys:
        end_keys = [k for k, xy in nodes.items() if k[0] == "p" and dist(xy, (end["x"], end["y"])) < 1e-6]

    path_nodes, path_len = (None, None)
    if start_keys and end_keys:
        path_nodes, path_len = shortest_path(graph, start_keys, end_keys)

    path_pts = []
    if path_nodes is not None:
        inputs["path_connected"] = 1.0
        inputs["path_length_mm"] = float(path_len)
        path_pts = merge_polyline([nodes[k] for k in path_nodes])
        inputs["bend_count"] = float(bend_count(path_pts))
    else:
        inputs["path_connected"] = 0.0
        # Path length stays missing when start and end pads are not copper-connected.
        inputs["path_length_mm"] = None
        fallback = longest_track_polyline(chain_tracks)
        if fallback:
            path_pts = merge_polyline(fallback)
            inputs["bend_count"] = float(bend_count(path_pts))
        else:
            inputs["bend_count"] = None

    # If the pads are not connected, every chain-net track is copper of the chain,
    # not a classified stub. Leave stub values missing.
    if not path_pts:
        inputs["stub_count"] = None
        inputs["stub_length_total_mm"] = None
    else:
        stub_tracks = [t for t in tracks if not track_on_path(t, path_pts)]
        inputs["stub_count"] = float(len(stub_tracks))
        inputs["stub_length_total_mm"] = (
            sum(dist((t["x1"], t["y1"]), (t["x2"], t["y2"])) for t in stub_tracks) if stub_tracks else 0.0
        )
        # A true zero stub length is a measured zero, not a missing value.

    # Return vias and ground gap use chain tracks when present.
    sample_tracks = chain_tracks
    if sample_tracks and gnd_vias:
        along = []
        count = 0
        for v in gnd_vias:
            dmin = min(
                point_to_segment(v["x"], v["y"], t["x1"], t["y1"], t["x2"], t["y2"]) for t in sample_tracks
            )
            if dmin <= RETURN_VIA_RADIUS_MM:
                count += 1
            along.append(dmin)
        inputs["return_via_count"] = float(count)
        inputs["return_via_min_mm"] = min(along)
        # Mean nearest-via distance from samples along chain copper.
        samples = []
        for t in sample_tracks:
            samples.append((t["x1"], t["y1"]))
            samples.append((0.5 * (t["x1"] + t["x2"]), 0.5 * (t["y1"] + t["y2"])))
            samples.append((t["x2"], t["y2"]))
        means = []
        for px, py in samples:
            means.append(min(dist((px, py), (v["x"], v["y"])) for v in gnd_vias))
        inputs["return_via_mean_mm"] = _mean(means)
    elif sample_tracks and not gnd_vias:
        inputs["return_via_count"] = 0.0
        inputs["return_via_min_mm"] = None
        inputs["return_via_mean_mm"] = None

    gnd_zones = [z for z in copper["zones"] if is_power_net(z["net"]) and z["outline"] and not z["keepout"]]
    gnd_pads = [p for p in copper["pads"] if is_power_net(p["net"])]
    if sample_tracks and (gnd_zones or gnd_vias or gnd_pads):
        gaps = []
        for t in sample_tracks:
            for px, py in (
                (t["x1"], t["y1"]),
                (0.5 * (t["x1"] + t["x2"]), 0.5 * (t["y1"] + t["y2"])),
                (t["x2"], t["y2"]),
            ):
                candidates = []
                for z in gnd_zones:
                    d = dist_to_poly(px, py, z["outline"])
                    if d is not None:
                        candidates.append(d)
                for v in gnd_vias:
                    candidates.append(max(0.0, dist((px, py), (v["x"], v["y"])) - 0.5 * v["size"]))
                for p in gnd_pads:
                    candidates.append(max(0.0, dist((px, py), (p["x"], p["y"])) - _pad_radius(p)))
                if candidates:
                    gaps.append(max(0.0, min(candidates) - 0.5 * t["width"]))
        if gaps:
            inputs["ground_gap_min_mm"] = min(gaps)
            inputs["ground_gap_mean_mm"] = _mean(gaps)

    out["ok"] = True
    out["reason"] = None if reached else "end_net_not_reached"
    out["nets"] = nets
    out["inputs"] = inputs
    out["n_chain_tracks"] = len(chain_tracks)
    return out


def measure_board(board_path: Path, start_pad: str, end_pad: str) -> dict:
    board_path = Path(board_path)
    if not board_path.exists():
        return {"ok": False, "reason": "board_not_found", "inputs": {k: None for k in INPUT_KEYS}}
    copper = load_copper(board_path)
    if not copper["pads"]:
        stackup = load_stackup(board_path)
        return {
            "ok": False,
            "reason": "board_has_no_pads",
            "start_pad": start_pad,
            "end_pad": end_pad,
            "stackup": stackup,
            "inputs": {k: None for k in INPUT_KEYS},
        }
    stackup = load_stackup(board_path)
    result = measure_from_copper(copper, start_pad, end_pad, stackup)
    result["board"] = str(board_path)
    return result


def _rewrite_tracks_split_reverse_shuffle(copper: dict) -> dict:
    import random

    rng = random.Random(23)
    new_tracks = []
    for t in copper["tracks"]:
        mx = 0.5 * (t["x1"] + t["x2"])
        my = 0.5 * (t["y1"] + t["y2"])
        a = dict(t)
        b = dict(t)
        a["x2"], a["y2"] = mx, my
        b["x1"], b["y1"] = mx, my
        # reverse one half
        b["x1"], b["x2"] = b["x2"], b["x1"]
        b["y1"], b["y2"] = b["y2"], b["y1"]
        new_tracks.extend([a, b])
    rng.shuffle(new_tracks)
    out = dict(copper)
    out["tracks"] = new_tracks
    return out


def self_test() -> None:
    # Split / reverse / shuffle invariance on a small synthetic copper set.
    copper = {
        "pads": [
            {"ref": "J1", "num": "1", "net": "RF", "x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0, "id": "J1.1"},
            {"ref": "J2", "num": "1", "net": "RF", "x": 10.0, "y": 2.0, "sx": 1.0, "sy": 1.0, "id": "J2.1"},
            {"ref": "J1", "num": "2", "net": "GND", "x": 0.0, "y": -1.5, "sx": 1.0, "sy": 1.0, "id": "J1.2"},
        ],
        "footprints": [
            {
                "ref": "J1",
                "pads": [
                    {"ref": "J1", "num": "1", "net": "RF", "x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0, "id": "J1.1"},
                    {"ref": "J1", "num": "2", "net": "GND", "x": 0.0, "y": -1.5, "sx": 1.0, "sy": 1.0, "id": "J1.2"},
                ],
            },
            {
                "ref": "J2",
                "pads": [
                    {"ref": "J2", "num": "1", "net": "RF", "x": 10.0, "y": 2.0, "sx": 1.0, "sy": 1.0, "id": "J2.1"},
                ],
            },
        ],
        "tracks": [
            {"x1": 0.0, "y1": 0.0, "x2": 5.0, "y2": 0.0, "width": 0.3, "layer": "F.Cu", "net": "RF"},
            {"x1": 5.0, "y1": 0.0, "x2": 5.0, "y2": 2.0, "width": 0.3, "layer": "F.Cu", "net": "RF"},
            {"x1": 5.0, "y1": 2.0, "x2": 10.0, "y2": 2.0, "width": 0.3, "layer": "F.Cu", "net": "RF"},
            {"x1": 5.0, "y1": 0.0, "x2": 5.0, "y2": -1.5, "width": 0.2, "layer": "F.Cu", "net": "RF"},
        ],
        "vias": [{"x": 1.0, "y": 0.8, "size": 0.6, "drill": 0.3, "net": "GND"}],
        "zones": [],
    }
    stackup = {
        "stackup_source": "simulation",
        "dielectric_height_mm": SIM_H_MM,
        "epsilon_r": SIM_ER,
        "copper_thickness_mm": SIM_T_MM,
    }
    a = measure_from_copper(copper, "J1.1", "J2.1", stackup)
    b = measure_from_copper(_rewrite_tracks_split_reverse_shuffle(copper), "J1.1", "J2.1", stackup)
    keys = [
        "path_length_mm",
        "chain_copper_length_mm",
        "bend_count",
        "stub_length_total_mm",
        "return_via_count",
        "return_via_min_mm",
        "width_mean_mm",
        "z0_mean_ohm",
        "start_end_distance_mm",
    ]
    for k in keys:
        va, vb = a["inputs"][k], b["inputs"][k]
        if va is None and vb is None:
            continue
        if va is None or vb is None or abs(float(va) - float(vb)) > 1e-6:
            raise SystemExit(f"invariance failed for {k}: {va} vs {vb}")
    if a["inputs"]["bend_count"] != 2:
        raise SystemExit(f"expected 2 bends, got {a['inputs']['bend_count']}")
    if abs(a["inputs"]["path_length_mm"] - 12.0) > 1e-6:
        raise SystemExit(f"expected path length 12, got {a['inputs']['path_length_mm']}")
    # Missing stays missing: no ground zone and the only via is present, so gap may exist.
    empty = dict(copper)
    empty["vias"] = []
    empty["pads"] = [p for p in copper["pads"] if p["net"] != "GND"]
    empty["footprints"] = [
        {"ref": "J1", "pads": [copper["pads"][0]]},
        {"ref": "J2", "pads": [copper["pads"][1]]},
    ]
    c = measure_from_copper(empty, "J1.1", "J2.1", stackup)
    if c["inputs"]["return_via_min_mm"] is not None:
        raise SystemExit("missing return-via distance was filled")
    if c["inputs"]["ground_gap_min_mm"] is not None:
        raise SystemExit("missing ground gap was filled")
    print("self-test passed")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure RF chain inputs from a KiCad board")
    parser.add_argument("board", nargs="?", help="KiCad PCB file")
    parser.add_argument("--start", help="start pad REF.PAD")
    parser.add_argument("--end", help="end pad REF.PAD")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.board or not args.start or not args.end:
        parser.error("board, --start and --end are required")
    result = measure_board(Path(args.board), args.start, args.end)
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")
    if not result.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
