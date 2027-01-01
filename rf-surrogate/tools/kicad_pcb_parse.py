"""Minimal KiCad PCB sexp parser for footprints, nets, segments, vias, zones."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _tokenize(text: str) -> list[str]:
    token_re = re.compile(r'"([^"\\]|\\.)*"|[()]|[^\s()]+')
    out: list[str] = []
    for m in token_re.finditer(text):
        t = m.group(0)
        if t.startswith('"'):
            out.append(t[1:-1].encode("utf-8").decode("unicode_escape") if "\\" in t else t[1:-1])
        else:
            out.append(t)
    return out


_tokenize = _tokenize


def _parse(tokens: list[str], i: int = 0) -> tuple[Any, int]:
    if tokens[i] != "(":
        raise ValueError(f"expected '(' at {i}")
    i += 1
    if i >= len(tokens) or tokens[i] in ("(", ")"):
        raise ValueError("empty / bad list")
    head = tokens[i]
    i += 1
    items: list[Any] = [head]
    while i < len(tokens) and tokens[i] != ")":
        if tokens[i] == "(":
            child, i = _parse(tokens, i)
            items.append(child)
        else:
            items.append(tokens[i])
            i += 1
    if i >= len(tokens):
        raise ValueError("unclosed list")
    return items, i + 1


def parse_pcb_text(text: str) -> list[Any]:
    tokens = _tokenize(text)
    tree, _ = _parse(tokens, 0)
    return tree


def parse_pcb(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_pcb_text(text)


def _find_all(node: Any, name: str) -> list[list[Any]]:
    out: list[list[Any]] = []
    if isinstance(node, list) and node:
        if node[0] == name:
            out.append(node)
        for ch in node[1:]:
            out.extend(_find_all(ch, name))
    return out


def _prop(node: list[Any], key: str, default: Any = None) -> Any:
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == key:
            return ch[1] if len(ch) > 1 else default
    return default


def collect_nets(tree: list[Any]) -> tuple[dict[int, str], dict[str, int]]:
    """Build a net table from numbered and name-only KiCad net forms.

    KiCad 10 boards (version 20260206) store nets by name only: (net "GND"),
    with no numbered net list. Older boards use (net <id> "name").
    """
    nets: dict[int, str] = {}
    name_to_id: dict[str, int] = {}
    name_only: list[str] = []
    for n in _find_all(tree, "net"):
        if not isinstance(n, list) or len(n) < 2:
            continue
        if len(n) >= 3:
            try:
                nid = int(n[1])
            except (TypeError, ValueError):
                name = str(n[1])
                if name and name not in name_only:
                    name_only.append(name)
                continue
            name = str(n[2])
            nets[nid] = name
            if name:
                name_to_id[name] = nid
        else:
            token = str(n[1])
            try:
                nid = int(token)
            except (TypeError, ValueError):
                if token and token not in name_only:
                    name_only.append(token)
                continue
            nets.setdefault(nid, nets.get(nid, ""))
    next_id = (max(nets) + 1) if nets else 1
    if 0 not in nets:
        nets[0] = ""
    for name in name_only:
        if name in name_to_id:
            continue
        while next_id in nets:
            next_id += 1
        name_to_id[name] = next_id
        nets[next_id] = name
        next_id += 1
    return nets, name_to_id


def _net_id(
    node: list[Any],
    default: int = -1,
    *,
    name_to_id: dict[str, int] | None = None,
    nets: dict[int, str] | None = None,
) -> int:
    """Resolve KiCad net forms: (net <id> \"name\"), (net <id>), or (net \"name\").

    Newer KiCad boards (e.g. version 20260206) often use name-only (net \"RF_OUT\")
    on pads/segments/vias with no numeric net table. When name_to_id is provided,
    string nets are assigned stable integer ids. A two-token (net ...) is always
    treated as a name, even when the name is numeric.
    """
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == "net":
            if len(ch) < 2:
                return default
            token = ch[1]
            try:
                return int(token)
            except (TypeError, ValueError):
                name = str(token)
                if not name:
                    return default
                if name_to_id is None:
                    return default
                if name not in name_to_id:
                    used = list(name_to_id.values())
                    if nets:
                        used.extend(nets.keys())
                    nid = (max(used) + 1) if used else 1
                    name_to_id[name] = nid
                    if nets is not None:
                        nets[nid] = name
                return name_to_id[name]
    return default


def _at(node: list[Any]) -> tuple[float, float, float]:
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == "at":
            x = float(ch[1])
            y = float(ch[2])
            rot = float(ch[3]) if len(ch) > 3 else 0.0
            return x, y, rot
    return 0.0, 0.0, 0.0


@dataclass
class Footprint:
    ref: str
    value: str
    path: str
    layer: str
    x: float
    y: float
    rot: float
    pads: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Board:
    path: str
    version: str
    footprints: list[Footprint]
    segments: list[dict[str, Any]]
    vias: list[dict[str, Any]]
    nets: dict[int, str]
    stackup_thickness_mm: float | None
    zones: list[dict[str, Any]] = field(default_factory=list)


def load_board_from_text(text: str, path: str = "") -> Board:
    if "(footprint " not in text and "(module " in text:
        text = text.replace("(module ", "(footprint ")
    tree = parse_pcb_text(text)
    return _board_from_tree(tree, path)


def load_board(path: Path) -> Board:
    return load_board_from_text(path.read_text(encoding="utf-8", errors="replace"), str(path))


def _board_from_tree(tree: list[Any], path: str) -> Board:
    version = str(_prop(tree, "version", ""))
    thickness = None
    for g in _find_all(tree, "general"):
        t = _prop(g, "thickness")
        if t is not None:
            thickness = float(t)

    nets, name_to_id = collect_nets(tree)

    fps: list[Footprint] = []
    for ch in tree[1:]:
        if not (isinstance(ch, list) and ch and ch[0] in ("footprint", "module")):
            continue
        ref = ""
        value = ""
        for pr in _find_all(ch, "property"):
            if len(pr) >= 3 and pr[1] == "Reference":
                ref = str(pr[2])
            if len(pr) >= 3 and pr[1] == "Value":
                value = str(pr[2])
        for ft in _find_all(ch, "fp_text"):
            if len(ft) >= 3 and ft[1] == "reference":
                ref = str(ft[2])
            if len(ft) >= 3 and ft[1] == "value":
                value = str(ft[2])
        x, y, rot = _at(ch)
        layer = str(_prop(ch, "layer", "F.Cu"))
        pads = []
        for pad in _find_all(ch, "pad"):
            if not isinstance(pad, list) or len(pad) < 4:
                continue
            px, py, prot = _at(pad)
            pads.append(
                {
                    "number": str(pad[1]),
                    "type": str(pad[2]),
                    "shape": str(pad[3]),
                    "x": x + px,  # approx; ignores rotation transform
                    "y": y + py,
                    "rot": rot + prot,
                    "net": _net_id(pad, name_to_id=name_to_id, nets=nets),
                    "size": _prop(pad, "size"),
                }
            )
        fps.append(
            Footprint(
                ref=ref,
                value=value,
                path=str(ch[1]) if len(ch) > 1 else "",
                layer=layer,
                x=x,
                y=y,
                rot=rot,
                pads=pads,
            )
        )

    segs = []
    for s in _find_all(tree, "segment"):
        st = next((c for c in s[1:] if isinstance(c, list) and c and c[0] == "start"), None)
        en = next((c for c in s[1:] if isinstance(c, list) and c and c[0] == "end"), None)
        if not st or not en:
            continue
        segs.append(
            {
                "x1": float(st[1]),
                "y1": float(st[2]),
                "x2": float(en[1]),
                "y2": float(en[2]),
                "width": float(_prop(s, "width", 0) or 0),
                "layer": str(_prop(s, "layer", "")),
                "net": _net_id(s, name_to_id=name_to_id, nets=nets),
            }
        )

    vias = []
    for v in _find_all(tree, "via"):
        at = next((c for c in v[1:] if isinstance(c, list) and c and c[0] == "at"), None)
        if not at:
            continue
        size_raw = _prop(v, "size", 0)
        drill_raw = _prop(v, "drill", 0)
        vias.append(
            {
                "x": float(at[1]),
                "y": float(at[2]),
                "size": float(size_raw if size_raw is not None else 0),
                "drill": float(drill_raw if drill_raw is not None else 0),
                "net": _net_id(v, name_to_id=name_to_id, nets=nets),
            }
        )

    zones = []
    for ch in tree[1:]:
        if not (isinstance(ch, list) and ch and ch[0] == "zone"):
            continue
        zones.append(_zone_record(ch, name_to_id=name_to_id, nets=nets))

    return Board(
        path=str(path),
        version=version,
        footprints=fps,
        segments=segs,
        vias=vias,
        nets=nets,
        stackup_thickness_mm=thickness,
        zones=zones,
    )


def _xy_pts(node: list[Any]) -> list[list[float]]:
    pts: list[list[float]] = []
    for item in _find_all(node, "xy"):
        if len(item) >= 3:
            try:
                pts.append([float(item[1]), float(item[2])])
            except (TypeError, ValueError):
                continue
    return pts


def _zone_layers(node: list[Any]) -> list[str]:
    layers: list[str] = []
    layer = _prop(node, "layer")
    if layer:
        layers.append(str(layer))
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == "layers":
            layers.extend(str(x) for x in ch[1:] if x)
    # Keep order, drop duplicates.
    out: list[str] = []
    for name in layers:
        if name not in out:
            out.append(name)
    return out


def _zone_record(
    node: list[Any],
    *,
    name_to_id: dict[str, int],
    nets: dict[int, str],
) -> dict[str, Any]:
    net = _net_id(node, default=0, name_to_id=name_to_id, nets=nets)
    net_name = _prop(node, "net_name")
    if net_name is None:
        net_name = nets.get(net)
    outline: list[list[float]] = []
    for poly in node[1:]:
        if isinstance(poly, list) and poly and poly[0] == "polygon":
            outline = _xy_pts(poly)
            if outline:
                break
    filled = []
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == "filled_polygon":
            filled.append(
                {
                    "layer": str(_prop(ch, "layer", "")),
                    "pts": _xy_pts(ch),
                }
            )
    keepout = any(isinstance(ch, list) and ch and ch[0] == "keepout" for ch in node[1:])
    fill_yes = False
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == "fill":
            fill_yes = any(x == "yes" for x in ch[1:] if not isinstance(x, list))
    return {
        "net": net,
        "net_name": None if net_name in (None, "") else str(net_name),
        "layers": _zone_layers(node),
        "name": None if _prop(node, "name") in (None, "") else str(_prop(node, "name")),
        "keepout": keepout,
        "filled": fill_yes or bool(filled),
        "outline": outline,
        "filled_polygons": filled,
        "n_outline_pts": len(outline),
    }


def rotate_local(lx: float, ly: float, rot_deg: float) -> tuple[float, float]:
    """Rotate a footprint-local point into board space.

    KiCad stores footprint orientation in degrees and uses a Y-down board
    frame. The matching transform is clockwise in mathematical Y-up terms:
    x' = x cos + y sin, y' = -x sin + y cos.
    """
    th = math.radians(float(rot_deg))
    c = math.cos(th)
    s = math.sin(th)
    return lx * c + ly * s, -lx * s + ly * c


def unrotate_local(dx: float, dy: float, rot_deg: float) -> tuple[float, float]:
    """Inverse of rotate_local: board offset back to footprint-local coords."""
    th = math.radians(float(rot_deg))
    c = math.cos(th)
    s = math.sin(th)
    return dx * c - dy * s, dx * s + dy * c


def pad_world(
    fx: float, fy: float, frot: float, px: float, py: float
) -> tuple[float, float]:
    rx, ry = rotate_local(px, py, frot)
    return fx + rx, fy + ry


def _layer_of(node: list[Any], default: str = "") -> str:
    layer = _prop(node, "layer", default)
    return str(layer) if layer is not None else default


def _size_xy(node: list[Any]) -> tuple[float, float]:
    size = None
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == "size" and len(ch) >= 3:
            size = ch
            break
    if not size:
        return 0.0, 0.0
    try:
        return float(size[1]), float(size[2])
    except (TypeError, ValueError):
        return 0.0, 0.0


def _custom_copper_box(pad: list[Any], sx: float, sy: float) -> tuple[float, float, float, float]:
    """Collision box for a pad. Custom pads use primitive copper, not the anchor size."""
    if len(pad) < 4 or str(pad[3]) != "custom":
        return 0.0, 0.0, sx, sy
    xs: list[float] = []
    ys: list[float] = []
    prim = next((c for c in pad[1:] if isinstance(c, list) and c and c[0] == "primitives"), None)
    if prim is None:
        return 0.0, 0.0, max(sx, 0.01), max(sy, 0.01)
    for item in prim[1:]:
        if not (isinstance(item, list) and item):
            continue
        width = 0.0
        for ch in item[1:]:
            if isinstance(ch, list) and ch and ch[0] == "width" and len(ch) >= 2:
                try:
                    width = float(ch[1])
                except (TypeError, ValueError):
                    width = 0.0
        half = 0.5 * width
        kind = str(item[0])
        if kind in ("gr_poly", "gr_line", "gr_curve"):
            for ch in item[1:]:
                if isinstance(ch, list) and ch and ch[0] == "pts":
                    for pt in ch[1:]:
                        if isinstance(pt, list) and pt and pt[0] == "xy" and len(pt) >= 3:
                            xs.extend([float(pt[1]) - half, float(pt[1]) + half])
                            ys.extend([float(pt[2]) - half, float(pt[2]) + half])
        elif kind == "gr_rect":
            start = next((c for c in item[1:] if isinstance(c, list) and c and c[0] == "start"), None)
            end = next((c for c in item[1:] if isinstance(c, list) and c and c[0] == "end"), None)
            if start and end:
                xs.extend([float(start[1]) - half, float(start[1]) + half, float(end[1]) - half, float(end[1]) + half])
                ys.extend([float(start[2]) - half, float(start[2]) + half, float(end[2]) - half, float(end[2]) + half])
        elif kind == "gr_circle":
            center = next((c for c in item[1:] if isinstance(c, list) and c and c[0] == "center"), None)
            end = next((c for c in item[1:] if isinstance(c, list) and c and c[0] == "end"), None)
            if center and end:
                rad = math.hypot(float(end[1]) - float(center[1]), float(end[2]) - float(center[2])) + half
                xs.extend([float(center[1]) - rad, float(center[1]) + rad])
                ys.extend([float(center[2]) - rad, float(center[2]) + rad])
    if not xs:
        return 0.0, 0.0, max(sx, 0.01), max(sy, 0.01)
    # Anchor copper is the stored size, centred on the pad origin.
    xs.extend([-0.5 * sx, 0.5 * sx])
    ys.extend([-0.5 * sy, 0.5 * sy])
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    return 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), max(xmax - xmin, 0.01), max(ymax - ymin, 0.01)


def _locked_of(node: list[Any]) -> bool:
    for ch in node[1:]:
        if ch == "locked":
            return True
        if isinstance(ch, list) and ch and ch[0] == "locked":
            if len(ch) == 1:
                return True
            return str(ch[1]).lower() in ("yes", "true", "1")
    return False


def _pts_from_node(node: list[Any]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for item in node[1:]:
        if isinstance(item, list) and item and item[0] == "xy" and len(item) >= 3:
            try:
                pts.append((float(item[1]), float(item[2])))
            except (TypeError, ValueError):
                continue
        elif isinstance(item, list) and item and item[0] == "pts":
            pts.extend(_pts_from_node(item))
    return pts


def _start_end_mid(node: list[Any]) -> tuple[tuple[float, float] | None, ...]:
    start = end = mid = center = None
    for ch in node[1:]:
        if not (isinstance(ch, list) and ch):
            continue
        if ch[0] == "start" and len(ch) >= 3:
            start = (float(ch[1]), float(ch[2]))
        elif ch[0] == "end" and len(ch) >= 3:
            end = (float(ch[1]), float(ch[2]))
        elif ch[0] == "mid" and len(ch) >= 3:
            mid = (float(ch[1]), float(ch[2]))
        elif ch[0] == "center" and len(ch) >= 3:
            center = (float(ch[1]), float(ch[2]))
    return start, end, mid, center


def _discretize_arc(
    start: tuple[float, float],
    mid: tuple[float, float] | None,
    end: tuple[float, float],
    center: tuple[float, float] | None = None,
    n: int = 12,
) -> list[tuple[float, float]]:
    if center is None and mid is not None:
        # Circumcenter of start/mid/end.
        ax, ay = start
        bx, by = mid
        cx, cy = end
        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-12:
            return [start, end]
        ux = (
            (ax * ax + ay * ay) * (by - cy)
            + (bx * bx + by * by) * (cy - ay)
            + (cx * cx + cy * cy) * (ay - by)
        ) / d
        uy = (
            (ax * ax + ay * ay) * (cx - bx)
            + (bx * bx + by * by) * (ax - cx)
            + (cx * cx + cy * cy) * (bx - ax)
        ) / d
        center = (ux, uy)
    if center is None:
        return [start, end]
    cx, cy = center
    a0 = math.atan2(start[1] - cy, start[0] - cx)
    a1 = math.atan2(end[1] - cy, end[0] - cx)
    if mid is not None:
        am = math.atan2(mid[1] - cy, mid[0] - cx)
        # Choose sweep that passes near mid.
        def _norm(a: float) -> float:
            while a <= -math.pi:
                a += 2 * math.pi
            while a > math.pi:
                a -= 2 * math.pi
            return a

        sweep = _norm(a1 - a0)
        mid_sweep = _norm(am - a0)
        if sweep == 0:
            sweep = 2 * math.pi
        if sweep > 0 and not (0 <= mid_sweep <= sweep + 1e-9):
            sweep -= 2 * math.pi
        elif sweep < 0 and not (sweep - 1e-9 <= mid_sweep <= 0):
            sweep += 2 * math.pi
    else:
        sweep = a1 - a0
        while sweep <= -math.pi:
            sweep += 2 * math.pi
        while sweep > math.pi:
            sweep -= 2 * math.pi
    r = math.hypot(start[0] - cx, start[1] - cy)
    pts = []
    steps = max(n, 4)
    for i in range(steps + 1):
        a = a0 + sweep * (i / steps)
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _circle_pts(center: tuple[float, float], end: tuple[float, float], n: int = 24) -> list[tuple[float, float]]:
    r = math.hypot(end[0] - center[0], end[1] - center[1])
    pts = []
    for i in range(n):
        a = 2 * math.pi * i / n
        pts.append((center[0] + r * math.cos(a), center[1] + r * math.sin(a)))
    pts.append(pts[0])
    return pts


def _rect_pts(start: tuple[float, float], end: tuple[float, float]) -> list[tuple[float, float]]:
    x0, y0 = start
    x1, y1 = end
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]


def _edge_segments(tree: list[Any]) -> list[list[tuple[float, float]]]:
    segs: list[list[tuple[float, float]]] = []
    for node in tree[1:]:
        if not (isinstance(node, list) and node):
            continue
        kind = node[0]
        if kind not in ("gr_line", "gr_arc", "gr_rect", "gr_circle", "gr_poly", "gr_curve"):
            continue
        if "Edge.Cuts" not in _layer_of(node) and "Edge.Cuts" not in str(_prop(node, "layer", "")):
            layers = []
            for ch in node[1:]:
                if isinstance(ch, list) and ch and ch[0] == "layer":
                    layers.append(str(ch[1]) if len(ch) > 1 else "")
                if isinstance(ch, list) and ch and ch[0] == "layers":
                    layers.extend(str(x) for x in ch[1:])
            if not any("Edge.Cuts" in lyr for lyr in layers):
                continue
        start, end, mid, center = _start_end_mid(node)
        if kind == "gr_line" and start and end:
            segs.append([start, end])
        elif kind == "gr_arc" and start and end:
            segs.append(_discretize_arc(start, mid, end, center))
        elif kind == "gr_rect" and start and end:
            segs.append(_rect_pts(start, end))
        elif kind == "gr_circle" and center and end:
            segs.append(_circle_pts(center, end))
        elif kind in ("gr_poly", "gr_curve"):
            pts = _pts_from_node(node)
            if len(pts) >= 2:
                if pts[0] != pts[-1]:
                    pts = pts + [pts[0]]
                segs.append(pts)
    return segs


def _snap_segs(segs: list[list[tuple[float, float]]], tol: float = 0.05) -> list[list[tuple[float, float]]]:
    """Snap nearby Edge.Cuts endpoints so arcs and lines close into a polygon."""
    pts: list[tuple[float, float]] = []
    for seg in segs:
        pts.extend(seg)
    clusters: list[tuple[float, float]] = []
    for x, y in pts:
        found = None
        for i, (cx, cy) in enumerate(clusters):
            if (x - cx) ** 2 + (y - cy) ** 2 <= tol * tol:
                found = i
                break
        if found is None:
            clusters.append((x, y))
    def _snap(p: tuple[float, float]) -> tuple[float, float]:
        x, y = p
        best = p
        best_d = tol * tol
        for cx, cy in clusters:
            d = (x - cx) ** 2 + (y - cy) ** 2
            if d <= best_d:
                best = (cx, cy)
                best_d = d
        return best
    out = []
    for seg in segs:
        snapped = [_snap(p) for p in seg]
        cleaned = [snapped[0]]
        for p in snapped[1:]:
            if p != cleaned[-1]:
                cleaned.append(p)
        if len(cleaned) >= 2:
            out.append(cleaned)
    return out


def outline_polygons_from_tree(tree: list[Any]) -> dict[str, Any]:
    """Return the true board outline polygon, including cutouts, from Edge.Cuts."""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union

    raw_segs = _edge_segments(tree)
    circle_rings = []
    path_segs = []
    for seg in raw_segs:
        if len(seg) >= 8 and seg[0] == seg[-1]:
            # Closed rings from circles/rects/polys. Circles are usually holes.
            xs = [p[0] for p in seg]
            ys = [p[1] for p in seg]
            w = max(xs) - min(xs)
            h = max(ys) - min(ys)
            if w < 12 and h < 12 and abs(w - h) < 0.4:
                circle_rings.append(seg)
                continue
        path_segs.append(seg)
    segs = _snap_segs(path_segs)
    lines = [LineString(s) for s in segs if len(s) >= 2]
    outline = []
    holes = []
    poly = None
    if lines:
        merged = unary_union(lines)
        polys = list(polygonize(merged))
        if not polys:
            # Last resort: buffer the linework into a thin shell and take exterior.
            try:
                shell_buf = merged.buffer(0.02)
                if shell_buf.geom_type == "Polygon":
                    polys = [shell_buf]
                elif shell_buf.geom_type == "MultiPolygon":
                    polys = list(shell_buf.geoms)
            except Exception:
                polys = []
        if polys:
            polys.sort(key=lambda p: p.area, reverse=True)
            shell = polys[0]
            cutouts = []
            for p in polys[1:]:
                if shell.contains(p.centroid) and p.area < shell.area * 0.95:
                    cutouts.append(p)
            for ring in circle_rings:
                hole = Polygon(ring)
                if hole.is_valid and shell.contains(hole.centroid) and hole.area < shell.area * 0.5:
                    cutouts.append(hole)
            if cutouts:
                interiors = []
                for c in cutouts:
                    if c.exterior is not None:
                        interiors.append(list(c.exterior.coords))
                poly = Polygon(shell.exterior.coords, interiors)
                if not poly.is_valid:
                    poly = poly.buffer(0)
            else:
                poly = shell
            if poly.geom_type == "MultiPolygon":
                poly = max(poly.geoms, key=lambda g: g.area)
            outline = [[float(x), float(y)] for x, y in poly.exterior.coords]
            holes = [[[float(x), float(y)] for x, y in ring.coords] for ring in poly.interiors]
    bbox = None
    if poly is not None and not poly.is_empty:
        minx, miny, maxx, maxy = poly.bounds
        bbox = [float(minx), float(miny), float(maxx), float(maxy)]
    return {
        "outline": outline,
        "cutouts": holes,
        "bbox": bbox,
        "n_edge_segments": len(raw_segs),
        "area_mm2": float(poly.area) if poly is not None else 0.0,
        "wkt": poly.wkt if poly is not None else None,
    }


def _fp_draw_pts(node: list[Any], fx: float, fy: float, frot: float) -> list[tuple[float, float]]:
    kind = node[0]
    start, end, mid, center = _start_end_mid(node)
    local: list[tuple[float, float]] = []
    if kind in ("fp_line", "fp_rect") and start and end:
        local = _rect_pts(start, end) if kind == "fp_rect" else [start, end]
    elif kind == "fp_arc" and start and end:
        local = _discretize_arc(start, mid, end, center)
    elif kind == "fp_circle" and center and end:
        local = _circle_pts(center, end)
    elif kind in ("fp_poly", "fp_curve"):
        local = _pts_from_node(node)
    world = []
    for lx, ly in local:
        world.append(pad_world(fx, fy, frot, lx, ly))
    return world


def courtyard_from_footprint(
    node: list[Any], fx: float, fy: float, frot: float, side: str
) -> dict[str, Any]:
    want = "B.CrtYd" if side == "bottom" else "F.CrtYd"
    pts: list[tuple[float, float]] = []
    rings: list[list[tuple[float, float]]] = []
    for ch in node[1:]:
        if not (isinstance(ch, list) and ch):
            continue
        if ch[0] not in ("fp_line", "fp_rect", "fp_poly", "fp_circle", "fp_arc", "fp_curve"):
            continue
        layer = _layer_of(ch)
        if want not in layer and "CrtYd" not in layer:
            continue
        if side == "bottom" and "F.CrtYd" in layer:
            continue
        if side == "top" and "B.CrtYd" in layer:
            continue
        item_pts = _fp_draw_pts(ch, fx, fy, frot)
        pts.extend(item_pts)
        if item_pts:
            rings.append(item_pts)
    if len(pts) < 2:
        return {"pts": [], "w_mm": 0.0, "h_mm": 0.0, "bbox": None, "from_fp": False}
    try:
        from shapely.geometry import LineString, Polygon
        from shapely.ops import polygonize, unary_union

        segs = []
        for ring in rings:
            if len(ring) >= 4 and ring[0] == ring[-1]:
                poly = Polygon(ring)
                if poly.is_valid and poly.area > 0:
                    pts = list(poly.exterior.coords)
                    break
            for i in range(len(ring) - 1):
                segs.append(LineString([ring[i], ring[i + 1]]))
        else:
            if segs:
                polys = [p for p in polygonize(unary_union(segs)) if p.area > 0]
                if polys:
                    poly = max(polys, key=lambda p: p.area)
                    pts = list(poly.exterior.coords)
    except Exception:
        pass
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bbox = [min(xs), min(ys), max(xs), max(ys)]
    return {
        "pts": [[float(x), float(y)] for x, y in pts],
        "w_mm": float(bbox[2] - bbox[0]),
        "h_mm": float(bbox[3] - bbox[1]),
        "bbox": bbox,
        "from_fp": True,
    }


def outline_from_pcbnew(path: Path) -> dict[str, Any] | None:
    try:
        import pcbnew
    except ImportError:
        return None
    board = pcbnew.LoadBoard(str(path))
    poly = pcbnew.SHAPE_POLY_SET()
    if not board.GetBoardPolygonOutlines(poly, False) or poly.OutlineCount() < 1:
        return None
    outline = []
    chain = poly.COutline(0)
    for i in range(chain.PointCount()):
        pt = chain.CPoint(i)
        outline.append([pt.x / 1e6, pt.y / 1e6])
    if outline and outline[0] != outline[-1]:
        outline.append(outline[0])
    holes = []
    for h in range(poly.HoleCount(0)):
        ring = []
        hole = poly.CHole(0, h)
        for i in range(hole.PointCount()):
            pt = hole.CPoint(i)
            ring.append([pt.x / 1e6, pt.y / 1e6])
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])
        holes.append(ring)
    bbox = None
    area = 0.0
    try:
        from shapely.geometry import Polygon

        shp = Polygon(outline, holes)
        area = float(shp.area)
        minx, miny, maxx, maxy = shp.bounds
        bbox = [float(minx), float(miny), float(maxx), float(maxy)]
    except Exception:
        xs = [p[0] for p in outline]
        ys = [p[1] for p in outline]
        if xs:
            bbox = [min(xs), min(ys), max(xs), max(ys)]
    return {
        "outline": outline,
        "cutouts": holes,
        "bbox": bbox,
        "n_edge_segments": None,
        "area_mm2": area,
        "wkt": None,
        "source": "kicad_pcb_pcbnew",
    }


def _polyset_rings(poly) -> list[dict[str, Any]]:
    rings = []
    if poly is None:
        return rings
    n = int(poly.OutlineCount()) if hasattr(poly, "OutlineCount") else 0
    for i in range(n):
        ol = poly.COutline(i)
        pts = [[ol.CPoint(j).x / 1e6, ol.CPoint(j).y / 1e6] for j in range(ol.PointCount())]
        if pts and pts[0] != pts[-1]:
            pts.append(pts[0])
        holes = []
        nh = int(poly.HoleCount(i)) if hasattr(poly, "HoleCount") else 0
        for h in range(nh):
            ho = poly.CHole(i, h)
            hpts = [[ho.CPoint(j).x / 1e6, ho.CPoint(j).y / 1e6] for j in range(ho.PointCount())]
            if hpts and hpts[0] != hpts[-1]:
                hpts.append(hpts[0])
            if len(hpts) >= 4:
                holes.append(hpts)
        if len(pts) >= 4:
            rings.append({"pts": pts, "holes": holes})
    return rings


def attach_pcbnew_geometry(board_rec: dict[str, Any], path: Path) -> dict[str, Any]:
    """Replace pad world positions and courtyard polygons with KiCad pcbnew values.

    The text parser follows drawing centre-lines. KiCad courtyard DRC uses the
    courtyard polygon from pcbnew, which differs by the courtyard stroke.
    Pads are matched by footprint order so duplicate pad numbers stay distinct.
    """
    try:
        import pcbnew
    except ImportError:
        return board_rec
    board = pcbnew.LoadBoard(str(path))
    if board is None:
        return board_rec
    unused_fps = list(board.GetFootprints())
    for part in board_rec.get("parts") or []:
        ref = part.get("reference") or ""
        px = float(part.get("x_mm") or 0.0)
        py = float(part.get("y_mm") or 0.0)
        best_i = None
        best_d = 1e18
        for i, cand in enumerate(unused_fps):
            if cand.GetReference() != ref:
                continue
            pos = cand.GetPosition()
            d = (pos.x / 1e6 - px) ** 2 + (pos.y / 1e6 - py) ** 2
            if d < best_d:
                best_d = d
                best_i = i
        if best_i is None:
            continue
        fp = unused_fps.pop(best_i)
        kpads = list(fp.Pads())
        pads = part.get("pads") or []
        if len(kpads) == len(pads):
            pairs = list(zip(pads, kpads))
        else:
            unused = list(kpads)
            pairs = []
            for pad in pads:
                num = str(pad.get("number") or "")
                best_i = None
                best_d = 1e9
                for i, kp in enumerate(unused):
                    if str(kp.GetNumber()) != num:
                        continue
                    pos = kp.GetPosition()
                    d = (float(pad.get("x_mm") or 0) - pos.x / 1e6) ** 2 + (
                        float(pad.get("y_mm") or 0) - pos.y / 1e6
                    ) ** 2
                    if d < best_d:
                        best_d = d
                        best_i = i
                if best_i is None:
                    continue
                pairs.append((pad, unused.pop(best_i)))
        fx = float(fp.GetPosition().x) / 1e6
        fy = float(fp.GetPosition().y) / 1e6
        frot = float(fp.GetOrientationDegrees())
        part["x_mm"] = fx
        part["y_mm"] = fy
        part["rotation_deg"] = frot
        part["side"] = "bottom" if fp.IsFlipped() else "top"
        part["layer"] = "B.Cu" if fp.IsFlipped() else "F.Cu"
        for pad, kp in pairs:
            pos = kp.GetPosition()
            wx, wy = pos.x / 1e6, pos.y / 1e6
            pad["x_mm"] = wx
            pad["y_mm"] = wy
            lx, ly = unrotate_local(wx - fx, wy - fy, frot)
            pad["lx_mm"] = lx
            pad["ly_mm"] = ly
            try:
                kname = kp.GetNetname() or ""
            except Exception:
                kname = ""
            # Keep a parser net name when pcbnew returns an empty name.
            if kname:
                pad["net_name"] = kname
            elif not pad.get("net_name"):
                pad["net_name"] = ""
        layer = pcbnew.B_CrtYd if fp.IsFlipped() else pcbnew.F_CrtYd
        rings = _polyset_rings(fp.GetCourtyard(layer))
        if not rings:
            part["courtyard"] = {
                "pts": [],
                "holes": [],
                "rings": [],
                "w_mm": 0.0,
                "h_mm": 0.0,
                "bbox": None,
                "from_fp": False,
                "source": "pcbnew",
            }
            continue
        all_pts = [p for ring in rings for p in ring["pts"]]
        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        bbox = [min(xs), min(ys), max(xs), max(ys)]
        part["courtyard"] = {
            "pts": rings[0]["pts"],
            "holes": rings[0]["holes"],
            "rings": rings,
            "w_mm": float(bbox[2] - bbox[0]),
            "h_mm": float(bbox[3] - bbox[1]),
            "bbox": bbox,
            "from_fp": True,
            "source": "pcbnew",
        }
    board_rec["geometry_source"] = "pcbnew"
    return board_rec


def load_place_board(path: Path) -> dict[str, Any]:
    """Load a placement graph record straight from a .kicad_pcb file.

    Pad coordinates use the KiCad rotation transform. Tracks and vias are
    omitted so a placement model cannot leak copper geometry.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    if "(footprint " not in text and "(module " in text:
        text = text.replace("(module ", "(footprint ")
    tree = parse_pcb_text(text)
    nets, name_to_id = collect_nets(tree)

    parts: list[dict[str, Any]] = []
    for ch in tree[1:]:
        if not (isinstance(ch, list) and ch and ch[0] in ("footprint", "module")):
            continue
        ref = ""
        value = ""
        for pr in _find_all(ch, "property"):
            if len(pr) >= 3 and pr[1] == "Reference":
                ref = str(pr[2])
            if len(pr) >= 3 and pr[1] == "Value":
                value = str(pr[2])
        for ft in _find_all(ch, "fp_text"):
            if len(ft) >= 3 and ft[1] == "reference":
                ref = str(ft[2])
            if len(ft) >= 3 and ft[1] == "value":
                value = str(ft[2])
        fx, fy, frot = _at(ch)
        layer = str(_prop(ch, "layer", "F.Cu"))
        side = "bottom" if str(layer).startswith("B") else "top"
        pads = []
        for pad in ch[1:]:
            if not (isinstance(pad, list) and pad and pad[0] == "pad" and len(pad) >= 4):
                continue
            px, py, prot = _at(pad)
            wx, wy = pad_world(fx, fy, frot, px, py)
            nid = _net_id(pad, name_to_id=name_to_id, nets=nets)
            net_name = nets.get(nid, "")
            for pch in pad[1:]:
                if isinstance(pch, list) and pch and pch[0] == "net":
                    if len(pch) >= 3:
                        net_name = str(pch[2])
                    elif len(pch) == 2 and not str(pch[1]).lstrip("-").isdigit():
                        net_name = str(pch[1])
            sx, sy = _size_xy(pad)
            copper_dx, copper_dy, copper_sx, copper_sy = _custom_copper_box(pad, sx, sy)
            pad_layers = []
            for layer_node in pad[1:]:
                if isinstance(layer_node, list) and layer_node and layer_node[0] == "layers":
                    pad_layers.extend(str(x) for x in layer_node[1:])
            copper = any(ly == "*.Cu" or ly.endswith(".Cu") for ly in pad_layers)
            pads.append(
                {
                    "number": str(pad[1]),
                    "type": str(pad[2]),
                    "shape": str(pad[3]),
                    "x_mm": wx,
                    "y_mm": wy,
                    "lx_mm": px,
                    "ly_mm": py,
                    "rot_deg": frot + prot,
                    "net": nid,
                    "net_name": net_name,
                    "sx_mm": sx,
                    "sy_mm": sy,
                    "copper_dx_mm": copper_dx,
                    "copper_dy_mm": copper_dy,
                    "copper_sx_mm": copper_sx,
                    "copper_sy_mm": copper_sy,
                    "copper": copper,
                    "layers": pad_layers,
                }
            )
        courtyard = courtyard_from_footprint(ch, fx, fy, frot, side)
        parts.append(
            {
                "reference": ref,
                "value": value,
                "footprint": str(ch[1]) if len(ch) > 1 else "",
                "layer": layer,
                "side": side,
                "locked": _locked_of(ch),
                "x_mm": fx,
                "y_mm": fy,
                "rotation_deg": frot,
                "pads": pads,
                "courtyard": courtyard,
                "n_pads": len(pads),
            }
        )

    keepouts = []
    for z in tree[1:]:
        if not (isinstance(z, list) and z and z[0] == "zone"):
            continue
        rec = _zone_record(z, name_to_id=name_to_id, nets=nets)
        if rec.get("keepout"):
            keepouts.append(rec)

    outline = outline_polygons_from_tree(tree)
    # If Edge.Cuts polygonize fails to close, take the outline from the same
    # .kicad_pcb through KiCad, which preserves cutouts.
    if not outline.get("outline") or float(outline.get("area_mm2") or 0) < 20:
        kicad_outline = outline_from_pcbnew(path)
        if kicad_outline and float(kicad_outline.get("area_mm2") or 0) > float(outline.get("area_mm2") or 0):
            outline = kicad_outline
    rec = {
        "path": str(path),
        "parts": parts,
        "nets": {str(k): v for k, v in nets.items()},
        "outline": outline,
        "keepouts": keepouts,
        "n_parts": len(parts),
    }
    return attach_pcbnew_geometry(rec, path)
