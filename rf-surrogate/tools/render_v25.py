#!/usr/bin/env python3
"""Render v25 placement and chain PNGs. Reads board copies only."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MPoly
from matplotlib.patches import Rectangle
import pcbnew
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_graph_v24 import build_graph  # noqa: E402
from legal_place_v24 import rf_hops  # noqa: E402

OUT = ROOT / "out" / "v25_route"
IMG = OUT / "images"
BOARDS = OUT / "boards"

SDR_ORIG = BOARDS / "sdr-repeater_orig.kicad_pcb"
SDR_AFTER = BOARDS / "sdr-repeater_v24.kicad_pcb"
LINHT_ORIG = BOARDS / "linht-hw_orig.kicad_pcb"
LINHT_AFTER = BOARDS / "linht-hw_v24.kicad_pcb"

SDR_TX = {
    "U8", "C13", "C27", "L4", "L10", "L9", "L8", "U1", "U2",
    "C3", "C17", "C1", "C78", "C15", "U5", "R16", "R17",
}
SDR_RX = {
    "C12", "U10", "U11", "L16", "U12", "R15", "R13", "C35", "U4",
}
SDR_SHARED = {
    "J1", "U3", "C33", "L13", "FL1", "L12", "C31", "U7", "C29", "L11", "U6",
}
LINHT_TX = {"J4", "R17", "U13", "C52", "C54", "U7", "L7", "C55"}
LINHT_RX = {"C15", "C14", "U11", "U2", "L2"}
LINHT_SHARED = {"J1", "FL1", "U9", "IC1"}

SDR_OVERLAPS = [
    ("R45", "C73"),
    ("C75", "C16"),
    ("C75", "C77"),
    ("R49", "C76"),
    ("C72", "C74"),
    ("C16", "C76"),
    ("C76", "C77"),
    ("C74", "C73"),
]

COL_TX = "#d62728"
COL_RX = "#1f77b4"
COL_SHARED = "#2ca02c"
COL_LOCK = "#9467bd"
COL_OTHER = "#7f7f7f"
COL_MOVED = "#ff7f0e"
COL_PAD = "#c49a3c"
COL_PAD_GND = "#4c6b8a"


def mm(v: int) -> float:
    return v / 1e6


def load(pcb: Path):
    return pcbnew.LoadBoard(str(pcb))


def outline_pts(board) -> list[list[tuple[float, float]]]:
    rings = []
    outlines = pcbnew.SHAPE_POLY_SET()
    ok = board.GetBoardPolygonOutlines(outlines, True)
    if ok and outlines.OutlineCount():
        for i in range(outlines.OutlineCount()):
            ol = outlines.COutline(i)
            rings.append([(mm(ol.CPoint(j).x), mm(ol.CPoint(j).y)) for j in range(ol.PointCount())])
            for h in range(outlines.HoleCount(i)):
                hole = outlines.CHole(i, h)
                rings.append([(mm(hole.CPoint(j).x), mm(hole.CPoint(j).y)) for j in range(hole.PointCount())])
        return rings
    pts = []
    for d in board.GetDrawings():
        if d.GetLayer() != pcbnew.Edge_Cuts:
            continue
        if d.GetClass() == "PCB_SHAPE":
            s, e = d.GetStart(), d.GetEnd()
            pts.append((mm(s.x), mm(s.y)))
            pts.append((mm(e.x), mm(e.y)))
    if pts:
        rings.append(pts)
    return rings


def courtyard_pts(fp) -> list[tuple[float, float]]:
    cy = fp.GetCourtyard(pcbnew.B_CrtYd if fp.IsFlipped() else pcbnew.F_CrtYd)
    if not cy or not cy.OutlineCount():
        return []
    ol = cy.COutline(0)
    return [(mm(ol.CPoint(i).x), mm(ol.CPoint(i).y)) for i in range(ol.PointCount())]


def pad_box(pad) -> tuple[float, float, float, float, float]:
    pos = pad.GetPosition()
    size = pad.GetSize()
    rot = pad.GetOrientationDegrees()
    return mm(pos.x), mm(pos.y), mm(size.x), mm(size.y), rot


def pad_corners(x, y, sx, sy, rot) -> list[tuple[float, float]]:
    hx, hy = 0.5 * sx, 0.5 * sy
    local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    th = math.radians(rot)
    c, s = math.cos(th), math.sin(th)
    out = []
    for lx, ly in local:
        # KiCad Y-down: clockwise rotation
        rx = lx * c + ly * s
        ry = -lx * s + ly * c
        out.append((x + rx, y + ry))
    return out


def is_gnd(name: str) -> bool:
    n = (name or "").upper()
    return n == "GND" or n.endswith("GND") or n.startswith("GND")


def collect_parts(board, extra_locked: set | None = None) -> dict:
    extra_locked = extra_locked or set()
    out = {}
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        pos = fp.GetPosition()
        pads = []
        for pad in fp.Pads():
            x, y, sx, sy, rot = pad_box(pad)
            pads.append(
                {
                    "num": pad.GetNumber(),
                    "net": pad.GetNetname(),
                    "x": x,
                    "y": y,
                    "sx": sx,
                    "sy": sy,
                    "rot": rot,
                    "npth": pad.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH,
                }
            )
        out[ref] = {
            "x": mm(pos.x),
            "y": mm(pos.y),
            "rot": float(fp.GetOrientationDegrees()),
            "locked": bool(fp.IsLocked()) or ref in extra_locked,
            "flipped": bool(fp.IsFlipped()),
            "courtyard": courtyard_pts(fp),
            "pads": pads,
        }
    return out


def pad_xy_map(parts: dict) -> dict:
    m = {}
    for ref, rec in parts.items():
        for pad in rec["pads"]:
            if pad["npth"]:
                continue
            key = f"{ref}.{pad['num']}"
            # Prefer a non-ground pad when numbers repeat.
            if key in m and is_gnd(m[key][2]) and not is_gnd(pad["net"]):
                m[key] = (pad["x"], pad["y"], pad["net"])
            elif key not in m:
                m[key] = (pad["x"], pad["y"], pad["net"])
    return m


def unique_hops(hops) -> list[tuple[str, str, str]]:
    seen = set()
    out = []
    for a, b, net in hops:
        key = tuple(sorted((a, b))) + (net,)
        if key in seen:
            continue
        seen.add(key)
        out.append((a, b, net))
    return out


def hop_role(a: str, b: str, tx: set, rx: set, shared: set) -> str:
    ra, rb = a.split(".", 1)[0], b.split(".", 1)[0]
    if ra in tx or rb in tx:
        if ra in rx or rb in rx:
            return "shared"
        return "tx"
    if ra in rx or rb in rx:
        return "rx"
    if ra in shared or rb in shared:
        return "shared"
    return "shared"


def role_color(role: str) -> str:
    return {"tx": COL_TX, "rx": COL_RX, "shared": COL_SHARED}.get(role, COL_OTHER)


def part_face(ref: str, rec: dict, tx: set, rx: set, shared: set) -> str:
    if rec.get("locked"):
        return COL_LOCK
    if ref in tx:
        return COL_TX
    if ref in rx:
        return COL_RX
    if ref in shared:
        return COL_SHARED
    return "#d0d0d0"


def rf_crop(parts: dict, rf: set, pad: float = 8.0) -> tuple[float, float, float, float]:
    xs, ys = [], []
    for ref in rf:
        rec = parts.get(ref)
        if not rec:
            continue
        if rec["courtyard"]:
            xs.extend(p[0] for p in rec["courtyard"])
            ys.extend(p[1] for p in rec["courtyard"])
        else:
            xs.append(rec["x"])
            ys.append(rec["y"])
    return min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad


def union_crop(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def in_crop(rec, crop) -> bool:
    x0, y0, x1, y1 = crop
    if rec["courtyard"]:
        xs = [p[0] for p in rec["courtyard"]]
        ys = [p[1] for p in rec["courtyard"]]
        return not (max(xs) < x0 or min(xs) > x1 or max(ys) < y0 or min(ys) > y1)
    return x0 <= rec["x"] <= x1 and y0 <= rec["y"] <= y1


def draw_outline(ax, rings, crop=None):
    for ring in rings:
        if len(ring) < 2:
            continue
        xs = [p[0] for p in ring] + [ring[0][0]]
        ys = [p[1] for p in ring] + [ring[0][1]]
        ax.plot(xs, ys, color="black", linewidth=1.4, zorder=2)


def draw_npth(ax, parts, crop=None):
    for rec in parts.values():
        for pad in rec["pads"]:
            if not pad["npth"]:
                continue
            if crop and not (crop[0] <= pad["x"] <= crop[2] and crop[1] <= pad["y"] <= crop[3]):
                continue
            r = 0.5 * max(pad["sx"], pad["sy"])
            circ = plt.Circle(
                (pad["x"], pad["y"]),
                r,
                fill=True,
                facecolor="white",
                edgecolor="black",
                linewidth=1.1,
                hatch="///",
                zorder=3,
            )
            ax.add_patch(circ)


def draw_parts(ax, parts, crop, tx, rx, shared, labels=True, highlight=None, fontsize=7.0):
    highlight = highlight or set()
    for ref, rec in parts.items():
        if crop and not in_crop(rec, crop):
            continue
        face = part_face(ref, rec, tx, rx, shared)
        if ref in highlight:
            face = COL_MOVED
        if rec["locked"] and ref not in highlight:
            face = COL_LOCK
        alpha = 0.45 if ref in highlight or ref in tx or ref in rx or ref in shared else 0.18
        if rec["locked"] and ref not in highlight:
            alpha = 0.22
        outline_pts_use = rec["courtyard"]
        if not outline_pts_use and (rec["locked"] or ref in tx or ref in rx or ref in shared or ref in highlight):
            xs, ys = [], []
            for pad in rec["pads"]:
                xs.extend([pad["x"] - 0.5 * pad["sx"], pad["x"] + 0.5 * pad["sx"]])
                ys.extend([pad["y"] - 0.5 * pad["sy"], pad["y"] + 0.5 * pad["sy"]])
            if xs:
                outline_pts_use = [
                    (min(xs) - 0.25, min(ys) - 0.25),
                    (max(xs) + 0.25, min(ys) - 0.25),
                    (max(xs) + 0.25, max(ys) + 0.25),
                    (min(xs) - 0.25, max(ys) + 0.25),
                ]
        if outline_pts_use:
            ax.add_patch(
                MPoly(
                    outline_pts_use,
                    closed=True,
                    facecolor=face,
                    edgecolor=COL_LOCK if rec["locked"] else ("#222222" if ref in highlight else face),
                    linewidth=1.4 if rec["locked"] or ref in highlight else 0.6,
                    alpha=alpha,
                    zorder=4,
                )
            )
        for pad in rec["pads"]:
            if pad["npth"]:
                continue
            corners = pad_corners(pad["x"], pad["y"], pad["sx"], pad["sy"], pad["rot"])
            ax.add_patch(
                MPoly(
                    corners,
                    closed=True,
                    facecolor=COL_PAD_GND if is_gnd(pad["net"]) else COL_PAD,
                    edgecolor="#333333",
                    linewidth=0.3,
                    alpha=0.9,
                    zorder=5,
                )
            )
        if labels:
            ax.text(
                rec["x"],
                rec["y"],
                ref,
                fontsize=fontsize,
                ha="center",
                va="center",
                color="#111111",
                zorder=7,
                fontweight="bold" if ref in highlight or rec["locked"] or ref in tx or ref in rx or ref in shared else "normal",
            )


def draw_hops(ax, hops, padmap, tx, rx, shared, numbered=True):
    rows = []
    for i, (a, b, net) in enumerate(hops, start=1):
        if a not in padmap or b not in padmap:
            continue
        ax_, ay, _ = padmap[a]
        bx, by, _ = padmap[b]
        role = hop_role(a, b, tx, rx, shared)
        color = role_color(role)
        ax.plot([ax_, bx], [ay, by], color=color, lw=1.8, zorder=6, solid_capstyle="round")
        dist = math.hypot(ax_ - bx, ay - by)
        dx, dy = bx - ax_, by - ay
        length = dist or 1.0
        nx, ny = -dy / length, dx / length
        sign = 1.0 if (i % 2 == 0) else -1.0
        off = 1.15 + 0.35 * (i % 3)
        mx = 0.5 * (ax_ + bx) + sign * off * nx
        my = 0.5 * (ay + by) + sign * off * ny
        label = f"{i} {dist:.2f}" if numbered else f"{dist:.2f}"
        ax.text(
            mx,
            my,
            label,
            fontsize=6.4,
            color=color,
            ha="center",
            va="center",
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor=color, linewidth=0.4, alpha=0.9),
        )
        rows.append((i, a, b, dist, role, net))
    return rows


def legend_handles(include_moved=False, include_lock=True):
    items = [
        Line2D([0], [0], color=COL_TX, lw=2, label="TX path"),
        Line2D([0], [0], color=COL_RX, lw=2, label="RX path"),
        Line2D([0], [0], color=COL_SHARED, lw=2, label="Shared path"),
    ]
    if include_lock:
        items.append(Line2D([0], [0], marker="s", color="none", markerfacecolor=COL_LOCK, markersize=9, label="Locked part"))
    if include_moved:
        items.append(Line2D([0], [0], marker="s", color="none", markerfacecolor=COL_MOVED, markersize=9, label="Moved part"))
    items.append(Line2D([0], [0], marker="s", color="none", markerfacecolor=COL_PAD, markersize=8, label="Signal pad"))
    items.append(Line2D([0], [0], marker="s", color="none", markerfacecolor=COL_PAD_GND, markersize=8, label="Ground pad"))
    return items


def save_fig(fig, path: Path, min_width=2400):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    from PIL import Image

    im = Image.open(path)
    w, h = im.size
    if w < min_width:
        scale = min_width / float(w)
        im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)
        im.save(path)
        w, h = im.size
    return {"path": str(path), "width": w, "height": h}


def apply_crop(ax, crop):
    ax.set_xlim(crop[0], crop[2])
    ax.set_ylim(crop[3], crop[1])  # KiCad Y down
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")


def render_area(
    pcb: Path,
    png: Path,
    title: str,
    crop,
    tx,
    rx,
    shared,
    hops=None,
    highlight=None,
    extra_locked=None,
):
    board = load(pcb)
    parts = collect_parts(board, extra_locked)
    rings = outline_pts(board)
    if hops:
        fig = plt.figure(figsize=(20.0, 12.5))
        gs = fig.add_gridspec(1, 2, width_ratios=[3.4, 1.15], wspace=0.06)
        ax = fig.add_subplot(gs[0, 0])
        ax_tab = fig.add_subplot(gs[0, 1])
        ax_tab.axis("off")
    else:
        fig, ax = plt.subplots(figsize=(16.0, 12.0))
        ax_tab = None
    draw_outline(ax, rings, crop)
    draw_npth(ax, parts, crop)
    draw_parts(ax, parts, crop, tx, rx, shared, highlight=highlight, fontsize=8.0)
    hop_rows = []
    if hops:
        hop_rows = draw_hops(ax, hops, pad_xy_map(parts), tx, rx, shared)
        ax.legend(handles=legend_handles(include_moved=bool(highlight)), loc="upper right", fontsize=8)
        lines = ["Hop  start-end              mm   path"]
        for i, a, b, dist, role, _net in hop_rows:
            lines.append(f"{i:2d}  {a}-{b:<10s}  {dist:6.2f}  {role}")
        ax_tab.text(
            0.0,
            1.0,
            "\n".join(lines),
            va="top",
            ha="left",
            family="DejaVu Sans Mono",
            fontsize=8.0,
            transform=ax_tab.transAxes,
        )
        ax_tab.set_title("Hop length (mm)", fontsize=10)
    apply_crop(ax, crop)
    ax.set_title(title)
    return save_fig(fig, png)


def render_full(pcb: Path, png: Path, title: str, moved: set, tx, rx, shared):
    board = load(pcb)
    parts = collect_parts(board)
    rings = outline_pts(board)
    xs, ys = [], []
    for ring in rings:
        xs.extend(p[0] for p in ring)
        ys.extend(p[1] for p in ring)
    for rec in parts.values():
        xs.append(rec["x"])
        ys.append(rec["y"])
    crop = (min(xs) - 4, min(ys) - 4, max(xs) + 4, max(ys) + 4)
    fig, ax = plt.subplots(figsize=(16.5, 11.0))
    draw_outline(ax, rings)
    draw_npth(ax, parts)
    draw_parts(ax, parts, None, tx, rx, shared, highlight=moved, fontsize=5.2)
    ax.legend(handles=legend_handles(include_moved=True), loc="upper right", fontsize=8)
    apply_crop(ax, crop)
    ax.set_title(title)
    return save_fig(fig, png)


def courtyard_poly(rec) -> Polygon | None:
    pts = rec.get("courtyard") or []
    if len(pts) < 3:
        return None
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    return p if not p.is_empty else None


def render_overlaps(pcb: Path, png: Path, pairs: list[tuple[str, str]]) -> dict:
    board = load(pcb)
    parts = collect_parts(board)
    n = len(pairs)
    cols = 4
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(18.0, 4.6 * rows))
    axes = axes.flatten()
    report = []
    for i, (a, b) in enumerate(pairs):
        ax = axes[i]
        pa, pb = courtyard_poly(parts[a]), courtyard_poly(parts[b])
        area = 0.0
        if pa is not None and pb is not None and pa.intersects(pb):
            inter = pa.intersection(pb)
            area = float(inter.area)
        xs, ys = [], []
        for ref in (a, b):
            rec = parts[ref]
            xs.extend(p[0] for p in rec["courtyard"] or [(rec["x"], rec["y"])])
            ys.extend(p[1] for p in rec["courtyard"] or [(rec["x"], rec["y"])])
        pad = 1.4
        crop = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
        for ref, rec in parts.items():
            if not in_crop(rec, crop):
                continue
            face = "#ff9896" if ref in (a, b) else "#dddddd"
            if rec["courtyard"]:
                ax.add_patch(MPoly(rec["courtyard"], closed=True, facecolor=face, edgecolor="#333", linewidth=0.8, alpha=0.55))
            for pad in rec["pads"]:
                if pad["npth"]:
                    continue
                ax.add_patch(
                    MPoly(
                        pad_corners(pad["x"], pad["y"], pad["sx"], pad["sy"], pad["rot"]),
                        closed=True,
                        facecolor=COL_PAD,
                        edgecolor="#333",
                        linewidth=0.3,
                    )
                )
            if ref in (a, b):
                ax.text(rec["x"], rec["y"], ref, fontsize=11, ha="center", va="center", fontweight="bold")
        if pa is not None and pb is not None and pa.intersects(pb):
            inter = pa.intersection(pb)
            geoms = list(inter.geoms) if inter.geom_type == "MultiPolygon" else [inter]
            for g in geoms:
                if g.is_empty or g.geom_type != "Polygon":
                    continue
                ax.add_patch(MPoly(list(g.exterior.coords), closed=True, facecolor="#ff0000", edgecolor="#800000", alpha=0.7, zorder=6))
        apply_crop(ax, crop)
        ax.set_title(f"{a}-{b}  overlap {area:.4f} mm^2", fontsize=10)
        report.append({"a": a, "b": b, "area_mm2": area})
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle("SDR-repeater existing courtyard overlaps (unmoved non-RF parts)", fontsize=13)
    fig.tight_layout()
    meta = save_fig(fig, png)
    meta["overlaps"] = report
    return meta


def moved_refs(before: Path, after: Path) -> list[str]:
    a = collect_parts(load(before))
    b = collect_parts(load(after))
    out = []
    for ref, rec in b.items():
        src = a.get(ref)
        if not src:
            continue
        if abs(src["x"] - rec["x"]) > 0.01 or abs(src["y"] - rec["y"]) > 0.01 or abs(src["rot"] - rec["rot"]) > 0.05:
            out.append(ref)
    return sorted(out)


def main() -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    gs = build_graph(SDR_ORIG)
    gl = build_graph(LINHT_ORIG, lock_refs=["J1", "J4"])
    hs = unique_hops(rf_hops(gs))
    hl = unique_hops(rf_hops(gl))
    rf_s = set((gs.get("rf") or {}).get("rf_refs") or []) | set((gs.get("rf") or {}).get("shunt_refs") or [])
    rf_l = set((gl.get("rf") or {}).get("rf_refs") or []) | set((gl.get("rf") or {}).get("shunt_refs") or [])

    parts_sb = collect_parts(load(SDR_ORIG))
    parts_sa = collect_parts(load(SDR_AFTER))
    crop_s = union_crop(rf_crop(parts_sb, rf_s, pad=10.0), rf_crop(parts_sa, rf_s, pad=10.0))
    parts_lb = collect_parts(load(LINHT_ORIG), extra_locked={"J1", "J4"})
    parts_la = collect_parts(load(LINHT_AFTER), extra_locked={"J1", "J4"})
    crop_l = union_crop(rf_crop(parts_lb, rf_l, pad=8.0), rf_crop(parts_la, rf_l, pad=8.0))
    moved = moved_refs(SDR_ORIG, SDR_AFTER)

    results = []
    results.append(render_area(SDR_ORIG, IMG / "sdr_before.png", "SDR-repeater RF area, original placement", crop_s, SDR_TX, SDR_RX, SDR_SHARED))
    results.append(render_area(SDR_AFTER, IMG / "sdr_after.png", "SDR-repeater RF area, v24 placement", crop_s, SDR_TX, SDR_RX, SDR_SHARED))
    results.append(
        render_area(
            SDR_AFTER,
            IMG / "sdr_after_chain.png",
            "SDR-repeater v24 placement, numbered RF pad hops",
            crop_s,
            SDR_TX,
            SDR_RX,
            SDR_SHARED,
            hops=hs,
        )
    )
    results.append(
        render_full(
            SDR_AFTER,
            IMG / "sdr_after_full.png",
            "SDR-repeater whole board after v24 placement; moved parts highlighted",
            set(moved),
            SDR_TX,
            SDR_RX,
            SDR_SHARED,
        )
    )
    ov = render_overlaps(SDR_AFTER, IMG / "sdr_overlaps.png", SDR_OVERLAPS)
    results.append(ov)
    results.append(
        render_area(
            LINHT_ORIG,
            IMG / "linht_before.png",
            "LinHT-hw original placement, numbered RF pad hops",
            crop_l,
            LINHT_TX,
            LINHT_RX,
            LINHT_SHARED,
            hops=hl,
            extra_locked={"J1", "J4"},
        )
    )
    results.append(
        render_area(
            LINHT_AFTER,
            IMG / "linht_after.png",
            "LinHT-hw v24 chain-search seed 11, numbered RF pad hops",
            crop_l,
            LINHT_TX,
            LINHT_RX,
            LINHT_SHARED,
            hops=hl,
            extra_locked={"J1", "J4"},
        )
    )
    payload = {
        "sdr_crop_mm": list(crop_s),
        "linht_crop_mm": list(crop_l),
        "sdr_moved": moved,
        "sdr_hops": hs,
        "linht_hops": hl,
        "images": results,
    }
    (OUT / "phase1_images.json").write_text(json.dumps(payload, indent=2) + "\n")
    for rec in results:
        print(rec["path"], rec["width"], rec["height"])
    print("SDR moved", len(moved), moved)


if __name__ == "__main__":
    main()
