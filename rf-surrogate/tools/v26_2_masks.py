#!/usr/bin/env python3
"""Per-part placement masks for v26_2_clean.

One bad part no longer drops the whole board. Masked parts stay in the graph
as context, but they are never placement or rotation targets and never count
in a score.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from v26_clean_build import courtyard_polygons, polygon_overlaps, run_drc

LOGO_RE = re.compile(r"(?i)(logo|silk|artwork|graphic|oshw|nintendo)")
MECH_RE = re.compile(r"(?i)(mountinghole|mounting.?hole|fiducial|testpoint|hole)")
EDGE_CONN_RE = re.compile(
    r"(?i)(sma|mcx|mmcx|u\.?fl|ufl|bnc|coax|edge.?mount|usb|header|jack|conn)"
)


def part_key(part: dict, index: int) -> str:
    ref = part.get("reference") or f"part{index}"
    return f"{ref}#{index}"


def outlines_from_pcbnew(pcb: Path) -> dict[str, Any]:
    import pcbnew

    board = pcbnew.LoadBoard(str(pcb))
    poly = pcbnew.SHAPE_POLY_SET()
    ok = bool(board.GetBoardPolygonOutlines(poly, False) and poly.OutlineCount() >= 1)
    outlines = []
    if ok:
        for i in range(poly.OutlineCount()):
            chain = poly.COutline(i)
            ring = [[chain.CPoint(j).x / 1e6, chain.CPoint(j).y / 1e6] for j in range(chain.PointCount())]
            if ring and ring[0] != ring[-1]:
                ring.append(ring[0])
            holes = []
            for h in range(poly.HoleCount(i)):
                hole = poly.CHole(i, h)
                hring = [[hole.CPoint(j).x / 1e6, hole.CPoint(j).y / 1e6] for j in range(hole.PointCount())]
                if hring and hring[0] != hring[-1]:
                    hring.append(hring[0])
                holes.append(hring)
            outlines.append({"outline": ring, "cutouts": holes})
    shapes = []
    for rec in outlines:
        try:
            shp = Polygon(rec["outline"], rec["cutouts"])
            if not shp.is_valid:
                shp = shp.buffer(0)
            if shp.area > 0:
                shapes.append(shp)
        except Exception:
            continue
    union = unary_union(shapes) if shapes else None
    bbox = None
    area = 0.0
    if union is not None and not union.is_empty:
        minx, miny, maxx, maxy = union.bounds
        bbox = [float(minx), float(miny), float(maxx), float(maxy)]
        area = float(union.area)
    return {
        "ok": ok,
        "n_outlines": len(outlines),
        "outlines": outlines,
        "bbox": bbox,
        "area_mm2": area,
        "shapes": shapes,
        "union": union,
    }


def stored_outline_check(graph: dict, pcb_info: dict | None) -> dict:
    stored = graph.get("outline") or {}
    stored_bbox = stored.get("bbox")
    stored_area = float(stored.get("area_mm2") or 0.0)
    stored_pts = len(stored.get("outline") or [])
    rec = {
        "stored_bbox": stored_bbox,
        "stored_area_mm2": stored_area,
        "stored_n_pts": stored_pts,
        "stored_cutouts": len(stored.get("cutouts") or []),
        "pcbnew_ok": bool(pcb_info and pcb_info.get("ok")),
        "pcbnew_n_outlines": None if not pcb_info else pcb_info.get("n_outlines"),
        "pcbnew_bbox": None if not pcb_info else pcb_info.get("bbox"),
        "pcbnew_area_mm2": None if not pcb_info else pcb_info.get("area_mm2"),
        "panel": bool(pcb_info and int(pcb_info.get("n_outlines") or 0) > 1),
        "arcs_or_complex": stored_pts > 8,
        "mismatch": False,
        "reason": None,
    }
    if pcb_info and pcb_info.get("bbox") and stored_bbox:
        sb = [float(x) for x in stored_bbox]
        pb = [float(x) for x in pcb_info["bbox"]]
        delta = max(abs(sb[i] - pb[i]) for i in range(4))
        rec["bbox_delta_mm"] = delta
        if delta > 1.0 or (pcb_info.get("n_outlines") or 1) > 1:
            rec["mismatch"] = True
            rec["reason"] = "stored_outline_differs_from_pcbnew_or_panel"
    elif pcb_info and pcb_info.get("ok") and not stored_bbox:
        rec["mismatch"] = True
        rec["reason"] = "stored_outline_missing"
    return rec


def _shape_contains(shapes, x: float, y: float, margin: float = 0.5) -> bool:
    pt = Point(float(x), float(y))
    for shp in shapes or []:
        try:
            if shp.buffer(margin).contains(pt) or shp.buffer(margin).touches(pt):
                return True
        except Exception:
            continue
    return False


def classify_outside_part(part: dict, panel: bool, on_any_outline: bool) -> str:
    blob = f"{part.get('reference') or ''} {part.get('value') or ''} {part.get('footprint') or ''}"
    kind = part.get("kind") or ""
    n_pads = int(part.get("n_pads") or len(part.get("pads") or []))
    if kind == "mechanical" or MECH_RE.search(blob) or str(part.get("reference") or "").upper().startswith(("H", "MH", "FID", "TP")):
        return "logo_or_mechanical"
    if n_pads <= 0 or LOGO_RE.search(blob) or str(part.get("reference") or "").upper().startswith("REF"):
        return "logo_or_mechanical"
    if kind == "connector" or EDGE_CONN_RE.search(blob) or str(part.get("reference") or "").upper().startswith(("J", "P")):
        return "edge_connector"
    return "genuinely_unplaced"


def _is_edge_connector(part: dict) -> bool:
    blob = f"{part.get('reference') or ''} {part.get('value') or ''} {part.get('footprint') or ''}"
    kind = part.get("kind") or ""
    if kind == "connector" or EDGE_CONN_RE.search(blob):
        return True
    return str(part.get("reference") or "").upper().startswith(("J", "P"))


def heap_unplaced(parts: list[dict], masked_keys: set[str]) -> bool:
    pts = []
    for i, part in enumerate(parts):
        key = part_key(part, i)
        if key not in masked_keys:
            continue
        if part.get("mask_reason") != "genuinely_unplaced":
            continue
        if part.get("x_mm") is None or part.get("y_mm") is None:
            pts.append((0.0, 0.0))
        else:
            pts.append((float(part["x_mm"]), float(part["y_mm"])))
    if len(pts) < 3:
        return False
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    return span < 25.0


def _part_indices_from_drc_item(item: dict, parts: list[dict]) -> set[int]:
    """Match courtyard DRC items to part indices by reference and position.

    Panel boards reuse references, so a reference alone would mask every copy.
    """
    hits: set[int] = set()
    for sub in item.get("items") or []:
        desc = str(sub.get("description") or "")
        m = re.search(r"Footprint\s+(\S+)", desc)
        if not m:
            continue
        ref = m.group(1)
        pos = sub.get("pos") or {}
        cands = [i for i, part in enumerate(parts) if (part.get("reference") or "") == ref]
        if not cands:
            continue
        if len(cands) == 1:
            hits.add(cands[0])
            continue
        if pos.get("x") is None or pos.get("y") is None:
            continue
        best = None
        best_d = None
        px, py = float(pos["x"]), float(pos["y"])
        for i in cands:
            part = parts[i]
            if part.get("x_mm") is None or part.get("y_mm") is None:
                continue
            d = (float(part["x_mm"]) - px) ** 2 + (float(part["y_mm"]) - py) ** 2
            if best_d is None or d < best_d:
                best_d = d
                best = i
        if best is not None:
            hits.add(best)
    return hits


def apply_part_masks(
    graph: dict,
    pcb: Path | None,
    drc_dir: Path,
    gid: str,
    previous_flags: list[str] | None = None,
) -> dict:
    pcb_info = None
    if pcb is not None and pcb.exists():
        try:
            pcb_info = outlines_from_pcbnew(pcb)
        except Exception as exc:
            pcb_info = {"ok": False, "reason": str(exc), "shapes": [], "n_outlines": 0}
    outline_check = stored_outline_check(graph, pcb_info)
    if pcb_info and pcb_info.get("ok") and pcb_info.get("bbox"):
        primary = (pcb_info.get("outlines") or [{}])[0]
        graph["outline"] = {
            "outline": primary.get("outline") or (graph.get("outline") or {}).get("outline"),
            "cutouts": primary.get("cutouts") or [],
            "bbox": pcb_info.get("bbox"),
            "area_mm2": pcb_info.get("area_mm2"),
            "n_outlines": pcb_info.get("n_outlines"),
            "panel_outlines": pcb_info.get("outlines"),
            "source": "pcbnew_all_outlines",
        }
    shapes = (pcb_info or {}).get("shapes") or []
    panel = bool(pcb_info and int(pcb_info.get("n_outlines") or 0) > 1)
    primary_shape = shapes[0] if shapes else None

    parts = graph.get("parts") or []
    outside_rows = []
    for i, part in enumerate(parts):
        part["part_index"] = i
        part["masked"] = False
        part["ignored"] = False
        part["fixed"] = bool(part.get("locked"))
        part["placement_target"] = True
        part["mask_reason"] = None
        x, y = part.get("x_mm"), part.get("y_mm")
        if x is None or y is None:
            part["masked"] = True
            part["placement_target"] = False
            part["mask_reason"] = "genuinely_unplaced"
            outside_rows.append({"ref": part.get("reference"), "class": "genuinely_unplaced"})
            continue
        on_primary = True
        on_any = True
        if shapes:
            on_any = _shape_contains(shapes, float(x), float(y), 0.5)
            on_primary = _shape_contains([primary_shape] if primary_shape is not None else [], float(x), float(y), 0.5)
        if panel and on_any and not on_primary:
            part["ignored"] = True
            part["placement_target"] = False
            part["mask_reason"] = "panel_part"
            outside_rows.append({"ref": part.get("reference"), "class": "panel_part"})
            continue
        if shapes and not on_any:
            klass = classify_outside_part(part, panel, on_any)
            outside_rows.append({"ref": part.get("reference"), "class": klass, "x_mm": x, "y_mm": y})
            if klass == "edge_connector":
                part["fixed"] = True
                part["locked"] = True
                part["placement_target"] = False
                part["mask_reason"] = "edge_connector_fixed"
            elif klass in {"logo_or_mechanical", "panel_part"}:
                part["ignored"] = True
                part["placement_target"] = False
                part["mask_reason"] = klass
            else:
                part["masked"] = True
                part["placement_target"] = False
                part["mask_reason"] = "genuinely_unplaced"
        elif _is_edge_connector(part) and part.get("rf_connector"):
            # Edge RF connectors stay in the graph as fixed parts.
            if shapes and primary_shape is not None:
                try:
                    if not primary_shape.contains(Point(float(x), float(y))):
                        part["fixed"] = True
                        part["locked"] = True
                        part["placement_target"] = False
                        part["mask_reason"] = "edge_connector_fixed"
                except Exception:
                    pass

    overlap_hits = polygon_overlaps(graph)
    prev = set(previous_flags or graph.get("flags") or [])
    need_drc = bool(overlap_hits) or bool(
        prev & {"courtyard_overlap", "overlap_kept_no_drc", "intentional_overlap"}
    )
    drc = None
    if pcb is not None and pcb.exists() and need_drc:
        drc = run_drc(pcb, drc_dir / f"{gid[:120]}.json")
    drc_n = None if drc is None else drc.get("n_courtyard")
    if need_drc and drc is not None and not drc.get("n_courtyard"):
        graph["overlap_note"] = "kicad_drc_reports_no_courtyard_error"
        graph["drc_courtyard_n"] = 0
    elif need_drc and drc is not None and drc.get("n_courtyard"):
        graph["drc_courtyard_n"] = drc.get("n_courtyard")
        hit_idx = set()
        for item in drc.get("courtyard") or []:
            hit_idx |= _part_indices_from_drc_item(item, parts)
        if not hit_idx:
            refs = set()
            for hit in overlap_hits:
                refs.add(hit.get("a"))
                refs.add(hit.get("b"))
            for i, part in enumerate(parts):
                if part.get("reference") in refs:
                    hit_idx.add(i)
        for i, part in enumerate(parts):
            if i in hit_idx and not part.get("ignored"):
                part["masked"] = True
                part["placement_target"] = False
                part["mask_reason"] = part.get("mask_reason") or "courtyard_overlap"
    elif need_drc and drc is None:
        graph["drc_courtyard_n"] = None
        graph["overlap_note"] = "drc_not_run"
    else:
        graph["drc_courtyard_n"] = 0 if drc is None else drc_n
    graph["need_drc"] = need_drc

    n_parts = len(parts)
    n_masked = sum(1 for p in parts if p.get("masked"))
    n_ignored = sum(1 for p in parts if p.get("ignored"))
    n_fixed = sum(1 for p in parts if p.get("fixed") or p.get("locked"))
    masked_keys = {part_key(p, i) for i, p in enumerate(parts) if p.get("masked")}
    counted = [p for p in parts if not p.get("ignored")]
    n_counted = len(counted) or 1
    mask_frac = n_masked / n_counted
    rf_targets = [
        p
        for p in parts
        if p.get("rf") and p.get("placement_target") and not p.get("masked") and not p.get("ignored")
    ]
    keep_out_reasons = []
    if mask_frac > 0.20:
        keep_out_reasons.append("more_than_20_percent_parts_masked")
    if heap_unplaced(parts, masked_keys):
        keep_out_reasons.append("unplaced_parts_in_a_heap")
    if need_drc and graph.get("drc_courtyard_n") is None:
        keep_out_reasons.append("courtyard_overlap_without_drc_judge")
    loader_ok = True
    outline_area = float((graph.get("outline") or {}).get("area_mm2") or 0.0)
    n_nets = len(graph.get("nets") or {})
    if outline_area < 20.0 or n_nets < 3:
        loader_ok = False
        keep_out_reasons.append("unfinished_or_loader_fail")
    usable_place = loader_ok and not keep_out_reasons
    usable_rf_place = usable_place and graph.get("placement_kind") == "rf_placement" and not graph.get("rf_uncertain")
    if usable_rf_place and len(rf_targets) < 3:
        usable_rf_place = False
        keep_out_reasons.append("fewer_than_3_rf_target_parts")
        # RF training keep-out does not by itself drop general placing unless
        # the board is rf_placement. General boards still need placing usable.
    graph["usable_for_placing"] = bool(usable_place)
    graph["usable_for_rotation"] = bool(usable_place)
    graph["usable_for_rf_placing"] = bool(usable_rf_place)
    graph["part_mask_summary"] = {
        "n_parts": n_parts,
        "n_masked": n_masked,
        "n_ignored": n_ignored,
        "n_fixed": n_fixed,
        "mask_fraction": mask_frac,
        "n_rf_targets": len(rf_targets),
        "keep_out_reasons": keep_out_reasons,
        "outside": outside_rows,
        "outline_check": {k: v for k, v in outline_check.items() if k != "shapes"},
        "drc_courtyard_n": graph.get("drc_courtyard_n"),
        "panel": panel,
    }
    graph["masked_refs"] = sorted({p.get("reference") for p in parts if p.get("masked")})
    graph["ignored_refs"] = sorted({p.get("reference") for p in parts if p.get("ignored")})
    graph["fixed_refs"] = sorted({p.get("reference") for p in parts if p.get("fixed") or p.get("locked")})
    return graph["part_mask_summary"]


def target_parts(graph: dict) -> list[dict]:
    return [
        p
        for p in graph.get("parts") or []
        if p.get("placement_target") and not p.get("masked") and not p.get("ignored")
    ]


def placement_loss_refs(graph: dict, pred: dict, truth: dict) -> tuple[float, int]:
    """Mean position error over target parts only. Masked parts add nothing."""
    total = 0.0
    n = 0
    for part in target_parts(graph):
        ref = part.get("reference")
        if ref not in pred or ref not in truth:
            continue
        dx = float(pred[ref]["x_mm"]) - float(truth[ref]["x_mm"])
        dy = float(pred[ref]["y_mm"]) - float(truth[ref]["y_mm"])
        total += math.hypot(dx, dy)
        n += 1
    return (total / n if n else 0.0), n
