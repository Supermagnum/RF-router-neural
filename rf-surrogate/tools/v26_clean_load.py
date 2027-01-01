#!/usr/bin/env python3
"""Load the v26 cleaned graphs and RF records without training.

The placement loader repairs missing outlines and rebuilds nets from pads
when those repairs are possible. Boards that still fail are listed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from v26_clean_common import DATA, MANIFEST, ROOT as _ROOT  # noqa: E402

GRAPH_DIR = DATA / "graphs"
RF_DIR = DATA / "rf"
SAMPLE_DIR = DATA / "samples"


def repair_graph(graph: dict, pcb: Path | None = None) -> dict:
    """Repair outline area and net tables in place. Does not invent pad nets."""
    reasons = list(graph.get("loader_repair") or [])
    outline = dict(graph.get("outline") or {})
    area = float(outline.get("area_mm2") or 0.0)
    bbox = outline.get("bbox")
    if area < 20.0 and bbox and len(bbox) == 4:
        bw = abs(float(bbox[2]) - float(bbox[0]))
        bh = abs(float(bbox[3]) - float(bbox[1]))
        bbox_area = bw * bh
        if bbox_area >= 20.0:
            outline["area_mm2"] = float(bbox_area)
            outline["repair"] = "bbox_area_from_edge_cuts"
            graph["outline"] = outline
            reasons.append("outline_area_from_bbox")
            area = bbox_area
    if area < 20.0 and pcb is not None and pcb.exists():
        try:
            from kicad_pcb_parse import outline_from_pcbnew

            kout = outline_from_pcbnew(pcb)
        except Exception:
            kout = None
        if kout and float(kout.get("area_mm2") or 0.0) >= 20.0:
            graph["outline"] = kout
            reasons.append("outline_from_pcbnew")
            area = float(kout.get("area_mm2") or 0.0)
        elif kout and kout.get("bbox"):
            bb = kout["bbox"]
            bbox_area = abs(float(bb[2]) - float(bb[0])) * abs(float(bb[3]) - float(bb[1]))
            if bbox_area >= 20.0:
                kout = dict(kout)
                kout["area_mm2"] = float(bbox_area)
                kout["repair"] = "pcbnew_bbox_area"
                graph["outline"] = kout
                reasons.append("outline_from_pcbnew_bbox")
                area = bbox_area
    if area < 20.0:
        xs = []
        ys = []
        for part in graph.get("parts") or []:
            cy = (part.get("courtyard") or {}).get("bbox")
            if cy and len(cy) == 4:
                xs.extend([float(cy[0]), float(cy[2])])
                ys.extend([float(cy[1]), float(cy[3])])
            elif part.get("x_mm") is not None and part.get("y_mm") is not None:
                xs.append(float(part["x_mm"]))
                ys.append(float(part["y_mm"]))
        if xs and ys:
            bbox_area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            if bbox_area >= 20.0:
                outline = dict(graph.get("outline") or {})
                outline["bbox"] = [min(xs), min(ys), max(xs), max(ys)]
                outline["area_mm2"] = float(bbox_area)
                outline["repair"] = "footprint_bbox"
                if not outline.get("outline"):
                    outline["outline"] = [
                        [min(xs), min(ys)],
                        [max(xs), min(ys)],
                        [max(xs), max(ys)],
                        [min(xs), max(ys)],
                        [min(xs), min(ys)],
                    ]
                    outline["cutouts"] = outline.get("cutouts") or []
                graph["outline"] = outline
                reasons.append("outline_from_footprint_bbox")

    nets = dict(graph.get("nets") or {})
    if len(nets) < 3:
        rebuilt = {}
        for part in graph.get("parts") or []:
            ref = part.get("reference") or ""
            for pad in part.get("pads") or []:
                name = pad.get("net_name") or ""
                if not name or str(name).startswith("unconnected"):
                    continue
                rec = rebuilt.setdefault(name, {"class": "signal", "fanout": 0, "pads": []})
                rec["fanout"] += 1
                rec["pads"].append(f"{ref}.{pad.get('number')}")
        if len(rebuilt) > len(nets):
            graph["nets"] = rebuilt
            reasons.append("nets_rebuilt_from_pads")
    graph["loader_repair"] = reasons
    return graph


def graph_loader_status(graph: dict) -> tuple[bool, str | None]:
    outline = graph.get("outline") or {}
    area = float(outline.get("area_mm2") or 0.0)
    n_nets = len(graph.get("nets") or {})
    if area < 20.0 and n_nets < 3:
        return False, f"outline_area_{area:.3f}_and_nets_{n_nets}"
    if area < 20.0:
        return False, f"outline_area_{area:.3f}"
    if n_nets < 3:
        return False, f"nets_{n_nets}"
    return True, None


def load_v26_graphs(limit: int | None = None) -> tuple[list[dict], list[dict]]:
    manifest = json.loads((DATA / "manifest_boards.json").read_text())
    boards = manifest.get("boards") or []
    if limit:
        boards = boards[:limit]
    loaded = []
    failed = []
    for rec in boards:
        gid = rec["id"][:180]
        path = GRAPH_DIR / f"{gid}.json"
        if not path.exists():
            failed.append({"id": rec["id"], "pcb": rec.get("pcb"), "reason": "missing_graph"})
            continue
        graph = json.loads(path.read_text())
        pcb = _ROOT / rec["pcb"] if rec.get("pcb") else None
        graph = repair_graph(graph, pcb if pcb and pcb.exists() else None)
        ok, reason = graph_loader_status(graph)
        graph["_id"] = rec["id"]
        graph["_pcb"] = rec.get("pcb")
        graph["_design"] = rec.get("design_id")
        graph["_group"] = rec.get("group_id")
        graph["_split"] = rec.get("split")
        graph["_weight"] = float(rec.get("train_weight") or 1.0)
        if not ok:
            failed.append({"id": rec["id"], "pcb": rec.get("pcb"), "reason": reason, "repairs": graph.get("loader_repair")})
            continue
        loaded.append(graph)
    return loaded, failed


def load_v26_rf() -> list[dict]:
    rows = []
    if not RF_DIR.exists():
        return rows
    for path in sorted(RF_DIR.glob("*.json")):
        rows.append(json.loads(path.read_text()))
    return rows


def load_existing_training_rows():
    """Load RF rows through the existing v22 training loader. Does not train."""
    from gate_v22_final import load_rows
    from v22_features import ideal_s11_table

    try:
        ideal = ideal_s11_table()
    except Exception:
        ideal = {"VHF": {"145": 0.1, "870": 0.1}, "UHF": {"145": 0.1, "870": 0.1}, "VHF+UHF": {"145": 0.1, "870": 0.1}}
    return load_rows(ideal)


def load_existing_place_graphs():
    """Load v24 graphs through the existing placement loader. Does not train."""
    from train_place_v24 import load_graphs

    manifest = json.loads(MANIFEST.read_text())
    return load_graphs(manifest)
