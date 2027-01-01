#!/usr/bin/env python3
"""Rebuild cleaned v26 training data. Does not train, route, or run openEMS.

Writes a new version under data/v26_clean/. Original samples, labels,
manifests, graphs and models are read only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_graph_v24 import RF_NET_RE, build_graph, net_class  # noqa: E402
from kicad_pcb_parse import parse_pcb, _find_all, _net_id, _prop, _zone_record  # noqa: E402
from v22_features import (  # noqa: E402
    FEATURE_KEYS,
    FIXED_FEATURE_KEYS,
    abs_s11_from_stage,
    band_s11_mask,
    missing_flags,
)
from v26_clean_common import (  # noqa: E402
    DATA,
    GRAPH_CACHE,
    MANIFEST,
    OUT,
    SAMPLES,
    family_key_from_repo,
    is_linht,
    is_sdr,
    license_allows_publish,
    rel_to_root,
    sha256_file,
    sha256_text,
    write_json,
)
from v26_clean_load import graph_loader_status, repair_graph  # noqa: E402

SPLIT_SEED = 20270101
VAL_FRACTION = 0.20
GROUP_CAP = 0.10
BANDS = (
    ("145", 145e6),
    ("435", 435e6),
    ("870", 870e6),
    ("1270", 1270e6),
    ("1296", 1296e6),
    ("1305", 1305e6),
)
LABEL = "labels_openems_embed_v22.json"


def log(msg: str) -> None:
    print(msg, flush=True)


def local_at(lab: dict, f_hz: float) -> dict | None:
    for st in ((lab.get("local") or {}).get("freq_stages")) or []:
        if st.get("stage") not in (None, "full_path"):
            continue
        if abs(float(st.get("f_Hz") or 0.0) - f_hz) < 1e6:
            return st
    return None


def source_info(sdir: Path, place: dict) -> dict:
    fam = place.get("family") or {}
    repo = fam.get("repo") or "unknown"
    chain = fam.get("chain") or "unknown"
    topology = (place.get("route_recipe") or {}).get("topology") or fam.get("source_id") or chain
    if repo == "gen-v2.2" or "__v22_" in sdir.name or sdir.name.startswith("genv22_"):
        group = f"gen-v2.2/{topology}"
        kind = "gen_v22"
    else:
        group = repo
        kind = "board"
    return {
        "repo": repo,
        "chain": chain,
        "tag": fam.get("tag") or "",
        "topology": topology,
        "band": place.get("band") or "",
        "kind": kind,
        "group": group,
        "family_key": family_key_from_repo(repo, str(place.get("source_pcb") or ""), sdir.name)
        if kind != "gen_v22"
        else group,
    }


def nm_to_mm(v) -> float:
    return float(v) / 1e6


def copper_from_pcbnew(pcb: Path) -> dict:
    import pcbnew

    board = pcbnew.LoadBoard(str(pcb))
    if board is None:
        raise RuntimeError("pcbnew_load_failed")
    tracks = []
    arcs = []
    vias = []
    for item in board.GetTracks():
        cls = item.GetClass()
        net = item.GetNetname() or ""
        if cls == "PCB_VIA":
            try:
                drill = nm_to_mm(item.GetDrill())
            except Exception:
                drill = nm_to_mm(item.GetDrillValue()) if hasattr(item, "GetDrillValue") else 0.0
            layers = []
            try:
                layers = [board.GetLayerName(item.TopLayer()), board.GetLayerName(item.BottomLayer())]
            except Exception:
                layers = ["F.Cu", "B.Cu"]
            try:
                size_nm = item.GetFrontWidth()
            except Exception:
                try:
                    size_nm = item.GetWidth(pcbnew.F_Cu)
                except Exception:
                    size_nm = item.GetWidth()
            vias.append(
                {
                    "x_mm": nm_to_mm(item.GetPosition().x),
                    "y_mm": nm_to_mm(item.GetPosition().y),
                    "size_mm": nm_to_mm(size_nm),
                    "drill_mm": float(drill),
                    "layers": layers,
                    "net": net,
                }
            )
        elif cls == "PCB_ARC":
            arcs.append(
                {
                    "start": [nm_to_mm(item.GetStart().x), nm_to_mm(item.GetStart().y)],
                    "mid": [nm_to_mm(item.GetMid().x), nm_to_mm(item.GetMid().y)],
                    "end": [nm_to_mm(item.GetEnd().x), nm_to_mm(item.GetEnd().y)],
                    "width_mm": nm_to_mm(item.GetWidth()),
                    "layer": board.GetLayerName(item.GetLayer()),
                    "net": net,
                }
            )
        else:
            tracks.append(
                {
                    "start": [nm_to_mm(item.GetStart().x), nm_to_mm(item.GetStart().y)],
                    "end": [nm_to_mm(item.GetEnd().x), nm_to_mm(item.GetEnd().y)],
                    "width_mm": nm_to_mm(item.GetWidth()),
                    "layer": board.GetLayerName(item.GetLayer()),
                    "net": net,
                }
            )
    zones = []
    for zone in board.Zones():
        if zone.GetIsRuleArea():
            continue
        outline = []
        try:
            poly = zone.Outline()
            if poly.OutlineCount() > 0:
                ol = poly.COutline(0)
                outline = [[nm_to_mm(ol.CPoint(i).x), nm_to_mm(ol.CPoint(i).y)] for i in range(ol.PointCount())]
        except Exception:
            outline = []
        layers = []
        try:
            ls = zone.GetLayerSet()
            for layer_id in ls.Seq():
                layers.append(board.GetLayerName(layer_id))
        except Exception:
            try:
                layers = [board.GetLayerName(zone.GetLayer())]
            except Exception:
                layers = []
        zones.append(
            {
                "outline": outline,
                "layers": layers,
                "layer": layers[0] if layers else "",
                "net": zone.GetNetname() or "",
            }
        )
    unconnected = None
    try:
        unconnected = int(board.GetConnectivity().GetUnconnectedCount(True))
    except Exception:
        try:
            board.BuildConnectivity()
            unconnected = int(board.GetConnectivity().GetUnconnectedCount(True))
        except Exception:
            unconnected = None
    return {
        "tracks": tracks,
        "arcs": arcs,
        "vias": vias,
        "zones": zones,
        "unconnected": unconnected,
        "n_footprints": len(list(board.GetFootprints())),
        "source": "pcbnew",
    }


def copper_from_parser(pcb: Path) -> dict:
    text = pcb.read_text(encoding="utf-8", errors="replace")
    if "(footprint " not in text and "(module " in text:
        text = text.replace("(module ", "(footprint ")
    from kicad_pcb_parse import parse_pcb_text

    tree = parse_pcb_text(text)
    nets: dict[int, str] = {}
    name_to_id: dict[str, int] = {}
    for n in _find_all(tree, "net"):
        if len(n) >= 3:
            try:
                nid = int(n[1])
                name = str(n[2])
                nets[nid] = name
                name_to_id[name] = nid
            except (TypeError, ValueError):
                pass
    tracks = []
    arcs = []
    vias = []
    for s in _find_all(tree, "segment"):
        st = next((c for c in s[1:] if isinstance(c, list) and c and c[0] == "start"), None)
        en = next((c for c in s[1:] if isinstance(c, list) and c and c[0] == "end"), None)
        if not st or not en:
            continue
        nid = _net_id(s, name_to_id=name_to_id, nets=nets)
        tracks.append(
            {
                "start": [float(st[1]), float(st[2])],
                "end": [float(en[1]), float(en[2])],
                "width_mm": float(_prop(s, "width", 0) or 0.2),
                "layer": str(_prop(s, "layer", "") or "F.Cu"),
                "net": nets.get(nid, ""),
            }
        )
    for a in _find_all(tree, "arc"):
        st = next((c for c in a[1:] if isinstance(c, list) and c and c[0] == "start"), None)
        md = next((c for c in a[1:] if isinstance(c, list) and c and c[0] == "mid"), None)
        en = next((c for c in a[1:] if isinstance(c, list) and c and c[0] == "end"), None)
        if not st or not en:
            continue
        nid = _net_id(a, name_to_id=name_to_id, nets=nets)
        rec = {
            "start": [float(st[1]), float(st[2])],
            "end": [float(en[1]), float(en[2])],
            "width_mm": float(_prop(a, "width", 0) or 0.2),
            "layer": str(_prop(a, "layer", "") or "F.Cu"),
            "net": nets.get(nid, ""),
        }
        if md:
            rec["mid"] = [float(md[1]), float(md[2])]
        arcs.append(rec)
    for v in _find_all(tree, "via"):
        at = next((c for c in v[1:] if isinstance(c, list) and c and c[0] == "at"), None)
        if not at:
            continue
        nid = _net_id(v, name_to_id=name_to_id, nets=nets)
        layers = []
        for ch in v[1:]:
            if isinstance(ch, list) and ch and ch[0] == "layers":
                layers = [str(x) for x in ch[1:]]
        vias.append(
            {
                "x_mm": float(at[1]),
                "y_mm": float(at[2]),
                "size_mm": float(_prop(v, "size", 0) or 0.6),
                "drill_mm": float(_prop(v, "drill", 0) or 0.3),
                "layers": layers or ["F.Cu", "B.Cu"],
                "net": nets.get(nid, ""),
            }
        )
    zones = []
    for z in tree[1:]:
        if not (isinstance(z, list) and z and z[0] == "zone"):
            continue
        rec = _zone_record(z, name_to_id=name_to_id, nets=nets)
        if rec.get("keepout"):
            continue
        zones.append(
            {
                "outline": rec.get("outline") or [],
                "layers": rec.get("layers") or [],
                "layer": (rec.get("layers") or [""])[0],
                "net": rec.get("net_name") or "",
            }
        )
    return {
        "tracks": tracks,
        "arcs": arcs,
        "vias": vias,
        "zones": zones,
        "unconnected": None,
        "n_footprints": None,
        "source": "parser",
    }


def routing_status(copper: dict) -> str:
    n_tracks = len(copper.get("tracks") or []) + len(copper.get("arcs") or [])
    n_vias = len(copper.get("vias") or [])
    if n_tracks == 0 and n_vias == 0:
        return "not_routed"
    unconnected = copper.get("unconnected")
    if unconnected == 0:
        return "fully_routed"
    if unconnected is None:
        return "partly_routed"
    return "partly_routed"


def rf_net_status(graph: dict, copper: dict) -> dict:
    copper_nets = set()
    for rec in (copper.get("tracks") or []) + (copper.get("arcs") or []) + (copper.get("vias") or []):
        name = rec.get("net") or ""
        if name:
            copper_nets.add(name)
    out = {}
    rf_refs = set((graph.get("rf") or {}).get("rf_refs") or [])
    for name, rec in (graph.get("nets") or {}).items():
        pads = rec.get("pads") or []
        refs = {p.split(".", 1)[0] for p in pads}
        is_rf = bool(RF_NET_RE.search(name or "")) or bool(refs & rf_refs)
        if not is_rf:
            continue
        routed = name in copper_nets
        out[name] = {
            "routed": routed,
            "status": "routed" if routed else "open",
            "good_connection_example": bool(routed),
            "reason": None if routed else "rf_net_has_no_track_or_via",
        }
    return out


def courtyard_polygons(part: dict):
    from shapely.geometry import Polygon

    cy = part.get("courtyard") or {}
    rings = cy.get("rings") or []
    polys = []
    if rings:
        for ring in rings:
            pts = ring.get("pts") or []
            if len(pts) >= 4:
                try:
                    poly = Polygon(pts, ring.get("holes") or [])
                    if poly.is_valid and poly.area > 0:
                        polys.append(poly)
                    else:
                        poly = poly.buffer(0)
                        if poly.area > 0:
                            polys.append(poly)
                except Exception:
                    continue
    else:
        pts = cy.get("pts") or []
        if len(pts) >= 4:
            try:
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                if poly.area > 0:
                    polys.append(poly)
            except Exception:
                pass
    return polys


def polygon_overlaps(graph: dict) -> list[dict]:
    parts = graph.get("parts") or []
    packed = []
    for i, part in enumerate(parts):
        polys = courtyard_polygons(part)
        packed.append((i, part, polys))
    hits = []
    for i in range(len(packed)):
        ia, pa, polya = packed[i]
        if not polya:
            continue
        for j in range(i + 1, len(packed)):
            ib, pb, polyb = packed[j]
            if not polyb:
                continue
            if (pa.get("side") or "top") != (pb.get("side") or "top"):
                continue
            area = 0.0
            contained = False
            for a in polya:
                for b in polyb:
                    try:
                        inter = a.intersection(b)
                        area += float(inter.area)
                        if a.contains(b) or b.contains(a):
                            contained = True
                    except Exception:
                        continue
            if area > 0.01:
                hits.append(
                    {
                        "a": pa.get("reference"),
                        "b": pb.get("reference"),
                        "area_mm2": area,
                        "contained": contained,
                        "kind_a": pa.get("kind"),
                        "kind_b": pb.get("kind"),
                    }
                )
    return hits


def intentional_overlap(hit: dict) -> str | None:
    kinds = {(hit.get("kind_a") or ""), (hit.get("kind_b") or "")}
    refs = f"{hit.get('a')} {hit.get('b')}".upper()
    if hit.get("contained"):
        return "one_courtyard_contains_the_other"
    if "mechanical" in kinds or "MH" in refs or "FID" in refs:
        return "mechanical_or_fiducial_courtyard"
    if "connector" in kinds and hit.get("area_mm2", 0) < 2.0:
        return "connector_courtyard_touch"
    return None


def run_drc(pcb: Path, out_json: Path) -> dict:
    import subprocess

    out_json.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kicad-cli",
        "pcb",
        "drc",
        "--format",
        "json",
        "--units",
        "mm",
        "--severity-all",
        "-o",
        str(out_json),
        str(pcb),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except Exception as exc:
        return {"ok": False, "reason": f"drc_failed:{exc}", "courtyard": []}
    courtyard = []
    payload = {}
    if out_json.exists():
        try:
            payload = json.loads(out_json.read_text())
        except Exception:
            payload = {}
    for key in ("violations", "unconnected_items", "schematic_parity"):
        for item in payload.get(key) or []:
            typ = str(item.get("type") or "").lower()
            blob = json.dumps(item).lower()
            if "courtyard" in typ or typ == "courtyards_overlap" or "courtyards_overlap" in blob:
                courtyard.append(item)
    return {
        "ok": proc.returncode in (0, 5) or out_json.exists(),
        "returncode": proc.returncode,
        "courtyard": courtyard,
        "n_courtyard": len(courtyard),
        "stderr_tail": (proc.stderr or "")[-400:],
    }


def point_outside(outline: dict, x: float, y: float, margin: float = 0.5) -> bool:
    bbox = outline.get("bbox")
    if not bbox or len(bbox) != 4:
        return False
    return (
        x < float(bbox[0]) - margin
        or x > float(bbox[2]) + margin
        or y < float(bbox[1]) - margin
        or y > float(bbox[3]) + margin
    )


def build_split(rf_families: set[str], board_families: set[str]) -> dict:
    families = sorted(rf_families | board_families)
    excluded = []
    test_linht = []
    rest = []
    for fam in families:
        if fam.startswith("excluded/") or is_sdr(fam):
            excluded.append(fam)
        elif is_linht(fam) or fam == "M17-Project/LinHT-hw":
            test_linht.append(fam)
        else:
            rest.append(fam)
    rng = random.Random(SPLIT_SEED)
    shuffled = list(rest)
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * VAL_FRACTION))) if shuffled else 0
    val = sorted(shuffled[:n_val])
    train = sorted(shuffled[n_val:])
    assignment = {}
    for fam in train:
        assignment[fam] = "train"
    for fam in val:
        assignment[fam] = "validation"
    for fam in test_linht:
        assignment[fam] = "test_linht"
    for fam in excluded:
        assignment[fam] = "excluded"
    return {
        "seed": SPLIT_SEED,
        "method": "frozen_whole_design",
        "val_fraction": VAL_FRACTION,
        "n_train_families": len(train),
        "n_validation_families": len(val),
        "n_test_linht_families": len(test_linht),
        "n_excluded_families": len(excluded),
        "train": train,
        "validation": val,
        "test_linht": sorted(test_linht),
        "excluded": sorted(set(excluded + ["excluded/SDR-repeater", "Supermagnum/SDR-repeater"])),
        "assignment": assignment,
        "rules": [
            "All copies, forks and revisions of a design stay on the same side.",
            "A design has the same side in the RF data and the board data.",
            "SDR-repeater and copies are excluded from train and validation.",
            "LinHT-hw, its side-pcb and copies are marked test_linht.",
        ],
    }


def apply_weights(items: list[dict], design_key: str, group_key: str) -> dict:
    by_design = defaultdict(list)
    by_group_designs = defaultdict(set)
    for i, rec in enumerate(items):
        by_design[rec[design_key]].append(i)
        by_group_designs[rec[group_key]].add(rec[design_key])
    for rec in items:
        n_copy = len(by_design[rec[design_key]])
        rec["design_weight"] = 1.0 / max(1, n_copy)
        rec["train_weight"] = rec["design_weight"]
    group_weight = {gid: float(len(dids)) for gid, dids in by_group_designs.items()}
    scales = {gid: 1.0 for gid in group_weight}
    for _ in range(20):
        effective = {gid: group_weight[gid] * scales[gid] for gid in group_weight}
        total_now = sum(effective.values()) or 1.0
        changed = False
        for gid, w in effective.items():
            cap = GROUP_CAP * total_now
            if w > cap + 1e-12:
                scales[gid] *= cap / w
                changed = True
        if not changed:
            break
    for rec in items:
        rec["train_weight"] = rec["design_weight"] * scales[rec[group_key]]
        rec["group_scale"] = scales[rec[group_key]]
    effective = {gid: group_weight[gid] * scales[gid] for gid in group_weight}
    total_after = sum(effective.values()) or 1.0
    max_share = max((w / total_after for w in effective.values()), default=0.0)
    return {
        "n_designs": len(by_design),
        "n_groups": len(by_group_designs),
        "group_cap": GROUP_CAP,
        "max_group_share": max_share,
        "total_weight_after_cap": total_after,
    }


def source_pad_index(source_pcb: Path | None):
    """Return {ref: [pad dicts]} from pcbnew, or from the text parser if pcbnew cannot load."""
    import pcbnew

    if source_pcb is None or not Path(source_pcb).exists():
        return None, "missing"
    try:
        board = pcbnew.LoadBoard(str(source_pcb))
    except Exception:
        board = None
    by_ref = {}
    if board is not None:
        for fp in board.GetFootprints():
            recs = []
            fx = nm_to_mm(fp.GetPosition().x)
            fy = nm_to_mm(fp.GetPosition().y)
            for kp in fp.Pads():
                recs.append(
                    {
                        "number": str(kp.GetNumber() or ""),
                        "x_mm": nm_to_mm(kp.GetPosition().x),
                        "y_mm": nm_to_mm(kp.GetPosition().y),
                        "fx": fx,
                        "fy": fy,
                        "net_name": kp.GetNetname() or "",
                        "mechanical": int(kp.GetAttribute()) == getattr(pcbnew, "PAD_ATTRIB_NPTH", 3),
                    }
                )
            by_ref.setdefault(fp.GetReference(), []).append({"fx": fx, "fy": fy, "pads": recs})
        return by_ref, "pcbnew"
    try:
        from kicad_pcb_parse import load_place_board

        parsed = load_place_board(Path(source_pcb))
    except Exception:
        return None, "load_failed"
    for part in parsed.get("parts") or []:
        recs = []
        for pad in part.get("pads") or []:
            recs.append(
                {
                    "number": str(pad.get("number") or ""),
                    "x_mm": pad.get("x_mm"),
                    "y_mm": pad.get("y_mm"),
                    "fx": part.get("x_mm"),
                    "fy": part.get("y_mm"),
                    "net_name": pad.get("net_name") or "",
                    "mechanical": str(pad.get("type") or "") == "np_thru_hole",
                }
            )
        ref = part.get("reference") or ""
        by_ref.setdefault(ref, []).append(
            {"fx": part.get("x_mm"), "fy": part.get("y_mm"), "pads": recs}
        )
    return by_ref, "parser"


def classify_and_restore_pads(place: dict, source_index) -> dict:
    stats = Counter()
    examples = {"lost": [], "no_connect": [], "mechanical": [], "unmatched": []}
    by_ref = source_index or {}
    comps = place.get("components") or []
    for part in comps:
        ref = part.get("reference") or ""
        groups = list(by_ref.get(ref) or [])
        src_pads = []
        if groups and isinstance(groups[0], dict) and "pads" in groups[0]:
            px = part.get("x_mm")
            py = part.get("y_mm")
            best = None
            for grp in groups:
                try:
                    dist = math.hypot(float(grp.get("fx") or 0.0) - float(px or 0.0), float(grp.get("fy") or 0.0) - float(py or 0.0))
                except Exception:
                    dist = 0.0
                if best is None or dist < best[0]:
                    best = (dist, grp)
            src_pads = list((best[1].get("pads") if best else None) or [])
        else:
            src_pads = list(groups)
        used = set()
        for pad in part.get("pads") or []:
            original_net = pad.get("net")
            if original_net is not None:
                stats["kept_net"] += 1
                continue
            stats["null_before"] += 1
            match = None
            match_i = None
            number = str(pad.get("number") or "")
            px = pad.get("x_mm")
            py = pad.get("y_mm")
            candidates = []
            for i, kp in enumerate(src_pads):
                if i in used:
                    continue
                if str(kp.get("number") or "") != number:
                    continue
                candidates.append((i, kp))
            if candidates and px is not None and py is not None and part.get("x_mm") is not None:
                best = None
                for i, kp in candidates:
                    try:
                        dx = float(kp["x_mm"]) - float(kp["fx"])
                        dy = float(kp["y_mm"]) - float(kp["fy"])
                        sx = float(px) - float(part.get("x_mm"))
                        sy = float(py) - float(part.get("y_mm"))
                        dist = math.hypot(dx - sx, dy - sy)
                    except Exception:
                        dist = 0.0
                    if best is None or dist < best[0]:
                        best = (dist, i, kp)
                if best is not None:
                    match_i, match = best[1], best[2]
            elif candidates:
                match_i, match = candidates[0]
            if match is None:
                stats["unmatched"] += 1
                pad["net_status"] = "unmatched"
                pad["net_reason"] = "no_matching_source_pad"
                if len(examples["unmatched"]) < 12:
                    examples["unmatched"].append({"ref": ref, "pad": number})
                continue
            used.add(match_i)
            net_name = match.get("net_name") or ""
            mechanical = bool(match.get("mechanical")) or ((part.get("kind") == "mechanical") and not net_name)
            if net_name and not str(net_name).startswith("unconnected"):
                pad["net"] = net_name
                pad["net_status"] = "restored"
                pad["net_reason"] = "lost_net_restored_from_source_board"
                stats["lost_restored"] += 1
                if len(examples["lost"]) < 12:
                    examples["lost"].append({"ref": ref, "pad": number, "net": net_name})
            else:
                pad["net"] = None
                if mechanical:
                    pad["net_status"] = "mechanical"
                    pad["net_reason"] = "mechanical_pad_no_connect"
                    pad["no_connect"] = True
                    stats["mechanical"] += 1
                    bucket = "mechanical"
                else:
                    pad["net_status"] = "no_connect"
                    pad["net_reason"] = "unconnected_on_source_board"
                    pad["no_connect"] = True
                    stats["no_connect"] += 1
                    bucket = "no_connect"
                if len(examples[bucket]) < 12:
                    examples[bucket].append({"ref": ref, "pad": number})
    if source_index is None:
        for part in comps:
            for pad in part.get("pads") or []:
                if pad.get("net") is None and "net_status" not in pad:
                    pad["net_status"] = "no_source_board"
                    pad["net_reason"] = "source_board_missing"
                    stats["no_source_board"] += 1
                    stats["null_before"] += 1
    place["pad_net_fix"] = dict(stats)
    return {"stats": dict(stats), "examples": examples}


def build_rf_records(split: dict) -> dict:
    rf_dir = DATA / "rf"
    rf_dir.mkdir(parents=True, exist_ok=True)
    rows_meta = []
    counts = Counter()
    families = set()
    for sdir in sorted(SAMPLES.iterdir()):
        if not sdir.is_dir():
            continue
        counts["sample_dirs"] += 1
        place_p = sdir / "placement.json"
        feat_p = sdir / "features.json"
        lab_p = sdir / LABEL
        if not place_p.exists():
            counts["missing_placement"] += 1
            continue
        place = json.loads(place_p.read_text())
        info = source_info(sdir, place)
        families.add(info["family_key"])
        feat = json.loads(feat_p.read_text()) if feat_p.exists() else {}
        lab = json.loads(lab_p.read_text()) if lab_p.exists() else None
        flags = []
        reasons = []
        if lab is None:
            flags.append("missing_label")
            reasons.append("no_v22_label_file")
        cascade_ok = bool(((lab or {}).get("cascade_check") or {}).get("ok")) if lab else False
        if lab is not None and not cascade_ok:
            flags.append("cascade_fail")
            reasons.append("cascade_check_not_ok")
        bands = {}
        s_copy = {}
        if lab is not None:
            for key in (
                "S11_dB",
                "S21_dB",
                "S11_re",
                "S11_im",
                "S21_re",
                "S21_im",
            ):
                if key in lab:
                    s_copy[key] = lab[key]
            for band, fhz in BANDS:
                st = local_at(lab, fhz)
                mask = band_s11_mask(st, band)
                rec = {
                    "f_Hz": fhz,
                    "present": st is not None,
                    "masked": mask["masked"],
                    "mask_reason": mask["reason"],
                    "abs_S11": mask["abs_S11"],
                    "SWR": mask["SWR"],
                }
                if st is not None:
                    for key in ("S11_dB", "S21_dB", "S11_re", "S11_im", "S21_re", "S21_im", "f_Hz"):
                        if key in st:
                            rec[key] = st[key]
                bands[band] = rec
                if mask["masked"]:
                    counts[f"masked_{band}"] += 1
                    if mask["reason"]:
                        counts[f"mask_reason_{mask['reason']}"] += 1
                elif mask["SWR"] is not None:
                    counts[f"swr_{band}"] += 1
        feat_clean = {}
        miss = missing_flags(feat, FIXED_FEATURE_KEYS)
        for k in FIXED_FEATURE_KEYS:
            if k in feat:
                feat_clean[k] = feat[k]
            else:
                feat_clean[k] = None
                counts["missing_feature_key"] += 1
            if feat_clean[k] is None:
                counts["null_feature"] += 1
        usable_rf = bool(lab is not None and cascade_ok and bands.get("145", {}).get("present") and bands.get("435", {}).get("present"))
        if usable_rf:
            counts["usable_rf"] += 1
        split_side = split["assignment"].get(info["family_key"], "train")
        rec = {
            "sample_id": sdir.name,
            "family_key": info["family_key"],
            "info": info,
            "split": split_side,
            "usable_rf": usable_rf,
            "flags": flags,
            "flag_reasons": reasons,
            "cascade_ok": cascade_ok,
            "label_present": lab is not None,
            "s_parameters_unchanged": s_copy,
            "bands": bands,
            "features": feat_clean,
            "feature_missing": {k: miss[k] for k in miss if k.endswith("_missing")},
            "feature_missing_reason": {k: miss[k] for k in miss if k.endswith("_reason")},
            "source_label": LABEL if lab is not None else None,
        }
        write_json(rf_dir / f"{sdir.name}.json", rec, indent=None)
        rows_meta.append(
            {
                "sample_id": sdir.name,
                "family_key": info["family_key"],
                "design_id": info["family_key"],
                "group_id": info["family_key"],
                "split": split_side,
                "usable_rf": usable_rf,
                "flags": flags,
            }
        )
        counts["rf_records"] += 1
    weight_info = apply_weights(rows_meta, "design_id", "group_id")
    write_json(DATA / "manifest_rf.json", {"n": len(rows_meta), "weights": weight_info, "rows": rows_meta})
    return {"counts": dict(counts), "families": sorted(families), "weights": weight_info, "n": len(rows_meta)}


def restore_sample_pads(split: dict) -> dict:
    out_dir = DATA / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_source = defaultdict(list)
    no_source = []
    for sdir in sorted(SAMPLES.iterdir()):
        if not sdir.is_dir():
            continue
        place_p = sdir / "placement.json"
        if not place_p.exists():
            continue
        place = json.loads(place_p.read_text())
        src = place.get("source_pcb")
        if src and Path(src).exists():
            by_source[str(Path(src))].append(sdir)
        else:
            no_source.append(sdir)
    totals = Counter()
    examples = {"lost": [], "no_connect": [], "mechanical": [], "unmatched": []}
    n_written = 0
    t0 = time.time()
    for src, dirs in by_source.items():
        index, how = source_pad_index(Path(src))
        if how != "pcbnew":
            totals[f"source_load_{how}"] += 1
        for sdir in dirs:
            place = json.loads((sdir / "placement.json").read_text())
            info = classify_and_restore_pads(place, index)
            for k, v in (info["stats"] or {}).items():
                totals[k] += v
            for key in examples:
                for item in info["examples"].get(key) or []:
                    if len(examples[key]) < 12:
                        item = dict(item)
                        item["sample_id"] = sdir.name
                        examples[key].append(item)
            place["source_pcb"] = rel_to_root(src)
            fam = source_info(sdir, place)
            place["family_key"] = fam["family_key"]
            place["split"] = split["assignment"].get(fam["family_key"], "train")
            unplaced = []
            for part in place.get("components") or []:
                if part.get("x_mm") is None or part.get("y_mm") is None or part.get("rotation_deg") is None:
                    unplaced.append(part.get("reference"))
            if unplaced:
                place["usable_for_placing"] = False
                place["usable_for_rotation"] = False
                place["unusable_reason"] = "null_place_or_rotation"
                place["unplaced_refs"] = unplaced
                totals["samples_unplaced"] += 1
            else:
                has_parts = bool(place.get("components"))
                place["usable_for_placing"] = has_parts
                place["usable_for_rotation"] = has_parts
                if not has_parts:
                    place["unusable_reason"] = "no_placed_parts"
                    totals["samples_no_parts"] += 1
            write_json(out_dir / sdir.name / "placement.json", place, indent=None)
            n_written += 1
        if time.time() - t0 > 7000:
            raise SystemExit("pad restore exceeded time budget")
    for sdir in no_source:
        place = json.loads((sdir / "placement.json").read_text())
        info = classify_and_restore_pads(place, None)
        for k, v in (info["stats"] or {}).items():
            totals[k] += v
        fam = source_info(sdir, place)
        place["family_key"] = fam["family_key"]
        place["split"] = split["assignment"].get(fam["family_key"], "train")
        has_parts = bool(place.get("components"))
        place["usable_for_placing"] = has_parts and all(
            p.get("x_mm") is not None and p.get("rotation_deg") is not None for p in place.get("components") or []
        )
        place["usable_for_rotation"] = place["usable_for_placing"]
        if not has_parts:
            place["unusable_reason"] = "no_placed_parts"
            totals["samples_no_parts"] += 1
        write_json(out_dir / sdir.name / "placement.json", place, indent=None)
        n_written += 1
    report = {
        "n_written": n_written,
        "n_source_boards": len(by_source),
        "n_no_source": len(no_source),
        "totals": dict(totals),
        "examples": examples,
        "explanation": (
            "Sample pads with net null were compared with the source board by reference and pad number. "
            "A source pad with a real net is a lost net and is restored. "
            "A source pad with an empty or unconnected net stays null and is marked no_connect. "
            "NPTH or mechanical pads stay null and are marked mechanical. "
            "Pads that cannot be matched stay null with unmatched."
        ),
    }
    write_json(OUT / "pad_net_report.json", report)
    return report


def build_graphs(split: dict, overlap_bbox_pcbs: set[str]) -> dict:
    graph_dir = DATA / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    drc_dir = OUT / "drc"
    drc_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    boards_out = []
    loader_fail_before = []
    loader_fail_after = []
    loader_repaired = []
    overlap_report = []
    counts = Counter()
    t0 = time.time()
    for rec in manifest.get("boards") or []:
        pcb_rel = rec["pcb"]
        pcb = ROOT / pcb_rel
        gid = rec["id"][:180]
        family = family_key_from_repo(rec.get("repo") or "", pcb_rel, rec.get("id") or "")
        split_side = split["assignment"].get(family, "train")
        flags = []
        reasons = []
        copper = None
        load_error = None
        try:
            graph = build_graph(pcb)
        except Exception as exc:
            graph = {
                "pcb": pcb_rel,
                "parts": [],
                "nets": {},
                "outline": {},
                "rf": {},
                "n_parts": 0,
            }
            load_error = f"build_graph:{exc}"
            flags.append("graph_build_failed")
            reasons.append(load_error)
        try:
            copper = copper_from_pcbnew(pcb)
        except Exception as exc:
            try:
                copper = copper_from_parser(pcb)
                copper["pcbnew_error"] = str(exc)
                flags.append("pcbnew_copper_fallback_parser")
                reasons.append(f"pcbnew_copper_failed:{exc}")
            except Exception as exc2:
                copper = {"tracks": [], "arcs": [], "vias": [], "zones": [], "unconnected": None, "source": "none"}
                flags.append("copper_extract_failed")
                reasons.append(f"copper_failed:{exc2}")
        graph["pcb"] = pcb_rel
        graph["tracks"] = copper.get("tracks") or []
        graph["arcs"] = copper.get("arcs") or []
        graph["vias"] = copper.get("vias") or []
        graph["zones"] = copper.get("zones") or []
        graph["copper_source"] = copper.get("source")
        graph["unconnected"] = copper.get("unconnected")
        graph["routing"] = routing_status(copper)
        counts[graph["routing"]] += 1
        graph["rf_nets"] = rf_net_status(graph, copper)
        n_rf_routed = sum(1 for v in graph["rf_nets"].values() if v.get("routed"))
        n_rf_open = sum(1 for v in graph["rf_nets"].values() if not v.get("routed"))
        counts["rf_nets_routed"] += n_rf_routed
        counts["rf_nets_open"] += n_rf_open

        # Cached v24 loader status before repair.
        cache_p = GRAPH_CACHE / f"{gid}.json"
        before_ok = True
        before_reason = None
        if cache_p.exists():
            cached = json.loads(cache_p.read_text())
            before_ok, before_reason = graph_loader_status(cached)
        else:
            before_ok, before_reason = False, "missing_cached_graph"
        if not before_ok:
            loader_fail_before.append({"pcb": pcb_rel, "reason": before_reason})

        graph = repair_graph(graph, pcb if pcb.exists() else None)
        after_ok, after_reason = graph_loader_status(graph)
        if not before_ok and after_ok:
            loader_repaired.append({"pcb": pcb_rel, "before": before_reason, "repairs": graph.get("loader_repair")})
        if not after_ok:
            loader_fail_after.append({"pcb": pcb_rel, "reason": after_reason, "repairs": graph.get("loader_repair")})
            flags.append("loader_fail")
            reasons.append(after_reason or "loader_fail")

        unfinished = (not after_ok) or float((graph.get("outline") or {}).get("area_mm2") or 0) < 20 or len(graph.get("nets") or {}) < 3
        if unfinished:
            flags.append("unfinished")
            reasons.append("unfinished_board")
        unplaced = []
        outside = []
        empty_courtyard = 0
        filled_courtyard = 0
        for part in graph.get("parts") or []:
            cy = part.get("courtyard") or {}
            if cy.get("pts"):
                filled_courtyard += 1
            else:
                empty_courtyard += 1
            if part.get("x_mm") is None or part.get("y_mm") is None:
                unplaced.append(part.get("reference"))
            elif point_outside(graph.get("outline") or {}, float(part["x_mm"]), float(part["y_mm"])):
                outside.append(part.get("reference"))
            rot = part.get("rotation_deg")
            if rot is None:
                flags.append("null_rotation")
                reasons.append(f"null_rotation:{part.get('reference')}")
        if empty_courtyard:
            counts["parts_empty_courtyard"] += empty_courtyard
        counts["parts_filled_courtyard"] += filled_courtyard
        if unplaced:
            flags.append("unplaced_parts")
            reasons.append("unplaced_parts")
        if outside:
            flags.append("parts_outside_outline")
            reasons.append("parts_outside_outline")
            graph["parts_outside"] = outside

        overlap_hits = polygon_overlaps(graph)
        real_hits = []
        intentional_hits = []
        for hit in overlap_hits:
            note = intentional_overlap(hit)
            if note:
                hit = dict(hit)
                hit["intentional"] = True
                hit["note"] = note
                intentional_hits.append(hit)
            else:
                hit = dict(hit)
                hit["intentional"] = False
                real_hits.append(hit)
        drc = None
        pcb_key = pcb_rel
        if pcb_key in overlap_bbox_pcbs or overlap_hits:
            if pcb.exists():
                drc = run_drc(pcb, drc_dir / f"{gid[:120]}.json")
        drc_courtyard = bool(drc and drc.get("n_courtyard"))
        usable_place = True
        overlap_flag = False
        overlap_note = None
        if real_hits and (drc_courtyard or drc is None):
            overlap_flag = True
            flags.append("courtyard_overlap")
            reasons.append("real_courtyard_polygon_overlap")
            usable_place = False
        elif real_hits and drc is not None and not drc_courtyard:
            overlap_note = "polygon_overlap_without_kicad_drc_courtyard_error"
            flags.append("overlap_kept_no_drc")
            reasons.append(overlap_note)
        elif intentional_hits and not real_hits:
            overlap_note = "intentional_overlap_kept"
            flags.append("intentional_overlap")
            reasons.append(overlap_note)
        if unfinished or unplaced or outside:
            usable_place = False
        graph["flags"] = sorted(set(flags))
        graph["flag_reasons"] = reasons
        graph["usable_for_placing"] = bool(usable_place and after_ok)
        graph["usable_for_rotation"] = bool(usable_place and after_ok)
        graph["overlap_pairs"] = real_hits
        graph["intentional_overlaps"] = intentional_hits
        graph["overlap_note"] = overlap_note
        graph["drc_courtyard_n"] = None if drc is None else drc.get("n_courtyard")
        graph["family_key"] = family
        graph["split"] = split_side
        graph["design_id"] = rec.get("design_id")
        graph["group_id"] = rec.get("group_id")
        graph["license"] = rec.get("license")
        graph["repo"] = rec.get("repo")
        graph["keep_0_and_180_distinct"] = True
        write_json(graph_dir / f"{gid}.json", graph, indent=None)
        boards_out.append(
            {
                "id": rec["id"],
                "pcb": pcb_rel,
                "repo": rec.get("repo"),
                "license": rec.get("license"),
                "sha256": rec.get("sha256"),
                "design_id": rec.get("design_id"),
                "group_id": rec.get("group_id"),
                "family_key": family,
                "split": split_side,
                "routing": graph["routing"],
                "usable_for_placing": graph["usable_for_placing"],
                "usable_for_rotation": graph["usable_for_rotation"],
                "flags": graph["flags"],
                "flag_reasons": graph["flag_reasons"],
                "n_tracks": len(graph["tracks"]),
                "n_arcs": len(graph["arcs"]),
                "n_vias": len(graph["vias"]),
                "n_zones": len(graph["zones"]),
                "n_rf_nets_routed": n_rf_routed,
                "n_rf_nets_open": n_rf_open,
                "loader_ok": after_ok,
                "publish_board": license_allows_publish(rec.get("license")),
            }
        )
        if overlap_hits or pcb_key in overlap_bbox_pcbs:
            overlap_report.append(
                {
                    "pcb": pcb_rel,
                    "n_polygon_hits": len(overlap_hits),
                    "n_real": len(real_hits),
                    "n_intentional": len(intentional_hits),
                    "drc_courtyard_n": None if drc is None else drc.get("n_courtyard"),
                    "note": overlap_note,
                    "flagged": overlap_flag,
                }
            )
        counts["boards"] += 1
        if counts["boards"] % 20 == 0:
            log(f"graphs {counts['boards']}/360 elapsed_s={time.time()-t0:.1f}")
        if time.time() - t0 > 7000:
            raise SystemExit("graph rebuild exceeded time budget")
    weight_info = apply_weights(boards_out, "design_id", "group_id")
    man = {
        "n": len(boards_out),
        "weights": weight_info,
        "boards": boards_out,
        "excluded": ["SDR-repeater", "OpenHT-hw"],
    }
    write_json(DATA / "manifest_boards.json", man)
    write_json(
        OUT / "overlap_report.json",
        {"n": len(overlap_report), "boards": overlap_report},
    )
    write_json(
        OUT / "loader_repair.json",
        {
            "n_fail_before": len(loader_fail_before),
            "n_repaired": len(loader_repaired),
            "n_fail_after": len(loader_fail_after),
            "fail_before": loader_fail_before,
            "repaired": loader_repaired,
            "fail_after": loader_fail_after,
        },
    )
    return {
        "counts": dict(counts),
        "weights": weight_info,
        "loader_fail_before": loader_fail_before,
        "loader_repaired": loader_repaired,
        "loader_fail_after": loader_fail_after,
        "n": len(boards_out),
        "families": sorted({b["family_key"] for b in boards_out}),
    }


def load_bbox_overlap_pcbs() -> set[str]:
    path = ROOT / "out" / "data_check" / "place_conn.json"
    out = set()
    if not path.exists():
        return out
    data = json.loads(path.read_text())
    for rec in data.get("overlap_boards") or []:
        pcb = rec.get("pcb")
        if pcb:
            out.add(rel_to_root(pcb))
    return out


def collect_rf_families() -> set[str]:
    fams = set()
    for sdir in sorted(SAMPLES.iterdir()):
        if not sdir.is_dir():
            continue
        place_p = sdir / "placement.json"
        if not place_p.exists():
            continue
        place = json.loads(place_p.read_text())
        fams.add(source_info(sdir, place)["family_key"])
    return fams


def collect_board_families() -> set[str]:
    manifest = json.loads(MANIFEST.read_text())
    fams = set()
    for rec in manifest.get("boards") or []:
        fams.add(family_key_from_repo(rec.get("repo") or "", rec.get("pcb") or "", rec.get("id") or ""))
    return fams


def write_licences(board_manifest: dict) -> dict:
    rows = []
    left_out = []
    credits = []
    seen = set()
    for rec in board_manifest.get("boards") or []:
        repo = rec.get("repo") or ""
        lic = rec.get("license")
        allow = license_allows_publish(lic)
        from v26_clean_common import canonical_repo, source_url

        canon = canonical_repo(repo, rec.get("pcb") or "")
        url = source_url(repo, rec.get("pcb") or "")
        repo = canon or repo
        rows.append(
            {
                "id": rec["id"],
                "pcb": rec["pcb"],
                "repo": repo,
                "license": lic,
                "publish_board_and_full_graph": allow,
                "url": url,
            }
        )
        key = (repo, lic)
        if key not in seen:
            seen.add(key)
            credits.append({"repo": repo, "license": lic, "url": url})
        if not allow:
            left_out.append({"pcb": rec["pcb"], "repo": repo, "license": lic, "reason": "licence_does_not_allow_publish"})
    payload = {
        "n_boards": len(rows),
        "n_left_out": len(left_out),
        "left_out": left_out,
        "credits": credits,
        "boards": rows,
        "note": "Original board files are not uploaded. Full graphs of boards whose licence does not allow publishing are left out of the public upload.",
    }
    write_json(DATA / "licences.json", payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs-only", action="store_true", help="Rebuild graphs and board flags from the existing split")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.graphs_only:
        split = json.loads((DATA / "split.json").read_text())
        split_sha = (DATA / "split.sha256").read_text().strip()
        prev = {}
        if (OUT / "build_summary.json").exists():
            prev = json.loads((OUT / "build_summary.json").read_text())
        rf_info = prev.get("rf") or {}
        pad_report = OUT / "pad_net_report.json"
        if pad_report.exists():
            pad_prev = json.loads(pad_report.read_text())
            pad_info = {"totals": pad_prev.get("totals") or {}, "n_written": pad_prev.get("n_written")}
        else:
            pad_info = {"totals": (prev.get("pads") or {}).get("totals") or {}, "n_written": (prev.get("pads") or {}).get("n_written")}
        log(f"graphs-only rebuild using split sha256 {split_sha}")
    else:
        log("collect families")
        rf_families = collect_rf_families()
        board_families = collect_board_families()
        split = build_split(rf_families, board_families)
        split_text = json.dumps(split, indent=2, sort_keys=True) + "\n"
        (DATA / "split.json").write_text(split_text)
        split_sha = sha256_text(split_text)
        (DATA / "split.sha256").write_text(split_sha + "\n")
        log(f"split sha256 {split_sha} train={split['n_train_families']} val={split['n_validation_families']}")

        log("RF records")
        rf_info = build_rf_records(split)
        log(f"RF records {rf_info['n']} usable={rf_info['counts'].get('usable_rf')}")

        log("pad nets")
        pad_info = restore_sample_pads(split)
        log(f"pad restore {pad_info['totals']}")

    log("graphs")
    overlap_pcbs = load_bbox_overlap_pcbs()
    log(f"bbox overlap boards {len(overlap_pcbs)}")
    graph_info = build_graphs(split, overlap_pcbs)
    log(f"graphs {graph_info['n']} loader fail after {len(graph_info['loader_fail_after'])}")

    board_man = json.loads((DATA / "manifest_boards.json").read_text())
    licences = write_licences(board_man)
    summary = {
        "elapsed_s": time.time() - t0,
        "split_sha256": split_sha,
        "rf": rf_info,
        "pads": {"totals": pad_info["totals"], "n_written": pad_info["n_written"]},
        "graphs": {
            "n": graph_info["n"],
            "counts": graph_info["counts"],
            "weights": graph_info["weights"],
            "loader_fail_after": graph_info["loader_fail_after"],
            "loader_repaired": graph_info["loader_repaired"],
        },
        "licences_left_out": licences["n_left_out"],
    }
    write_json(OUT / "build_summary.json", summary)
    log(f"done elapsed_s={summary['elapsed_s']:.1f}")


if __name__ == "__main__":
    main()
