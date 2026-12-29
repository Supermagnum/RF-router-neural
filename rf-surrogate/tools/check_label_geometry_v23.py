#!/usr/bin/env python3
"""Check that openEMS labels match board.kicad_pcb and routes.json.

Reconstructs the metal boxes and ports the v2.2 labeler hashed, then
compares geometry_hash against labels_openems_embed_v22.json, sim.json,
and em_v22 files. Also checks that every simulated route segment and via
is present on the KiCad board. Does not modify samples.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from kicad_pcb_parse import load_board  # noqa: E402
from openems_board_copper import ensure_strip, geometry_hash  # noqa: E402
from stackup_parse_v22 import parse_stackup  # noqa: E402

SAMPLES = ROOT / "samples"
LABEL = "labels_openems_embed_v22.json"
COORD_TOL_MM = 0.002
WIDTH_TOL_MM = 0.002
VIA_TOL_MM = 0.002
MESH_MM_DEFAULT = 0.5
H_MM = 0.635


class _Port:
    def __init__(self, name, start_mm, stop_mm):
        self.name = name
        self.start_mm = start_mm
        self.stop_mm = stop_mm


def _seg_len(s: dict) -> float:
    return math.hypot(float(s["x2"]) - float(s["x1"]), float(s["y2"]) - float(s["y1"]))


def _order_through(segs: list[dict]) -> list[dict]:
    if not segs:
        return []
    remaining = [dict(s) for s in segs]
    ordered = [remaining.pop(0)]
    tip = (float(ordered[0]["x2"]), float(ordered[0]["y2"]))
    while remaining:
        best_i, best_d, flip = 0, 1e99, False
        for i, s in enumerate(remaining):
            a = (float(s["x1"]), float(s["y1"]))
            b = (float(s["x2"]), float(s["y2"]))
            da = math.hypot(tip[0] - a[0], tip[1] - a[1])
            db = math.hypot(tip[0] - b[0], tip[1] - b[1])
            if da < best_d:
                best_i, best_d, flip = i, da, False
            if db < best_d:
                best_i, best_d, flip = i, db, True
        s = remaining.pop(best_i)
        if flip:
            s = {**s, "x1": s["x2"], "y1": s["y2"], "x2": s["x1"], "y2": s["y1"]}
        ordered.append(s)
        tip = (float(s["x2"]), float(s["y2"]))
    return ordered


def _segs_to_metal(segs, vias_r=None):
    metal = []
    xs, ys = [], []
    for s in segs:
        x1, y1, x2, y2 = float(s["x1"]), float(s["y1"]), float(s["x2"]), float(s["y2"])
        ww = max(float(s.get("width") or 0.3), 0.25)
        xs += [x1, x2]
        ys += [y1, y2]
        ensure_strip(metal, x1, y1, x2, y2, ww)
    for v in (vias_r or [])[:48]:
        x, y = float(v["x"]), float(v["y"])
        metal.append(([x - 0.2, y - 0.2, 0.0], [x + 0.2, y + 0.2, H_MM]))
    return metal, xs, ys


def _port_z(name: str, xy, tangent, width_mm: float = 1.2) -> _Port:
    tx, ty = float(tangent[0]), float(tangent[1])
    n = math.hypot(tx, ty) or 1.0
    tx, ty = tx / n, ty / n
    nx, ny = -ty, tx
    h = width_mm / 2
    return _Port(
        name,
        (xy[0] - nx * h, xy[1] - ny * h, 0.0),
        (xy[0] + nx * h, xy[1] + ny * h, H_MM),
    )


def _near_vias(seg_list, vias_r):
    out = []
    for v in vias_r:
        vx, vy = float(v["x"]), float(v["y"])
        if not seg_list:
            continue
        dmin = min(math.hypot(vx - float(s["x1"]), vy - float(s["y1"])) for s in seg_list)
        dmin = min(dmin, min(math.hypot(vx - float(s["x2"]), vy - float(s["y2"])) for s in seg_list))
        if dmin <= 3.0:
            out.append(v)
    return out


def reconstruct_full_hash(routes: dict, mesh_mm: float) -> tuple[str | None, str | None]:
    segs_all = routes.get("segments") or []
    segs = [s for s in segs_all if s.get("kind", "through") == "through"] or segs_all
    vias_r = routes.get("vias") or []
    ordered = _order_through(segs)
    if not ordered:
        return None, "no_geometry"
    total = sum(_seg_len(s) for s in ordered)
    if total < 2.0:
        return None, "path_too_short"
    p1 = (float(ordered[0]["x1"]), float(ordered[0]["y1"]))
    p2 = (float(ordered[-1]["x2"]), float(ordered[-1]["y2"]))
    L0 = _seg_len(ordered[0]) or 1.0
    Ln = _seg_len(ordered[-1]) or 1.0
    t1 = (
        (float(ordered[0]["x2"]) - float(ordered[0]["x1"])) / L0,
        (float(ordered[0]["y2"]) - float(ordered[0]["y1"])) / L0,
    )
    t2 = (
        (float(ordered[-1]["x2"]) - float(ordered[-1]["x1"])) / Ln,
        (float(ordered[-1]["y2"]) - float(ordered[-1]["y1"])) / Ln,
    )
    metal_full, _, _ = _segs_to_metal(ordered, _near_vias(ordered, vias_r))
    metal_full = [(list(a), list(b)) for a, b in metal_full]
    w = 1.2
    launch = 1.2
    n1 = math.hypot(t1[0], t1[1]) or 1.0
    n2 = math.hypot(t2[0], t2[1]) or 1.0
    u1 = (t1[0] / n1, t1[1] / n1)
    u2 = (t2[0] / n2, t2[1] / n2)
    ensure_strip(metal_full, p1[0], p1[1], p1[0] + u1[0] * launch, p1[1] + u1[1] * launch, w)
    ensure_strip(metal_full, p2[0] - u2[0] * launch, p2[1] - u2[1] * launch, p2[0], p2[1], w)
    ports = [_port_z("P1", p1, u1, w), _port_z("P2", p2, u2, w)]
    ghash = geometry_hash(
        [{"name": p.name, "start": list(p.start_mm), "stop": list(p.stop_mm)} for p in ports],
        metal_full,
        mesh_mm,
    )
    return ghash, None


def _seg_key(s: dict) -> tuple:
    a = (round(float(s["x1"]), 4), round(float(s["y1"]), 4))
    b = (round(float(s["x2"]), 4), round(float(s["y2"]), 4))
    if a > b:
        a, b = b, a
    w = round(float(s.get("width") or 0.0), 4)
    return (a, b, w)


def _via_xy(v: dict) -> tuple[float, float]:
    return float(v["x"]), float(v["y"])


def _close_xy(a, b, tol) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) <= tol


def _board_has_segment(board_segs, route_seg) -> bool:
    rx1, ry1 = float(route_seg["x1"]), float(route_seg["y1"])
    rx2, ry2 = float(route_seg["x2"]), float(route_seg["y2"])
    rw = float(route_seg.get("width") or 0.0)
    for s in board_segs:
        if abs(float(s.get("width") or 0.0) - rw) > WIDTH_TOL_MM:
            continue
        a = (float(s["x1"]), float(s["y1"]))
        b = (float(s["x2"]), float(s["y2"]))
        if _close_xy(a, (rx1, ry1), COORD_TOL_MM) and _close_xy(b, (rx2, ry2), COORD_TOL_MM):
            return True
        if _close_xy(a, (rx2, ry2), COORD_TOL_MM) and _close_xy(b, (rx1, ry1), COORD_TOL_MM):
            return True
    return False


def _board_has_via(board_vias, route_via) -> bool:
    rx, ry = float(route_via["x"]), float(route_via["y"])
    for v in board_vias:
        if _close_xy((float(v["x"]), float(v["y"])), (rx, ry), VIA_TOL_MM):
            return True
    return False


def _stored_hashes(sdir: Path, lab: dict) -> dict:
    out = {
        "label": lab.get("geometry_hash") or (lab.get("provenance_full") or {}).get("geometry_hash"),
        "sim": None,
        "provenance": None,
        "stage_left": None,
        "stage_right": None,
    }
    sim_p = sdir / "sim.json"
    if sim_p.exists():
        sim = json.loads(sim_p.read_text())
        out["sim"] = ((sim.get("openems_embed_v22") or {}).get("geometry_hash")
                      or (sim.get("labels") or {}).get("geometry_hash"))
    prov_p = sdir / "em_v22" / "provenance.json"
    if prov_p.exists():
        out["provenance"] = json.loads(prov_p.read_text()).get("geometry_hash")
    for name in ("seg_left", "seg_right"):
        mp = sdir / "em_v22" / f"stage_{name}_meta.json"
        if mp.exists():
            out[f"stage_{name.split('_')[1]}"] = json.loads(mp.read_text()).get("geometry_hash")
    return out


def _topology(sdir: Path) -> str:
    name = sdir.name
    if name.startswith("genv22_"):
        return name.split("__", 1)[0].replace("genv22_", "")
    parts = name.split("__")
    return parts[1] if len(parts) > 1 else "unknown"


def _source(sdir: Path) -> str:
    if sdir.name.startswith("genv22_"):
        return "gen-v2.2/" + sdir.name.split("__", 1)[0].replace("genv22_", "")
    place_p = sdir / "placement.json"
    if place_p.exists():
        fam = (json.loads(place_p.read_text()).get("family") or {})
        if fam.get("repo"):
            return str(fam["repo"])
    return sdir.name.split("__", 1)[0]


def check_sample(sdir: Path) -> dict:
    rec = {
        "id": sdir.name,
        "source": _source(sdir),
        "topology": _topology(sdir),
        "ok": False,
        "reasons": [],
    }
    lab_p = sdir / LABEL
    routes_p = sdir / "routes.json"
    board_p = sdir / "board.kicad_pcb"
    if not lab_p.exists():
        rec["reasons"].append("missing_label")
        return rec
    lab = json.loads(lab_p.read_text())
    hashes = _stored_hashes(sdir, lab)
    rec["hashes"] = hashes
    stored = hashes["label"]
    if not stored:
        rec["reasons"].append("missing_stored_hash")
    for key in ("sim", "provenance"):
        if hashes[key] and stored and hashes[key] != stored:
            rec["reasons"].append(f"hash_mismatch_{key}")
    if not routes_p.exists():
        rec["reasons"].append("missing_routes")
        return rec
    if not board_p.exists():
        rec["reasons"].append("missing_board")
        return rec
    routes = json.loads(routes_p.read_text())
    mesh = float(((lab.get("provenance_full") or {}).get("mesh_step_mm")) or MESH_MM_DEFAULT)
    recon, err = reconstruct_full_hash(routes, mesh)
    rec["reconstructed_hash"] = recon
    rec["mesh_step_mm"] = mesh
    if err:
        rec["reasons"].append(err)
    elif stored and recon != stored:
        rec["reasons"].append("reconstructed_hash_mismatch")

    try:
        board = load_board(board_p)
    except Exception as exc:
        rec["reasons"].append(f"board_parse_error:{type(exc).__name__}")
        return rec

    missing_seg = 0
    for seg in routes.get("segments") or []:
        if not _board_has_segment(board.segments, seg):
            missing_seg += 1
    missing_via = 0
    for via in routes.get("vias") or []:
        if not _board_has_via(board.vias, via):
            missing_via += 1
    rec["n_route_segments"] = len(routes.get("segments") or [])
    rec["n_route_vias"] = len(routes.get("vias") or [])
    rec["n_board_segments"] = len(board.segments)
    rec["n_board_vias"] = len(board.vias)
    rec["missing_route_segments_on_board"] = missing_seg
    rec["missing_route_vias_on_board"] = missing_via
    if missing_seg:
        rec["reasons"].append("route_segment_missing_on_board")
    if missing_via:
        rec["reasons"].append("route_via_missing_on_board")

    extra_board_segs = 0
    route_segs = routes.get("segments") or []
    for s in board.segments:
        if not any(_board_has_segment([s], rs) for rs in route_segs):
            extra_board_segs += 1
    rec["extra_board_segments_not_in_routes"] = extra_board_segs
    if extra_board_segs:
        rec["reasons"].append("board_segment_missing_from_routes")

    widths = sorted({round(float(s.get("width") or 0.0), 4) for s in (routes.get("segments") or []) if s.get("width")})
    through = [s for s in (routes.get("segments") or []) if s.get("kind", "through") == "through"] or (routes.get("segments") or [])
    path_len = sum(_seg_len(s) for s in through)
    rec["trace_widths_mm"] = widths
    rec["path_length_mm"] = path_len
    rec["board_thickness_mm"] = board.stackup_thickness_mm
    try:
        st = parse_stackup(board_p)
        rec["stackup_block"] = bool(st.get("stackup_block"))
        rec["stackup_source"] = st.get("source")
        rec["stackup_thickness_mm"] = st.get("thickness_mm")
        rec["n_copper_layers"] = st.get("n_copper_layers")
        rec["dielectric_materials"] = st.get("dielectric_materials") or st.get("material")
        rec["epsilon_r_file"] = None
        layers = st.get("layers") or []
        eps = [ly.get("epsilon_r") for ly in layers if ly.get("epsilon_r") is not None]
        rec["epsilon_r_file"] = eps[0] if eps else None
        rec["copper_layers"] = st.get("copper_layers")
    except Exception as exc:
        rec["stackup_error"] = f"{type(exc).__name__}"

    rec["ok"] = not rec["reasons"]
    return rec


def select_check_set(all_labeled: list[Path], min_n: int = 100) -> list[Path]:
    """At least min_n samples covering every source and every topology."""
    by_source = defaultdict(list)
    by_topo = defaultdict(list)
    for sdir in all_labeled:
        by_source[_source(sdir)].append(sdir)
        by_topo[_topology(sdir)].append(sdir)
    chosen = []
    seen = set()

    def add(sdir: Path) -> None:
        if sdir.name not in seen:
            seen.add(sdir.name)
            chosen.append(sdir)

    for src, rows in sorted(by_source.items()):
        add(sorted(rows, key=lambda p: p.name)[0])
        if len(rows) > 1:
            add(sorted(rows, key=lambda p: p.name)[len(rows) // 2])
    for topo, rows in sorted(by_topo.items()):
        add(sorted(rows, key=lambda p: p.name)[0])
    i = 0
    ordered = sorted(all_labeled, key=lambda p: p.name)
    while len(chosen) < min_n and i < len(ordered):
        add(ordered[i])
        i += 1
    return chosen


def main() -> None:
    labeled = []
    for sdir in sorted(SAMPLES.iterdir()):
        if not sdir.is_dir():
            continue
        lab_p = sdir / LABEL
        if not lab_p.exists():
            continue
        lab = json.loads(lab_p.read_text())
        if (lab.get("label_version") or lab.get("label_source")) != "openems-embed-v2.2":
            continue
        labeled.append(sdir)

    check_set = select_check_set(labeled, 100)
    results = []
    fail = []
    widths = Counter()
    lengths = []
    stackups = Counter()
    sources = set()
    topos = set()
    extra_copper = 0
    for i, sdir in enumerate(check_set):
        rec = check_sample(sdir)
        results.append(rec)
        sources.add(rec["source"])
        topos.add(rec["topology"])
        if rec.get("extra_board_segments_not_in_routes"):
            extra_copper += 1
        for w in rec.get("trace_widths_mm") or []:
            widths[str(w)] += 1
        if rec.get("path_length_mm") is not None:
            lengths.append(rec["path_length_mm"])
        key = (
            rec.get("stackup_block"),
            rec.get("stackup_thickness_mm"),
            rec.get("n_copper_layers"),
            rec.get("epsilon_r_file"),
            str(rec.get("dielectric_materials")),
        )
        stackups[str(key)] += 1
        if not rec["ok"]:
            fail.append(rec)
        if (i + 1) % 50 == 0:
            print(f"checked {i+1}/{len(check_set)} fails={len(fail)}", flush=True)

    n = len(results)
    n_fail = len(fail)
    fail_rate = (n_fail / n) if n else 1.0
    reason_counts = Counter()
    for rec in fail:
        for r in rec["reasons"]:
            reason_counts[r] += 1

    # Full labeled sweep of hash reconstruction + board match, used later to
    # drop known mismatches. This is still a geometry check, not training.
    all_fail_ids = []
    all_ok = 0
    all_extra = 0
    all_reason = Counter()
    all_widths = Counter()
    all_lengths = []
    all_stackups = Counter()
    sim_h = 0.635
    sim_er = 3.66
    minutes = []
    for i, sdir in enumerate(labeled):
        rec = check_sample(sdir)
        if rec["ok"]:
            all_ok += 1
        else:
            all_fail_ids.append({"id": rec["id"], "reasons": rec["reasons"]})
            for r in rec["reasons"]:
                all_reason[r] += 1
        if rec.get("extra_board_segments_not_in_routes"):
            all_extra += 1
        for w in rec.get("trace_widths_mm") or []:
            all_widths[str(w)] += 1
        if rec.get("path_length_mm") is not None:
            all_lengths.append(rec["path_length_mm"])
        key = (
            rec.get("stackup_block"),
            rec.get("stackup_thickness_mm"),
            rec.get("n_copper_layers"),
            rec.get("epsilon_r_file"),
            str(rec.get("dielectric_materials")),
        )
        all_stackups[str(key)] += 1
        sim_p = sdir / "sim.json"
        if sim_p.exists():
            sim = json.loads(sim_p.read_text())
            m = (sim.get("openems_embed_v22") or {}).get("minutes")
            if m is not None:
                minutes.append(float(m))
        if (i + 1) % 200 == 0:
            print(f"full {i+1}/{len(labeled)} ok={all_ok} fail={len(all_fail_ids)}", flush=True)

    out = {
        "n_labeled": len(labeled),
        "check_set_n": n,
        "check_set_sources": sorted(sources),
        "check_set_topologies": sorted(topos),
        "check_set_fail": n_fail,
        "check_set_fail_rate": fail_rate,
        "check_set_fail_reasons": dict(reason_counts),
        "check_set_fails": [{"id": r["id"], "reasons": r["reasons"], "reconstructed_hash": r.get("reconstructed_hash"), "stored": (r.get("hashes") or {}).get("label")} for r in fail],
        "check_set_extra_board_copper": extra_copper,
        "full_ok": all_ok,
        "full_fail": len(all_fail_ids),
        "full_fail_rate": (len(all_fail_ids) / len(labeled)) if labeled else 1.0,
        "full_fail_reasons": dict(all_reason),
        "full_fail_ids": all_fail_ids,
        "full_extra_board_copper": all_extra,
        "trace_widths_mm": dict(all_widths),
        "path_length_mm": {
            "n": len(all_lengths),
            "min": min(all_lengths) if all_lengths else None,
            "max": max(all_lengths) if all_lengths else None,
            "mean": (sum(all_lengths) / len(all_lengths)) if all_lengths else None,
        },
        "board_stackups": dict(all_stackups),
        "simulated_stackup": {
            "h_mm": sim_h,
            "epsilon_r": sim_er,
            "note": "openEMS v2.2 labeler used fixed substrate height 0.635 mm and epsilon_r 3.66 for every sample",
        },
        "simulated_frequencies_Hz": {
            "band": [100e6, 1.5e9],
            "label_checks": [145e6, 435e6, 870e6, 1296e6],
            "stored_f_check": [145e6, 435e6, 870e6, 1270e6, 1296e6, 1305e6],
        },
        "openems_minutes": {
            "n": len(minutes),
            "min": min(minutes) if minutes else None,
            "max": max(minutes) if minutes else None,
            "mean": (sum(minutes) / len(minutes)) if minutes else None,
        },
        "pass_5pct": fail_rate <= 0.05,
    }
    out_dir = Path("/home/haaken/rf-neural-1357-work/v23_measured")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "label_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in out if k not in ("full_fail_ids", "check_set_fails", "board_stackups")}, indent=2))
    print("wrote", out_dir / "label_check.json")
    if fail_rate > 0.05:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
