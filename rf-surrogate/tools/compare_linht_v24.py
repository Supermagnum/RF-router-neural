#!/usr/bin/env python3
"""Compare placement methods on a copy of LinHT-hw."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pcbnew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_graph_v24 import build_graph, net_class  # noqa: E402
from gnn_place_v24 import load_model, predict_hidden  # noqa: E402
from infer_layout_v22 import infer_layout, parts_from_pcb  # noqa: E402
from layout_v22 import outline_from_pcb  # noqa: E402
from legal_place_v24 import (  # noqa: E402
    PlaceState,
    anneal_safe,
    pad_xy,
    random_legal_start,
    rf_hops,
)

OUT = ROOT / "out" / "v24_netplace" / "linht_compare"
SRC = ROOT / "refs" / "M17-Project__LinHT-hw" / "linht-hw.kicad_pcb"
LOCKS = ["J1", "J4"]
SEEDS = [11, 22, 33, 44, 55]
SEARCH_SECONDS = 12.0
# Same RX/TX pad hops used for the original 2.315 mm mean.
LINHT_CHAIN_HOPS = [
    ("J1.1", "FL1.3"),
    ("FL1.1", "C15.2"),
    ("C15.1", "U9.2"),
    ("U9.11", "C14.2"),
    ("C14.1", "U11.2"),
    ("U11.14", "U2.2"),
    ("U2.14", "L2.1"),
    ("L2.2", "IC1.27"),
    ("IC1.30", "C52.1"),
    ("C52.2", "C54.1"),
    ("C54.2", "U7.3"),
    ("U7.9", "C56.2"),
    ("C56.2", "L7.1"),
    ("L7.2", "C55.1"),
    ("C55.2", "U9.5"),
    ("U9.2", "C15.1"),
    ("FL1.3", "J1.1"),
]
RX_ORDER = ["J1", "FL1", "C15", "U9", "C14", "U11", "U2", "L2", "IC1"]
TX_ORDER = ["IC1", "C52", "C54", "U7", "L7", "C55", "U9", "FL1", "J1"]
ORIG_MEAN_HOP = 2.315


def copy_board(dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC, dst)
    for suf in (".kicad_pro", ".kicad_dru"):
        s = SRC.with_suffix(suf)
        if s.exists():
            shutil.copy2(s, dst.with_suffix(suf))


def apply_poses(pcb: Path, poses: dict) -> None:
    board = pcbnew.LoadBoard(str(pcb))
    for ref, rec in poses.items():
        fp = board.FindFootprintByReference(ref)
        if fp is None:
            continue
        fp.SetPosition(pcbnew.VECTOR2I(int(pcbnew.FromMM(rec["x_mm"])), int(pcbnew.FromMM(rec["y_mm"]))))
        fp.SetOrientationDegrees(float(rec["rotation_deg"]))
    pcbnew.SaveBoard(str(pcb), board)


def original_poses(graph, refs):
    by = {p["reference"]: p for p in graph["parts"]}
    return {
        r: {
            "x_mm": float(by[r]["x_mm"]),
            "y_mm": float(by[r]["y_mm"]),
            "rotation_deg": float(by[r]["rotation_deg"]),
        }
        for r in refs
    }


def chain_hop_distances(state) -> list[float]:
    out = []
    for a, b in LINHT_CHAIN_HOPS:
        if a.split(".", 1)[0] not in state.pose or b.split(".", 1)[0] not in state.pose:
            continue
        ax, ay = pad_xy(state, a)
        bx, by = pad_xy(state, b)
        out.append(math.hypot(ax - bx, ay - by))
    return out


def between_u11_u2(state, chain_refs) -> list[str]:
    if "U11" not in state.pose or "U2" not in state.pose:
        return ["missing"]
    x1, y1, _ = state.pose["U11"]
    x2, y2, _ = state.pose["U2"]
    vx, vy = x2 - x1, y2 - y1
    length = math.hypot(vx, vy) or 1.0
    ux, uy = vx / length, vy / length
    intruders = []
    for ref in chain_refs:
        if ref in ("U11", "U2") or ref not in state.pose:
            continue
        x, y, _ = state.pose[ref]
        t = ((x - x1) * ux + (y - y1) * uy) / length
        if t <= 0.08 or t >= 0.92:
            continue
        px = x1 + t * length * ux
        py = y1 + t * length * uy
        if math.hypot(x - px, y - py) < 3.5:
            intruders.append(ref)
    return intruders


def metrics(graph, poses, moved_refs) -> dict:
    st_graph = json.loads(json.dumps(graph))
    by = {p["reference"]: p for p in st_graph["parts"]}
    for ref, rec in poses.items():
        if ref in by:
            by[ref]["x_mm"] = rec["x_mm"]
            by[ref]["y_mm"] = rec["y_mm"]
            by[ref]["rotation_deg"] = rec["rotation_deg"]
    movable = list(moved_refs)
    locked = [p["reference"] for p in st_graph["parts"] if p["reference"] not in moved_refs]
    state = PlaceState(st_graph, [], locked)
    state.active = set(state.parts)
    overlaps = 0
    pads_out = 0
    in_cutout = 0
    non90 = 0
    outline = state.outline
    from shapely.geometry import Point
    from legal_place_v24 import world_pads

    check_refs = list(state.parts) if not moved_refs else list(moved_refs)
    overlap_refs = list(state.parts)
    for ref in check_refs:
        cy = state.courtyard_of(ref)
        part = state.parts[ref]
        x, y, rot = state.pose[ref]
        for px, py, _ in world_pads(part, x, y, rot):
            if not outline.contains(Point(px, py)):
                pads_out += 1
        kind = (state.parts[ref].get("kind") or "")
        if kind != "mechanical" and not str(ref).upper().startswith("TAB") and not outline.contains(cy.centroid):
            in_cutout += 1
        rot_n = rot % 360.0
        nearest = min(abs(rot_n - c) for c in (0, 90, 180, 270, 360))
        if nearest > 1.0:
            non90 += 1
    for i, ref in enumerate(overlap_refs):
        for other in overlap_refs[i + 1 :]:
            if state.parts[other].get("side") != state.parts[ref].get("side"):
                continue
            if moved_refs and ref not in moved_refs and other not in moved_refs:
                continue
            ca = state.courtyard_of(ref)
            cb = state.courtyard_of(other)
            if ca.intersects(cb) and ca.intersection(cb).area > 0.02:
                # KiCad courtyard DRC only flags footprints that have courtyard drawings.
                if state.has_fp_courtyard.get(ref) and state.has_fp_courtyard.get(other):
                    overlaps += 1
    hop_ds = chain_hop_distances(state)
    order = RX_ORDER + TX_ORDER[1:]
    order_err = 0
    for seq in (RX_ORDER, TX_ORDER):
        for i in range(len(seq) - 1):
            a, b = seq[i], seq[i + 1]
            if a not in state.pose or b not in state.pose:
                continue
            ax, ay, _ = state.pose[a]
            bx, by, _ = state.pose[b]
            dab = math.hypot(ax - bx, ay - by)
            for c in seq:
                if c in (a, b) or c not in state.pose:
                    continue
                cx, cy, _ = state.pose[c]
                if math.hypot(ax - cx, ay - cy) + 1e-6 < dab and math.hypot(cx - bx, cy - by) + 1e-6 < dab:
                    order_err += 1
                    break
    u11u2 = None
    if "U11" in state.pose and "U2" in state.pose:
        ax, ay = pad_xy(state, "U11.14")
        bx, by = pad_xy(state, "U2.2")
        u11u2 = math.hypot(ax - bx, ay - by)
    locked_moved = []
    orig = {p["reference"]: p for p in graph["parts"]}
    for ref in LOCKS:
        src = poses.get(ref) or {
            "x_mm": orig[ref]["x_mm"],
            "y_mm": orig[ref]["y_mm"],
        }
        if abs(src["x_mm"] - orig[ref]["x_mm"]) > 0.01 or abs(src["y_mm"] - orig[ref]["y_mm"]) > 0.01:
            locked_moved.append(ref)
    return {
        "courtyard_overlaps": overlaps,
        "pads_outside": pads_out,
        "parts_in_cutout": in_cutout,
        "mean_rf_hop_mm": float(sum(hop_ds) / len(hop_ds)) if hop_ds else None,
        "max_rf_hop_mm": float(max(hop_ds)) if hop_ds else None,
        "u11_u2_mm": u11u2,
        "chain_order_errors": order_err,
        "non90_rotations": non90,
        "locked_moved": locked_moved,
        "n_hops": len(hop_ds),
        "u11_u2_intruders": between_u11_u2(state, RX_ORDER),
        "u11_next_to_u2": len(between_u11_u2(state, RX_ORDER)) == 0,
    }


def remove_moved_rf_tracks(pcb: Path, graph, moved_refs) -> dict:
    board = pcbnew.LoadBoard(str(pcb))
    if board is None or not hasattr(board, "GetTracks"):
        raise RuntimeError(f"could not load board for track strip: {pcb}")
    rf_nets = set()
    by = {p["reference"]: p for p in graph["parts"]}
    for ref in moved_refs:
        for pad in by[ref]["pads"]:
            name = pad.get("net_name") or ""
            if name and net_class(name) == "signal":
                rf_nets.add(name)
    removed_tracks = 0
    removed_vias = 0
    to_remove = []
    tracks = board.GetTracks()
    for tr in list(tracks):
        name = tr.GetNetname()
        if name in rf_nets:
            to_remove.append(tr)
    for tr in to_remove:
        if tr.GetClass() == "PCB_VIA":
            removed_vias += 1
        else:
            removed_tracks += 1
        board.Delete(tr)
    pcbnew.SaveBoard(str(pcb), board)
    return {"removed_tracks": removed_tracks, "removed_vias": removed_vias, "rf_nets": sorted(rf_nets)}


def run_drc(pcb: Path, report: Path) -> dict:
    cmd = [
        "kicad-cli",
        "pcb",
        "drc",
        "--format",
        "json",
        "--severity-all",
        "--output",
        str(report),
        str(pcb),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    data = json.loads(report.read_text()) if report.exists() else {}
    viol = data.get("violations") or []
    unconn = data.get("unconnected_items") or []
    types = {}
    for v in viol:
        types[v.get("type")] = types.get(v.get("type"), 0) + 1
    return {
        "returncode": r.returncode,
        "n_violations": len(viol),
        "n_unconnected": len(unconn),
        "n_courtyard": types.get("courtyards_overlap", 0),
        "types": types,
        "unconnected_items": unconn[:30],
    }


def render_rf(pcb: Path, png: Path, graph) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly

    board = pcbnew.LoadBoard(str(pcb))
    rf = set((graph.get("rf") or {}).get("rf_refs") or [])
    fig, ax = plt.subplots(figsize=(8, 8))
    outline = (graph.get("outline") or {}).get("outline") or []
    if outline:
        ax.add_patch(MPoly(outline, fill=False, edgecolor="black", linewidth=1.0))
    for hole in (graph.get("outline") or {}).get("cutouts") or []:
        ax.add_patch(MPoly(hole, fill=True, facecolor="#eeeeee", edgecolor="black", linewidth=0.5))
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        if ref not in rf:
            continue
        cy = fp.GetCourtyard(pcbnew.B_CrtYd if fp.IsFlipped() else pcbnew.F_CrtYd)
        pts = []
        if cy and cy.OutlineCount():
            ol = cy.COutline(0)
            for i in range(ol.PointCount()):
                p = ol.CPoint(i)
                pts.append((p.x / 1e6, p.y / 1e6))
        color = "#d62728" if ref in ("U11", "U2") else "#1f77b4"
        if pts:
            ax.add_patch(MPoly(pts, fill=True, facecolor=color, alpha=0.35, edgecolor=color))
        pos = fp.GetPosition()
        ax.text(pos.x / 1e6, pos.y / 1e6, ref, fontsize=6, ha="center", va="center")
    ax.set_aspect("equal")
    ax.set_xlim(100, 146)
    ax.set_ylim(150, 54)
    ax.set_title(png.stem)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def gnn_poses(graph, model, hidden, rng):
    pred = predict_hidden(model, graph, set(hidden), rng)
    poses = {}
    for ref in hidden:
        if ref not in pred:
            raise RuntimeError(f"GNN produced no pose for {ref}")
        poses[ref] = pred[ref]
    return poses


def poses_from_state(state, refs):
    out = {}
    for ref in refs:
        x, y, rot = state.pose[ref]
        out[ref] = {"x_mm": x, "y_mm": y, "rotation_deg": rot}
    return out


def v22_poses(movable):
    parts = parts_from_pcb(SRC)
    outline = outline_from_pcb(SRC)
    layout = infer_layout(parts, outline, band="UHF")
    by = {p["reference"]: p for p in layout.get("component_placement") or []}
    rot = {r["reference"]: r["rotation_deg"] for r in layout.get("component_rotation") or []}
    poses = {}
    for ref in movable:
        p = by[ref]
        poses[ref] = {
            "x_mm": float(p["x_mm"]),
            "y_mm": float(p["y_mm"]),
            "rotation_deg": float(rot.get(ref, p.get("rotation_deg") or 0.0)),
        }
    return poses, layout


def seed_from_gnn_then_repair(graph, movable, locked, poses, rng):
    """Use GNN poses where legal. Repair only illegal parts with a random legal pose.

    Original movable positions are never restored.
    """
    state = PlaceState(graph, movable, locked)
    state.active = set(state.parts) - set(movable)
    bbox = state.outline.bounds
    rots = [0.0, 90.0, 180.0, 270.0]
    repaired = []
    order = sorted(movable, key=lambda r: -(state.local[r].area if state.local[r] is not None else 0))
    for ref in order:
        rec = poses[ref]
        state.set_pose(ref, rec["x_mm"], rec["y_mm"], rec["rotation_deg"])
        if state.legal_ref(ref):
            state.active.add(ref)
            continue
        placed = False
        for _ in range(250):
            x = rng.uniform(bbox[0] + 1.0, bbox[2] - 1.0)
            y = rng.uniform(bbox[1] + 1.0, bbox[3] - 1.0)
            rot = rng.choice(rots)
            state.set_pose(ref, x, y, rot)
            if state.legal_ref(ref):
                state.active.add(ref)
                placed = True
                repaired.append(ref)
                break
        if not placed:
            return None, state, repaired
    state.active.update(movable)
    return poses_from_state(state, movable), state, repaired


def mean_metric(rows, key):
    vals = [r["metrics"][key] for r in rows if r.get("metrics") and r["metrics"].get(key) is not None]
    if not vals:
        return None
    return sum(vals) / len(vals)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models" / "v24_netplace" / "gnn_place.json",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "out" / "v24_netplace" / "linht_compare",
    )
    ap.add_argument(
        "--label",
        default="",
        help="Optional label stored in compare.json, e.g. seen in training.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print("LOCK CONFIG (LinHT has no KiCad lock flags):", LOCKS)
    graph = build_graph(SRC, lock_refs=LOCKS)
    (out_dir / "lock_config.json").write_text(
        json.dumps({"locks": LOCKS, "reason": "no lock flags on LinHT-hw"}, indent=2) + "\n"
    )
    movable = [p["reference"] for p in graph["parts"] if p.get("rf") and p["reference"] not in LOCKS]
    locked = [p["reference"] for p in graph["parts"] if p["reference"] not in movable]
    model_path = Path(args.model)
    print("MODEL", model_path)
    model = load_model(model_path) if model_path.exists() else None
    hops = rf_hops(graph)

    results = []
    orig_pcb = out_dir / "original" / "linht.kicad_pcb"
    copy_board(orig_pcb)
    orig_poses = original_poses(graph, movable)
    orig_m = metrics(graph, orig_poses, [])
    render_rf(orig_pcb, out_dir / "png" / "original_rf.png", graph)
    results.append(
        {
            "method": "original",
            "seed": None,
            "metrics": orig_m,
            "runtime_s": 0.0,
            "pcb": str(orig_pcb),
            "poses": orig_poses,
        }
    )

    t0 = time.time()
    v22, _layout = v22_poses(movable)
    v22_pcb = out_dir / "v22_layout" / "linht.kicad_pcb"
    copy_board(v22_pcb)
    apply_poses(v22_pcb, v22)
    v22_m = metrics(graph, v22, movable)
    render_rf(v22_pcb, out_dir / "png" / "v22_layout_rf.png", graph)
    results.append(
        {
            "method": "v22_layout",
            "seed": None,
            "metrics": v22_m,
            "runtime_s": time.time() - t0,
            "pcb": str(v22_pcb),
            "poses": v22,
        }
    )

    for seed in SEEDS:
        rng = random.Random(seed)
        t0 = time.time()
        state = PlaceState(graph, movable, locked)
        if not random_legal_start(state, rng, tries=300):
            results.append({"method": "random_search", "seed": seed, "error": "no legal random start"})
        else:
            anneal_safe(state, hops, rng, SEARCH_SECONDS)
            poses = poses_from_state(state, movable)
            pcb = out_dir / f"random_search_s{seed}" / "linht.kicad_pcb"
            copy_board(pcb)
            apply_poses(pcb, poses)
            m = metrics(graph, poses, movable)
            render_rf(pcb, out_dir / "png" / f"random_search_s{seed}_rf.png", graph)
            results.append(
                {
                    "method": "random_search",
                    "seed": seed,
                    "metrics": m,
                    "runtime_s": time.time() - t0,
                    "pcb": str(pcb),
                    "poses": poses,
                }
            )

        t0 = time.time()
        gnn_p = None
        if model is None:
            results.append({"method": "gnn", "seed": seed, "error": "model missing"})
        else:
            gnn_p = gnn_poses(graph, model, movable, rng)
            pcb = out_dir / f"gnn_s{seed}" / "linht.kicad_pcb"
            copy_board(pcb)
            apply_poses(pcb, gnn_p)
            m = metrics(graph, gnn_p, movable)
            render_rf(pcb, out_dir / "png" / f"gnn_s{seed}_rf.png", graph)
            results.append(
                {
                    "method": "gnn",
                    "seed": seed,
                    "metrics": m,
                    "runtime_s": time.time() - t0,
                    "pcb": str(pcb),
                    "poses": gnn_p,
                }
            )

        t0 = time.time()
        if gnn_p is None:
            results.append({"method": "gnn_search", "seed": seed, "error": "model missing"})
        else:
            _legal, state, repaired = seed_from_gnn_then_repair(graph, movable, locked, gnn_p, rng)
            if state is None or not state.all_movable_legal():
                results.append(
                    {
                        "method": "gnn_search",
                        "seed": seed,
                        "error": "could not make a legal start from GNN poses",
                        "repaired": repaired,
                    }
                )
            else:
                anneal_safe(state, hops, rng, SEARCH_SECONDS)
                poses = poses_from_state(state, movable)
                pcb = out_dir / f"gnn_search_s{seed}" / "linht.kicad_pcb"
                copy_board(pcb)
                apply_poses(pcb, poses)
                m = metrics(graph, poses, movable)
                render_rf(pcb, out_dir / "png" / f"gnn_search_s{seed}_rf.png", graph)
                results.append(
                    {
                        "method": "gnn_search",
                        "seed": seed,
                        "metrics": m,
                        "runtime_s": time.time() - t0,
                        "search_seconds": SEARCH_SECONDS,
                        "repaired_from_gnn": repaired,
                        "pcb": str(pcb),
                        "poses": poses,
                    }
                )

    for rec in results:
        if rec.get("error") or not rec.get("pcb"):
            continue
        pcb = Path(rec["pcb"])
        moved = movable if rec["method"] != "original" else []
        stripped = pcb.with_name("linht.stripped.kicad_pcb")
        shutil.copy2(pcb, stripped)
        for suf in (".kicad_pro", ".kicad_dru"):
            if pcb.with_suffix(suf).exists():
                shutil.copy2(pcb.with_suffix(suf), stripped.with_suffix(suf))
        try:
            strip_info = (
                remove_moved_rf_tracks(stripped, graph, moved)
                if moved
                else {"removed_tracks": 0, "removed_vias": 0}
            )
            report = stripped.with_suffix(".drc.json")
            drc = run_drc(stripped, report)
            rec["strip"] = strip_info
            rec["drc"] = {k: drc[k] for k in drc if k != "unconnected_items"}
            rec["unconnected_items"] = drc.get("unconnected_items")
        except Exception as exc:
            rec["strip_error"] = str(exc)
            rec["drc"] = {"error": str(exc)}

    by_method = {}
    for rec in results:
        by_method.setdefault(rec["method"], []).append(rec)
    summary = {}
    for method, rows in by_method.items():
        ok = [r for r in rows if r.get("metrics")]
        summary[method] = {
            "n": len(ok),
            "mean_overlaps": mean_metric(ok, "courtyard_overlaps"),
            "mean_pads_outside": mean_metric(ok, "pads_outside"),
            "mean_rf_hop_mm": mean_metric(ok, "mean_rf_hop_mm"),
            "mean_u11_u2_mm": mean_metric(ok, "u11_u2_mm"),
            "mean_chain_order_errors": mean_metric(ok, "chain_order_errors"),
            "mean_runtime_s": (sum(r.get("runtime_s") or 0.0 for r in ok) / len(ok)) if ok else None,
        }

    gnn_search_rows = [r for r in results if r.get("method") == "gnn_search" and r.get("metrics")]
    random_rows = [r for r in results if r.get("method") == "random_search" and r.get("metrics")]
    best_gs = None
    if gnn_search_rows:
        best_gs = min(
            gnn_search_rows,
            key=lambda r: (
                r["metrics"]["courtyard_overlaps"]
                + r["metrics"]["pads_outside"]
                + r["metrics"]["parts_in_cutout"],
                r["metrics"]["mean_rf_hop_mm"] or 1e9,
            ),
        )
    gs_mean_hop = mean_metric(gnn_search_rows, "mean_rf_hop_mm")
    rnd_mean_hop = mean_metric(random_rows, "mean_rf_hop_mm")
    pass_items = {}
    if best_gs:
        m = best_gs["metrics"]
        pass_items = {
            "zero_courtyard_overlaps": m["courtyard_overlaps"] == 0,
            "zero_pads_outside": m["pads_outside"] == 0,
            "zero_parts_in_cutouts": m["parts_in_cutout"] == 0,
            "locked_unmoved": m["locked_moved"] == [],
            "u11_next_to_u2": bool(m.get("u11_next_to_u2")),
            "mean_rf_hop_le_1_5x_original": (m["mean_rf_hop_mm"] or 1e9) <= 1.5 * ORIG_MEAN_HOP,
            "better_than_random_search": (
                gs_mean_hop is not None and rnd_mean_hop is not None and gs_mean_hop < rnd_mean_hop
            ),
        }
    payload = {
        "locks": LOCKS,
        "movable": movable,
        "n_rf": graph.get("n_rf"),
        "rf_order": (graph.get("rf") or {}).get("order"),
        "search_seconds": SEARCH_SECONDS,
        "orig_mean_hop_target_mm": ORIG_MEAN_HOP,
        "model_path": str(model_path),
        "label": args.label,
        "summary": summary,
        "best_gnn_search": {
            "seed": None if not best_gs else best_gs.get("seed"),
            "metrics": None if not best_gs else best_gs.get("metrics"),
        },
        "pass_items": pass_items,
        "phase5_pass": bool(pass_items) and all(pass_items.values()),
        "results": results,
    }
    (out_dir / "compare.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: payload[k] for k in payload if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
