#!/usr/bin/env python3
"""Place unlocked RF parts on a working copy of SDR-repeater.

The source board is copied first. KiCad-locked parts stay fixed. Only unlocked
RF parts move. This run is an evaluation of the final model; it is not used
for tuning.
"""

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
from legal_place_v24 import PlaceState, anneal_safe, pad_xy, rf_hops, world_pads  # noqa: E402

SRC = ROOT / "target" / "sdr-repeater.kicad_pcb"
DEFAULT_OUT = ROOT / "out" / "v24_netplace" / "sdr_repeater_final"
DEFAULT_MODEL = ROOT / "models" / "v24_netplace" / "final_all" / "gnn_place.json"
SEED = 24
SEARCH_SECONDS = 12.0


def copy_board(dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC, dst)
    for suf in (".kicad_pro", ".kicad_dru", ".kicad_prl"):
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


def hop_distances(state, hops) -> list[float]:
    out = []
    for rec in hops:
        a, b = rec[0], rec[1]
        if a.split(".", 1)[0] not in state.pose or b.split(".", 1)[0] not in state.pose:
            continue
        ax, ay = pad_xy(state, a)
        bx, by = pad_xy(state, b)
        out.append(math.hypot(ax - bx, ay - by))
    return out


def metrics(graph, poses, moved_refs, hops, chain) -> dict:
    st_graph = json.loads(json.dumps(graph))
    by = {p["reference"]: p for p in st_graph["parts"]}
    for ref, rec in poses.items():
        if ref in by:
            by[ref]["x_mm"] = rec["x_mm"]
            by[ref]["y_mm"] = rec["y_mm"]
            by[ref]["rotation_deg"] = rec["rotation_deg"]
    locked = [p["reference"] for p in st_graph["parts"] if p["reference"] not in moved_refs]
    state = PlaceState(st_graph, [], locked)
    state.active = set(state.parts)
    overlaps = 0
    pads_out = 0
    in_cutout = 0
    non90 = 0
    outline = state.outline
    from shapely.geometry import Point

    check_refs = list(state.parts) if not moved_refs else list(moved_refs)
    overlap_refs = list(state.parts)
    for ref in check_refs:
        cy = state.courtyard_of(ref)
        part = state.parts[ref]
        x, y, rot = state.pose[ref]
        for px, py, _ in world_pads(part, x, y, rot):
            if not outline.contains(Point(px, py)):
                pads_out += 1
        kind = state.parts[ref].get("kind") or ""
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
                if state.has_fp_courtyard.get(ref) and state.has_fp_courtyard.get(other):
                    overlaps += 1
    hop_ds = hop_distances(state, hops)
    order_err = 0
    seq = [r for r in chain if r in state.pose]
    for i in range(len(seq) - 1):
        a, b = seq[i], seq[i + 1]
        ax, ay, _ = state.pose[a]
        bx, by, _ = state.pose[b]
        dab = math.hypot(ax - bx, ay - by)
        for c in seq:
            if c in (a, b):
                continue
            cx, cy, _ = state.pose[c]
            if math.hypot(ax - cx, ay - cy) + 1e-6 < dab and math.hypot(cx - bx, cy - by) + 1e-6 < dab:
                order_err += 1
                break
    locked_moved = []
    orig = {p["reference"]: p for p in graph["parts"]}
    for ref, part in orig.items():
        if ref in moved_refs:
            continue
        src = poses.get(ref) or {"x_mm": part["x_mm"], "y_mm": part["y_mm"]}
        if abs(src["x_mm"] - part["x_mm"]) > 0.01 or abs(src["y_mm"] - part["y_mm"]) > 0.01:
            locked_moved.append(ref)
    kicad_locked_moved = []
    for part in graph["parts"]:
        if not part.get("locked"):
            continue
        ref = part["reference"]
        src = poses.get(ref)
        if src and (
            abs(src["x_mm"] - part["x_mm"]) > 0.01 or abs(src["y_mm"] - part["y_mm"]) > 0.01
        ):
            kicad_locked_moved.append(ref)
    return {
        "courtyard_overlaps": overlaps,
        "pads_outside": pads_out,
        "parts_in_cutout": in_cutout,
        "mean_rf_hop_mm": float(sum(hop_ds) / len(hop_ds)) if hop_ds else None,
        "max_rf_hop_mm": float(max(hop_ds)) if hop_ds else None,
        "chain_order_errors": order_err,
        "non90_rotations": non90,
        "locked_moved": locked_moved,
        "kicad_locked_moved": kicad_locked_moved,
        "n_hops": len(hop_ds),
        "n_moved": len(moved_refs),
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
    bbox = (graph.get("outline") or {}).get("bbox") or [0, 0, 100, 100]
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
        color = "#1f77b4"
        if pts:
            ax.add_patch(MPoly(pts, fill=True, facecolor=color, alpha=0.35, edgecolor=color))
        pos = fp.GetPosition()
        ax.text(pos.x / 1e6, pos.y / 1e6, ref, fontsize=6, ha="center", va="center")
    ax.set_aspect("equal")
    pad = 4.0
    ax.set_xlim(bbox[0] - pad, bbox[2] + pad)
    ax.set_ylim(bbox[3] + pad, bbox[1] - pad)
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


def seed_from_gnn_then_repair(graph, movable, locked, poses, rng):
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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not SRC.exists():
        raise SystemExit(f"missing target board {SRC}")
    work_src = out_dir / "source_copy" / "sdr-repeater.kicad_pcb"
    copy_board(work_src)

    graph = build_graph(work_src)
    kicad_locked = [p["reference"] for p in graph["parts"] if p.get("locked")]
    movable = [
        p["reference"]
        for p in graph["parts"]
        if p.get("rf") and not p.get("locked")
    ]
    locked = [p["reference"] for p in graph["parts"] if p["reference"] not in movable]
    hops = rf_hops(graph)
    chain = list((graph.get("rf") or {}).get("order") or [])
    lock_info = {
        "kicad_locked": kicad_locked,
        "n_kicad_locked": len(kicad_locked),
        "movable_unlocked_rf": movable,
        "n_movable": len(movable),
        "n_locked_fixed": len(locked),
        "reason": "KiCad lock flags if present; otherwise unlocked RF parts move and all other parts stay fixed",
    }
    (out_dir / "lock_config.json").write_text(json.dumps(lock_info, indent=2) + "\n")
    print(json.dumps(lock_info, indent=2))

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"missing model {model_path}")
    model = load_model(model_path)
    rng = random.Random(SEED)

    orig_pcb = out_dir / "original" / "sdr-repeater.kicad_pcb"
    copy_board(orig_pcb)
    orig_poses = original_poses(graph, [p["reference"] for p in graph["parts"]])
    orig_m = metrics(graph, orig_poses, [], hops, chain)
    render_rf(orig_pcb, out_dir / "png" / "before_rf.png", graph)

    t0 = time.time()
    gnn_p = gnn_poses(graph, model, movable, rng)
    gnn_pcb = out_dir / "gnn" / "sdr-repeater.kicad_pcb"
    copy_board(gnn_pcb)
    apply_poses(gnn_pcb, gnn_p)
    gnn_m = metrics(graph, gnn_p, movable, hops, chain)
    render_rf(gnn_pcb, out_dir / "png" / "gnn_rf.png", graph)

    t1 = time.time()
    _legal, state, repaired = seed_from_gnn_then_repair(graph, movable, locked, gnn_p, rng)
    search_error = None
    search_poses = None
    search_m = None
    search_pcb = None
    if state is None or not state.all_movable_legal():
        search_error = "could not make a legal start from GNN poses"
    else:
        anneal_safe(state, hops, rng, SEARCH_SECONDS)
        search_poses = poses_from_state(state, movable)
        search_pcb = out_dir / "gnn_search" / "sdr-repeater.kicad_pcb"
        copy_board(search_pcb)
        apply_poses(search_pcb, search_poses)
        search_m = metrics(graph, search_poses, movable, hops, chain)
        render_rf(search_pcb, out_dir / "png" / "after_rf.png", graph)

    results = {
        "original": {"metrics": orig_m, "pcb": str(orig_pcb)},
        "gnn": {"metrics": gnn_m, "pcb": str(gnn_pcb), "runtime_s": time.time() - t0, "poses": gnn_p},
        "gnn_search": {
            "metrics": search_m,
            "pcb": None if search_pcb is None else str(search_pcb),
            "runtime_s": time.time() - t1,
            "search_seconds": SEARCH_SECONDS,
            "repaired_from_gnn": repaired,
            "error": search_error,
            "poses": search_poses,
        },
    }

    for name, rec in results.items():
        pcb_s = rec.get("pcb")
        if not pcb_s:
            continue
        pcb = Path(pcb_s)
        moved = [] if name == "original" else movable
        stripped = pcb.with_name("sdr-repeater.stripped.kicad_pcb")
        shutil.copy2(pcb, stripped)
        for suf in (".kicad_pro", ".kicad_dru"):
            if pcb.with_suffix(suf).exists():
                shutil.copy2(pcb.with_suffix(suf), stripped.with_suffix(suf))
        strip_info = (
            remove_moved_rf_tracks(stripped, graph, moved)
            if moved
            else {"removed_tracks": 0, "removed_vias": 0}
        )
        drc = run_drc(stripped, stripped.with_suffix(".drc.json"))
        rec["strip"] = strip_info
        rec["drc"] = {k: drc[k] for k in drc if k != "unconnected_items"}
        rec["unconnected_items"] = drc.get("unconnected_items")

    payload = {
        "board": "SDR-repeater working copy",
        "source": str(SRC),
        "source_copied_to": str(work_src),
        "model_path": str(model_path),
        "note": "Evaluation only. This result was not used for tuning.",
        "locks": lock_info,
        "rf_order": chain,
        "n_rf": graph.get("n_rf"),
        "n_hops": len(hops),
        "results": results,
        "png_before": str(out_dir / "png" / "before_rf.png"),
        "png_after": str(out_dir / "png" / "after_rf.png"),
    }
    (out_dir / "compare.json").write_text(json.dumps(payload, indent=2) + "\n")
    summary = {
        "original": orig_m,
        "gnn": gnn_m,
        "gnn_search": search_m,
        "gnn_search_error": search_error,
        "original_drc": results["original"].get("drc"),
        "gnn_drc": results["gnn"].get("drc"),
        "gnn_search_drc": results["gnn_search"].get("drc"),
        "png_before": payload["png_before"],
        "png_after": payload["png_after"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
