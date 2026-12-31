#!/usr/bin/env python3
"""Run v24 placement-search fix steps 2-6 and write out/v24_search_fix/."""

from __future__ import annotations

import hashlib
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
from compare_linht_v24 import LINHT_CHAIN_HOPS, RX_ORDER, TX_ORDER  # noqa: E402
from gnn_place_v24 import connected_group  # noqa: E402
from legal_place_v24 import PlaceState, cost_of, pad_xy, random_legal_start, rf_hops, world_pads  # noqa: E402
from search_place_v24 import (  # noqa: E402
    chain_built_start,
    cost_terms,
    hop_distances,
    mean_hop,
    nearest_legal_pose,
    refine_connected,
    rf_movable_refs,
    search_anneal,
)
from shapely.geometry import Point  # noqa: E402
from train_place_v24 import (  # noqa: E402
    linh_excluded_records,
    load_graphs,
    split_by_group,
)

OUT = ROOT / "out" / "v24_search_fix"
LINHT = OUT / "boards" / "linht-hw.kicad_pcb"
SDR = OUT / "boards" / "sdr-repeater.kicad_pcb"
LINHT_SRC = ROOT / "refs" / "M17-Project__LinHT-hw" / "linht-hw.kicad_pcb"
SDR_SRC = ROOT / "target" / "sdr-repeater.kicad_pcb"
OLD = ROOT / "out" / "v24_netplace" / "linht_compare_test_no_linht"
SEEDS = [11, 22, 33, 44, 55]
LOCKS = ["J1", "J4"]
SEARCH_S = 22.0
OLD80 = json.loads((ROOT / "out" / "v24_netplace" / "sdr_repeater_final" / "compare.json").read_text())[
    "locks"
]["movable_unlocked_rf"]
OLD_SDR_ORDER = json.loads((ROOT / "out" / "v24_netplace" / "sdr_repeater_final" / "compare.json").read_text())[
    "rf_order"
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def copy_board(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    for suf in (".kicad_pro", ".kicad_dru", ".kicad_prl"):
        s = src.with_suffix(suf)
        if s.exists():
            shutil.copy2(s, dst.with_suffix(suf))


def poses_from_pcb(pcb: Path) -> dict:
    board = pcbnew.LoadBoard(str(pcb))
    out = {}
    for fp in board.GetFootprints():
        p = fp.GetPosition()
        out[fp.GetReference()] = {
            "x_mm": p.x / 1e6,
            "y_mm": p.y / 1e6,
            "rotation_deg": float(fp.GetOrientationDegrees()),
        }
    return out


def apply_poses(pcb: Path, poses: dict) -> None:
    board = pcbnew.LoadBoard(str(pcb))
    for ref, rec in poses.items():
        fp = board.FindFootprintByReference(ref)
        if fp is None:
            continue
        fp.SetPosition(pcbnew.VECTOR2I(int(pcbnew.FromMM(rec["x_mm"])), int(pcbnew.FromMM(rec["y_mm"]))))
        fp.SetOrientationDegrees(float(rec["rotation_deg"]))
    pcbnew.SaveBoard(str(pcb), board)


def pose_map(state: PlaceState) -> dict:
    return {
        ref: {"x_mm": x, "y_mm": y, "rotation_deg": rot}
        for ref, (x, y, rot) in state.pose.items()
    }


def apply_pose_dict(state: PlaceState, poses: dict) -> None:
    for ref, rec in poses.items():
        if ref in state.pose:
            state.set_pose(ref, rec["x_mm"], rec["y_mm"], rec["rotation_deg"])
    state.active = set(state.parts)


def make_state(graph, movable):
    locked = [p["reference"] for p in graph["parts"] if p["reference"] not in movable]
    state = PlaceState(graph, movable, locked)
    state.active = set(state.parts)
    return state


def old_cost_terms(state, hops) -> dict:
    graph = state.graph
    rf_order = (graph.get("rf") or {}).get("order") or []
    hop_len = 0.0
    max_hop = 0.0
    for a, b, _net in hops:
        ax, ay = pad_xy(state, a)
        bx, by = pad_xy(state, b)
        d = math.hypot(ax - bx, ay - by)
        hop_len += d
        max_hop = max(max_hop, d)
    order_pen = 0.0
    for i in range(len(rf_order) - 1):
        a, b = rf_order[i], rf_order[i + 1]
        if a not in state.pose or b not in state.pose:
            continue
        ax, ay, _ = state.pose[a]
        bx, by, _ = state.pose[b]
        order_pen += math.hypot(ax - bx, ay - by)
    segs = [(pad_xy(state, a), pad_xy(state, b), net) for a, b, net in hops]

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def cross(a, b, c, d):
        return (orient(a, b, c) * orient(a, b, d) < 0) and (orient(c, d, a) * orient(c, d, b) < 0)

    crossings = 0
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if segs[i][2] == segs[j][2]:
                continue
            if cross(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                crossings += 1
    shunt = 0.0
    for ref in state.movable:
        part = state.parts[ref]
        pads = part.get("pads") or []
        if len(pads) != 2:
            continue
        names = [p.get("net_name") or "" for p in pads]
        classes = [net_class(n) for n in names]
        if "gnd" in classes or "power" in classes:
            x, y, _ = state.pose[ref]
            sig = names[0] if classes[0] == "signal" else names[1]
            best = 20.0
            for other, op in state.parts.items():
                if other == ref:
                    continue
                for pad in op.get("pads") or []:
                    if pad.get("net_name") == sig:
                        ox, oy, _ = state.pose[other]
                        best = min(best, math.hypot(x - ox, y - oy))
            shunt += best
    terms = {
        "hop_len_mm": hop_len,
        "order_pen_mm": order_pen,
        "crossings": crossings,
        "shunt_mm": shunt,
        "max_hop_mm": max_hop,
        "w_hop": 4.0 * hop_len,
        "w_order": 1.5 * order_pen,
        "w_cross": 8.0 * crossings,
        "w_shunt": 1.2 * shunt,
        "w_hop_small": 0.05 * hop_len,
        "w_max_hop": 0.5 * max_hop,
    }
    terms["cost"] = (
        terms["w_hop"]
        + terms["w_order"]
        + terms["w_cross"]
        + terms["w_shunt"]
        + terms["w_hop_small"]
        + terms["w_max_hop"]
    )
    return terms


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
    types = {}
    courtyard = []
    for v in viol:
        types[v.get("type")] = types.get(v.get("type"), 0) + 1
        if v.get("type") == "courtyards_overlap":
            courtyard.append(v.get("description") or v.get("items"))
    pads_out = 0
    return {
        "returncode": r.returncode,
        "n_violations": len(viol),
        "n_courtyard": types.get("courtyards_overlap", 0),
        "courtyard": courtyard[:20],
        "types": types,
        "pads_out_unused": pads_out,
    }


def pads_outside_and_cutouts(state: PlaceState, refs: list[str]) -> tuple[int, int]:
    pads_out = 0
    in_cutout = 0
    outline = state.outline
    holes = []
    for hole in (state.graph.get("outline") or {}).get("cutouts") or []:
        if hole and len(hole) >= 3:
            try:
                from shapely.geometry import Polygon

                holes.append(Polygon([(float(x), float(y)) for x, y in hole]))
            except Exception:
                pass
    for ref in refs:
        part = state.parts[ref]
        x, y, rot = state.pose[ref]
        for px, py, _ in world_pads(part, x, y, rot):
            if not outline.contains(Point(px, py)):
                pads_out += 1
        # Mouse-bite tabs sit on the outline edge and are not placement parts.
        if str(ref).upper().startswith("TAB") or (part.get("kind") or "") == "mechanical":
            continue
        cy = state.courtyard_of(ref)
        for hole in holes:
            if cy.intersects(hole) and cy.intersection(hole).area > 1e-8:
                in_cutout += 1
                break
    return pads_out, in_cutout


def u11_next_to_u2(state: PlaceState) -> dict:
    if "U11" not in state.pose or "U2" not in state.pose:
        return {"ok": False, "intruders": ["missing"], "hop_mm": None}
    x1, y1, _ = state.pose["U11"]
    x2, y2, _ = state.pose["U2"]
    vx, vy = x2 - x1, y2 - y1
    length = math.hypot(vx, vy) or 1.0
    ux, uy = vx / length, vy / length
    intruders = []
    for ref in RX_ORDER:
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
    ax, ay = pad_xy(state, "U11.14")
    bx, by = pad_xy(state, "U2.2")
    return {
        "ok": len(intruders) == 0,
        "intruders": intruders,
        "hop_mm": math.hypot(ax - bx, ay - by),
    }


def locked_moved(graph, poses, locks) -> list[str]:
    orig = {p["reference"]: p for p in graph["parts"]}
    moved = []
    for ref in locks:
        src = poses.get(ref)
        if not src:
            continue
        if abs(src["x_mm"] - orig[ref]["x_mm"]) > 0.01 or abs(src["y_mm"] - orig[ref]["y_mm"]) > 0.01:
            moved.append(ref)
    return moved


def render_rf(pcb: Path, png: Path, graph, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MPoly

    board = pcbnew.LoadBoard(str(pcb))
    rf = set((graph.get("rf") or {}).get("rf_refs") or [])
    rf.update((graph.get("rf") or {}).get("shunt_refs") or [])
    fig, ax = plt.subplots(figsize=(8, 8))
    outline = (graph.get("outline") or {}).get("outline") or []
    if outline:
        ax.add_patch(MPoly(outline, fill=False, edgecolor="black", linewidth=1.0))
    xs, ys = [], []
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
            xs.extend(p[0] for p in pts)
            ys.extend(p[1] for p in pts)
        pos = fp.GetPosition()
        ax.text(pos.x / 1e6, pos.y / 1e6, ref, fontsize=6, ha="center", va="center")
        xs.append(pos.x / 1e6)
        ys.append(pos.y / 1e6)
    ax.set_aspect("equal")
    if xs and ys:
        pad = 6.0
        ax.set_xlim(min(xs) - pad, max(xs) + pad)
        ax.set_ylim(max(ys) + pad, min(ys) - pad)
    ax.set_title(title)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_cost(history, png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    xs = [h["try"] for h in history]
    ys = [h["cost"] for h in history]
    bs = [h.get("best_legal") for h in history]
    ax.plot(xs, ys, label="current cost")
    if any(v is not None for v in bs):
        ax.plot(xs, [v if v is not None else float("nan") for v in bs], label="best legal")
    ax.set_xlabel("moves tried")
    ax.set_ylabel("cost")
    ax.set_title(title)
    ax.legend()
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=120, bbox_inches="tight")
    plt.close(fig)


def ordered_rx_links(graph) -> list[str]:
    links = (graph.get("rf") or {}).get("links") or []
    want = RX_ORDER
    lines = []
    used = set()
    for i in range(len(want) - 1):
        a, b = want[i], want[i + 1]
        found = None
        for rec in links:
            ra, rb = rec["a"].split(".", 1)[0], rec["b"].split(".", 1)[0]
            if {ra, rb} == {a, b}:
                if ra == a:
                    found = f"{rec['a']} -> {rec['net']} -> {rec['b']}"
                else:
                    found = f"{rec['b']} -> {rec['net']} -> {rec['a']}"
                break
        if found and found not in used:
            lines.append(found)
            used.add(found)
        else:
            lines.append(f"{a} -> ? -> {b}")
    return lines


def chain_print_lines(graph) -> list[str]:
    lines = []
    seen = set()
    for rec in (graph.get("rf") or {}).get("links") or []:
        a, b, net = rec["a"], rec["b"], rec["net"]
        key = tuple(sorted([a, b])) + (net,)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"{a} -> {net} -> {b}")
    return lines


def old_order_errors(graph, order) -> int:
    state = make_state(graph, [])
    seq = [r for r in order if r in state.pose]
    err = 0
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
                err += 1
                break
    return err


def save_result_board(src: Path, dst: Path, poses: dict) -> None:
    copy_board(src, dst)
    apply_poses(dst, poses)


def evaluate_linht(graph, movable, hops, poses, pcb_for_drc: Path | None, locks) -> dict:
    state = make_state(graph, movable)
    apply_pose_dict(state, poses)
    pads_out, _cut_all = pads_outside_and_cutouts(state, list(state.parts))
    _pads_m, cutouts = pads_outside_and_cutouts(state, list(movable) if movable else list(state.parts))
    overlaps = state.courtyard_overlap_pairs()
    rec = {
        "mean_rf_hop_mm": mean_hop(state, hops),
        "max_rf_hop_mm": max(hop_distances(state, hops) or [0.0]),
        "cost": cost_terms(state, hops),
        "checker_overlaps": len(overlaps),
        "overlap_pairs": overlaps,
        "pads_outside": pads_out,
        "parts_in_cutout": cutouts,
        "locked_moved": locked_moved(graph, poses, locks),
        "u11_u2": u11_next_to_u2(state),
        "legal": state.all_movable_legal() and len(overlaps) == 0,
    }
    if pcb_for_drc is not None:
        rec["drc"] = run_drc(pcb_for_drc, pcb_for_drc.with_suffix(".drc.json"))
    return rec


def legalize_refs(state: PlaceState, refs: list[str], rng: random.Random) -> bool:
    bbox = state.outline.bounds
    for ref in refs:
        if state.legal_ref(ref):
            continue
        ok = nearest_legal_pose(state, ref, None, state.pose[ref][:2], rng, allow_overlap=False)
        if ok:
            continue
        placed = False
        for _ in range(80):
            x = rng.uniform(bbox[0] + 2.0, bbox[2] - 2.0)
            y = rng.uniform(bbox[1] + 2.0, bbox[3] - 2.0)
            rot = rng.choice([0.0, 90.0, 180.0, 270.0])
            state.set_pose(ref, x, y, rot)
            if state.legal_ref(ref):
                placed = True
                break
        if not placed:
            return False
    return state.all_movable_legal()


def step2() -> dict:
    print("STEP 2")
    g_l = build_graph(LINHT, lock_refs=LOCKS)
    g_s = build_graph(SDR)
    st_l = make_state(g_l, [])
    hops_l = rf_hops(g_l)
    old_ds = []
    for a, b in LINHT_CHAIN_HOPS:
        ax, ay = pad_xy(st_l, a)
        bx, by = pad_xy(st_l, b)
        old_ds.append(math.hypot(ax - bx, ay - by))
    new_ds = hop_distances(st_l, hops_l)
    rx_lines = ordered_rx_links(g_l)
    rx_ok = [ln.split(" -> ")[0].split(".")[0] for ln in rx_lines] == RX_ORDER[:-1] and all(
        "?" not in ln for ln in rx_lines
    )
    # Confirm printed RX part sequence.
    printed_parts = ["J1"]
    for ln in rx_lines:
        printed_parts.append(ln.split(" -> ")[-1].split(".")[0])
    rx_match = printed_parts == RX_ORDER

    sdr_rows = []
    new_chain = set(g_s["rf"]["rf_refs"])
    new_shunt = set(g_s["rf"]["shunt_refs"])
    by = {p["reference"]: p for p in g_s["parts"]}
    for ref in OLD80:
        part = by[ref]
        pads = [(pad.get("number"), pad.get("net_name")) for pad in part.get("pads") or []]
        if ref in new_chain:
            decision = "keep_chain"
            reason = g_s["rf"]["reasons"].get(ref)
        elif ref in new_shunt:
            decision = "keep_shunt"
            reason = "shunt or bias part attached to a chain node"
        else:
            decision = "remove"
            nets = [pad.get("net_name") or "" for pad in part.get("pads") or []]
            reason = "not on the RF series/switch/filter/amplifier chain; nets " + ", ".join(nets)
        sdr_rows.append(
            {
                "ref": ref,
                "kind": part.get("kind"),
                "value": part.get("value"),
                "pads": pads,
                "old_included": True,
                "decision": decision,
                "reason": reason,
            }
        )
    old_err = old_order_errors(g_s, OLD_SDR_ORDER)
    payload = {
        "linht_starts": g_l["rf"]["starts"],
        "linht_order": g_l["rf"]["order"],
        "linht_shunts": g_l["rf"]["shunt_refs"],
        "linht_rx_required": RX_ORDER,
        "linht_rx_print": rx_lines,
        "linht_rx_match": rx_match,
        "linht_chain_print": chain_print_lines(g_l),
        "linht_old_17hop_mean_mm": sum(old_ds) / len(old_ds),
        "linht_new_hop_mean_mm": sum(new_ds) / len(new_ds),
        "linht_new_hops": [
            {"a": a, "b": b, "net": n, "mm": d} for (a, b, n), d in zip(hops_l, new_ds)
        ],
        "sdr_starts": g_s["rf"]["starts"],
        "sdr_order": g_s["rf"]["order"],
        "sdr_shunts": g_s["rf"]["shunt_refs"],
        "sdr_reasons": g_s["rf"]["reasons"],
        "sdr_chain_print": chain_print_lines(g_s),
        "sdr_new_hop_mean_mm": mean_hop(make_state(g_s, []), rf_hops(g_s)),
        "sdr_old_80": sdr_rows,
        "sdr_old_order_errors_recomputed": old_err,
        "sdr_old_order_errors_reported": 61,
        "pass": bool(rx_match and abs((sum(old_ds) / len(old_ds)) - 2.315) < 0.002),
    }
    write_json(OUT / "step2_chain.json", payload)
    (OUT / "step2_linht_chain.txt").write_text(
        "LinHT UHF RX\n" + "\n".join(rx_lines) + "\n\nAll chain links\n" + "\n".join(payload["linht_chain_print"]) + "\n"
    )
    (OUT / "step2_sdr_chain.txt").write_text("\n".join(payload["sdr_chain_print"]) + "\n")
    print("step2 pass", payload["pass"], "rx", rx_match, "old hop", payload["linht_old_17hop_mean_mm"], "new hop", payload["linht_new_hop_mean_mm"])
    if not payload["pass"]:
        raise SystemExit("STEP 2 failed")
    return payload


def step3(step2_payload) -> dict:
    print("STEP 3")
    g = build_graph(LINHT, lock_refs=LOCKS)
    hops = rf_hops(g)
    old_mov = json.loads((OLD / "compare.json").read_text())["movable"]
    boards = {
        "original": LINHT,
        "old_search_s33": OLD / "random_search_s33" / "linht.kicad_pcb",
        "old_gnn_search_s33": OLD / "gnn_search_s33" / "linht.kicad_pcb",
    }
    rows = {}
    for name, pcb in boards.items():
        poses = poses_from_pcb(pcb)
        state = make_state(g, old_mov)
        apply_pose_dict(state, poses)
        rows[name] = {
            "old_cost": old_cost_terms(state, hops),
            "new_cost": cost_terms(state, hops),
            "mean_hop_mm": mean_hop(state, hops),
            "old_cost_of": cost_of(state, hops),
        }
        print(name, "old", round(rows[name]["old_cost"]["cost"], 3), "new", round(rows[name]["new_cost"]["cost"], 3), "hop", round(rows[name]["mean_hop_mm"], 3))
    orig_old = rows["original"]["old_cost"]["cost"]
    orig_new = rows["original"]["new_cost"]["cost"]
    better_old = orig_old < rows["old_search_s33"]["old_cost"]["cost"] and orig_old < rows["old_gnn_search_s33"]["old_cost"]["cost"]
    better_new = orig_new < rows["old_search_s33"]["new_cost"]["cost"] and orig_new < rows["old_gnn_search_s33"]["new_cost"]["cost"]
    payload = {
        "rows": rows,
        "original_better_old_cost": better_old,
        "original_better_new_cost": better_new,
        "incremental_cost": "not used; full recalculation on every accepted candidate",
        "pass": bool(better_new),
    }
    write_json(OUT / "step3_cost.json", payload)
    if not payload["pass"]:
        raise SystemExit("STEP 3 failed")
    return payload


def step4(step2_payload) -> dict:
    print("STEP 4")
    g = build_graph(LINHT, lock_refs=LOCKS)
    hops = rf_hops(g)
    movable = rf_movable_refs(g)
    orig_state = make_state(g, movable)
    orig_cost = cost_terms(orig_state, hops)["cost"]
    orig_hop = mean_hop(orig_state, hops)
    limit = 1.5 * orig_hop

    # Test A
    rng = random.Random(11)
    st = make_state(g, movable)
    res_a = search_anneal(st, hops, rng, SEARCH_S)
    plot_cost(res_a["history"], OUT / "png" / "step4_testA_cost.png", "Test A cost vs moves")
    test_a = {
        "start_cost": orig_cost,
        "result_cost": res_a["cost"],
        "start_hop": orig_hop,
        "result_hop": mean_hop(st, hops),
        "legal": res_a["legal"],
        "search": {k: res_a[k] for k in res_a if k not in ("history", "pose")},
        "pass": res_a["legal"] and res_a["cost"] <= orig_cost + 1e-6,
    }
    print("Test A", test_a["pass"], test_a["result_cost"], orig_cost)

    # Test B
    chain_movable = [r for r in (g["rf"]["order"] or []) if r in movable]
    test_b = {}
    for n, seed in ((1, 21), (3, 23), (5, 25)):
        rng = random.Random(seed)
        st = make_state(g, movable)
        victims = chain_movable[:n]
        bbox = st.outline.bounds
        for i, ref in enumerate(victims):
            st.set_pose(ref, bbox[0] + 6.0 + 2.5 * i, bbox[3] - 6.0, 0.0)
        legalize_refs(st, victims, rng)
        shoved_hop = mean_hop(st, hops)
        res = search_anneal(st, hops, rng, SEARCH_S)
        hop = mean_hop(st, hops)
        plot_cost(res["history"], OUT / "png" / f"step4_testB_{n}_cost.png", f"Test B n={n} cost vs moves")
        rec = {
            "victims": victims,
            "shoved_hop": shoved_hop,
            "result_hop": hop,
            "limit": limit,
            "legal": res["legal"],
            "search": {k: res[k] for k in res if k not in ("history", "pose")},
            "pass": res["legal"] and hop <= limit + 1e-9,
        }
        test_b[str(n)] = rec
        print("Test B", n, rec["pass"], hop, limit)
        if not rec["pass"]:
            write_json(OUT / "step4_optimizer.json", {"test_a": test_a, "test_b": test_b, "pass": False})
            raise SystemExit(f"STEP 4 Test B n={n} failed")

    # Test C random start, 5 seeds
    test_c = []
    for seed in SEEDS:
        rng = random.Random(seed)
        st = make_state(g, movable)
        st.active = set(st.parts) - set(movable)
        ok = random_legal_start(st, rng)
        start_hop = mean_hop(st, hops) if ok else None
        res = search_anneal(st, hops, rng, SEARCH_S) if ok else {"legal": False, "history": [], "tries": 0}
        hop = mean_hop(st, hops)
        plot_cost(res.get("history") or [], OUT / "png" / f"step4_testC_s{seed}_cost.png", f"Test C seed {seed}")
        rec = {
            "seed": seed,
            "random_start_ok": ok,
            "start_hop": start_hop,
            "result_hop": hop,
            "legal": bool(res.get("legal")),
            "search": {k: res[k] for k in res if k not in ("history", "pose")},
        }
        test_c.append(rec)
        print("Test C", seed, rec["result_hop"], rec["legal"], rec["search"].get("moves_per_s"))

    # Temperature / step checks from Test A log
    hist = res_a["history"]
    step_ok = res_a["step_start"] > 5.0 and res_a["step_end"] < 0.5
    temp_ok = res_a["t_start"] > 0.5 and res_a["t_end"] < res_a["t_start"]
    payload = {
        "orig_hop": orig_hop,
        "orig_cost": orig_cost,
        "limit_1_5x": limit,
        "test_a": test_a,
        "test_b": test_b,
        "test_c": test_c,
        "step_size_boardwide_to_under_0_5": step_ok,
        "temperature_calibrated": temp_ok,
        "pass": bool(test_a["pass"] and all(test_b[k]["pass"] for k in test_b) and step_ok),
    }
    write_json(OUT / "step4_optimizer.json", payload)
    if not test_a["pass"]:
        raise SystemExit("STEP 4 Test A failed")
    if not step_ok:
        raise SystemExit("STEP 4 step size schedule failed")
    return payload


def run_method(graph, hops, movable, src_pcb, out_dir: Path, seed: int, method: str, locks) -> dict:
    rng = random.Random(seed)
    state = make_state(graph, movable)
    t0 = time.time()
    start_info = {}
    if method == "random":
        state.active = set(state.parts) - set(movable)
        ok = random_legal_start(state, rng)
        start_info = {"random_start_ok": ok, "start_hop": mean_hop(state, hops)}
        search = search_anneal(state, hops, rng, SEARCH_S)
    elif method == "chain":
        start_info = chain_built_start(state, hops, rng)
        refine_connected(state, hops, rng, rounds=1)
        search = {"legal": state.all_movable_legal(), "cost": cost_terms(state, hops)["cost"], "history": [], "tries": 0}
    elif method == "chain_search":
        start_info = chain_built_start(state, hops, rng)
        refine_connected(state, hops, rng, rounds=1)
        search = search_anneal(state, hops, rng, SEARCH_S)
    else:
        raise ValueError(method)
    poses = pose_map(state)
    pcb = out_dir / f"{method}_s{seed}.kicad_pcb"
    save_result_board(src_pcb, pcb, poses)
    ev = evaluate_linht(graph, movable, hops, poses, pcb, locks)
    if search.get("history"):
        plot_cost(search["history"], out_dir / f"{method}_s{seed}_cost.png", f"{method} seed {seed}")
    rec = {
        "method": method,
        "seed": seed,
        "start": start_info,
        "search": {k: search[k] for k in search if k not in ("history", "pose")},
        "metrics": ev,
        "pcb": str(pcb.relative_to(ROOT)),
        "runtime_s": time.time() - t0,
    }
    print(method, seed, "hop", round(ev["mean_rf_hop_mm"], 3), "drc", ev.get("drc", {}).get("n_courtyard"), "legal", ev["legal"])
    return rec


def summarize(rows, key="mean_rf_hop_mm"):
    vals = [r["metrics"][key] for r in rows]
    return {"mean": sum(vals) / len(vals), "best": min(vals), "worst": max(vals), "n": len(vals)}


def step5(step2_payload) -> dict:
    print("STEP 5")
    g = build_graph(LINHT, lock_refs=LOCKS)
    hops = rf_hops(g)
    movable = rf_movable_refs(g)
    orig_hop = step2_payload["linht_new_hop_mean_mm"]
    limit = 1.5 * orig_hop
    locks = [p["reference"] for p in g["parts"] if p.get("locked") or p["reference"] in LOCKS]
    out_dir = OUT / "linht"
    orig_eval = evaluate_linht(g, movable, hops, poses_from_pcb(LINHT), LINHT, LOCKS)
    old_rows = []
    for seed in SEEDS:
        pcb = OLD / f"random_search_s{seed}" / "linht.kicad_pcb"
        poses = poses_from_pcb(pcb)
        ev = evaluate_linht(g, movable, hops, poses, None, LOCKS)
        old_rows.append({"seed": seed, "metrics": ev, "pcb": str(pcb.relative_to(ROOT))})
    random_rows = [run_method(g, hops, movable, LINHT, out_dir, seed, "random", LOCKS) for seed in SEEDS]
    chain_rows = [run_method(g, hops, movable, LINHT, out_dir, seed, "chain", LOCKS) for seed in SEEDS]
    chain_search_rows = [run_method(g, hops, movable, LINHT, out_dir, seed, "chain_search", LOCKS) for seed in SEEDS]

    def pass_row(rec):
        m = rec["metrics"]
        drc_n = (m.get("drc") or {}).get("n_courtyard")
        return (
            drc_n == 0
            and m["pads_outside"] == 0
            and m["parts_in_cutout"] == 0
            and not m["locked_moved"]
            and m["u11_u2"]["ok"]
            and m["mean_rf_hop_mm"] <= limit + 1e-9
        )

    seed_pass = {str(r["seed"]): pass_row(r) for r in chain_search_rows}
    all_pass = all(seed_pass.values())
    table = {
        "orig_hop_old_metric_mm": step2_payload["linht_old_17hop_mean_mm"],
        "orig_hop_new_metric_mm": orig_hop,
        "limit_mm": limit,
        "original": orig_eval,
        "old_search": {"rows": old_rows, "hop": summarize(old_rows)},
        "random_start": {"rows": random_rows, "hop": summarize(random_rows)},
        "chain_built_start": {"rows": chain_rows, "hop": summarize(chain_rows)},
        "chain_built_start_search": {"rows": chain_search_rows, "hop": summarize(chain_search_rows)},
        "chain_search_seed_pass": seed_pass,
        "pass": all_pass,
    }
    # PNGs
    render_rf(LINHT, OUT / "png" / "linht_before_rf.png", g, "LinHT original RF area")
    best = min(chain_search_rows, key=lambda r: r["metrics"]["mean_rf_hop_mm"])
    render_rf(ROOT / best["pcb"], OUT / "png" / "linht_after_rf.png", g, "LinHT chain-built + search RF area")
    write_json(OUT / "step5_linht.json", table)

    sdr_result = None
    if all_pass:
        print("STEP 5 LinHT PASS; running SDR-repeater once")
        gs = build_graph(SDR)
        hs = rf_hops(gs)
        mov_s = rf_movable_refs(gs)
        locks_s = [p["reference"] for p in gs["parts"] if p.get("locked")]
        start_poses = poses_from_pcb(SDR)
        st = make_state(gs, mov_s)
        apply_pose_dict(st, start_poses)
        start_hop = mean_hop(st, hs)
        rng = random.Random(24)
        # Start from current placement; do not rebuild from a random or chain start.
        search = search_anneal(st, hs, rng, 40.0)
        poses = pose_map(st)
        sdr_dir = OUT / "sdr"
        pcb = sdr_dir / "sdr-repeater_search.kicad_pcb"
        save_result_board(SDR, pcb, poses)
        after_hop = mean_hop(st, hs)
        pads_out, cutouts = pads_outside_and_cutouts(st, list(st.parts))
        drc = run_drc(pcb, pcb.with_suffix(".drc.json"))
        sdr_result = {
            "start_mean_hop_mm": start_hop,
            "result_mean_hop_mm": after_hop,
            "not_worse": after_hop <= start_hop + 1e-6,
            "legal": st.all_movable_legal(),
            "pads_outside": pads_out,
            "parts_in_cutout": cutouts,
            "locked_moved": locked_moved(gs, poses, locks_s),
            "drc": drc,
            "search": {k: search[k] for k in search if k not in ("history", "pose")},
            "pcb": str(pcb.relative_to(ROOT)),
        }
        render_rf(SDR, OUT / "png" / "sdr_before_rf.png", gs, "SDR-repeater original RF area")
        render_rf(pcb, OUT / "png" / "sdr_after_rf.png", gs, "SDR-repeater after search RF area")
        write_json(OUT / "step5_sdr.json", sdr_result)
        print("SDR hop", start_hop, "->", after_hop, "pass", sdr_result["not_worse"])
    else:
        print("STEP 5 LinHT FAIL; SDR skipped")
        render_rf(LINHT, OUT / "png" / "linht_before_rf.png", g, "LinHT original RF area")
    table["sdr"] = sdr_result
    write_json(OUT / "step5_linht.json", table)
    return table


def neighbour_centre_baseline() -> dict:
    print("STEP 6")
    man = json.loads((ROOT / "out" / "v24_netplace" / "board_manifest.json").read_text())
    graphs = load_graphs(man)
    linh_ids = {r["id"] for r in linh_excluded_records(man)}
    graphs = [g for g in graphs if g["_id"] not in linh_ids]
    _train, held, _groups, check = split_by_group(graphs)
    rng = random.Random(7)
    # Match eval_graphs: shuffle held graphs, then train_epoch hide protocol with seed 7.
    order = list(held)
    rng.shuffle(order)
    errs = []
    board_fracs = []
    n_hidden = 0
    n_boards = 0
    for graph in order:
        parts = list(graph["parts"])
        rng.shuffle(parts)
        refs = [p["reference"] for p in parts]
        if len(refs) < 3:
            continue
        frac = rng.uniform(0.1, 1.0)
        hidden = connected_group(graph, refs, rng, frac)
        by_ref = {p["reference"]: p for p in parts}
        hidden = {r for r in hidden if not by_ref[r].get("locked")}
        visible = {r: by_ref[r] for r in refs if r not in hidden}
        bbox = (graph.get("outline") or {}).get("bbox") or [0, 0, 1, 1]
        board_size = max(float(bbox[2]) - float(bbox[0]), float(bbox[3]) - float(bbox[1]), 1.0)
        n_boards += 1
        for ref in hidden:
            xs, ys = [], []
            for e in graph.get("edges") or []:
                other = e["b"] if e["a"] == ref else (e["a"] if e["b"] == ref else None)
                if other and other in visible:
                    xs.append(float(visible[other]["x_mm"]))
                    ys.append(float(visible[other]["y_mm"]))
            if xs:
                px, py = sum(xs) / len(xs), sum(ys) / len(ys)
            else:
                px = 0.5 * (float(bbox[0]) + float(bbox[2]))
                py = 0.5 * (float(bbox[1]) + float(bbox[3]))
            err = math.hypot(px - float(by_ref[ref]["x_mm"]), py - float(by_ref[ref]["y_mm"]))
            errs.append(err)
            board_fracs.append(err / board_size)
            n_hidden += 1
    mae = float(sum(errs) / len(errs)) if errs else None
    payload = {
        "held_files": len(held),
        "held_groups": check.get("n_held_groups"),
        "n_boards_scored": n_boards,
        "n_hidden_parts": n_hidden,
        "neighbour_centre_mae_mm": mae,
        "neighbour_centre_mae_share_of_board": float(sum(board_fracs) / len(board_fracs)) if board_fracs else None,
        "gnn_held_out_mae_mm": 47.72181836087404,
        "split_check": check,
        "note": "Hidden parts placed at the unweighted centre of visible connected parts. Same held-out split and seed-7 hide protocol as the GNN eval. No training.",
    }
    write_json(OUT / "step6_baseline.json", payload)
    print("baseline MAE", mae, "share", payload["neighbour_centre_mae_share_of_board"], "gnn 47.72")
    return payload


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = {
        "linht_src": sha256(LINHT_SRC),
        "sdr_src": sha256(SDR_SRC),
        "linht_copy": sha256(LINHT),
        "sdr_copy": sha256(SDR),
    }
    write_json(OUT / "source_hashes.json", hashes)
    print("hashes", hashes)
    s2 = step2()
    s3 = step3(s2)
    s4 = step4(s2)
    if not s4["pass"]:
        print("STEP 4 incomplete pass flags", s4["pass"])
        # Test C is logged even if hop is high; required tests A/B and step schedule must pass.
        raise SystemExit("STEP 4 failed")
    s5 = step5(s2)
    s6 = neighbour_centre_baseline()
    write_json(
        OUT / "run_summary.json",
        {"step2": {"pass": s2["pass"]}, "step3": {"pass": s3["pass"]}, "step4": {"pass": s4["pass"]}, "step5": {"pass": s5["pass"]}, "step6": s6},
    )
    print("done", "step5", s5["pass"])


if __name__ == "__main__":
    main()
