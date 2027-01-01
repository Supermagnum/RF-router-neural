#!/usr/bin/env python3
"""Clean invalid RF copper on placed SDR copies and route the RF chain nets."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pcbnew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_graph_v24 import build_graph  # noqa: E402
from legal_place_v24 import rf_hops  # noqa: E402
from render_v25 import moved_refs  # noqa: E402
from stackup_parse_v22 import parse_stackup  # noqa: E402

OUT = ROOT / "out" / "v25_route"
BOARDS = OUT / "boards"
ROUTE = OUT / "route"
ORIG = BOARDS / "sdr-repeater_orig.kicad_pcb"
KRT = ROOT / "tools" / "KiCadRoutingTools"
KRT_PY = ROOT / "tools" / "krt-venv" / "bin" / "python"
CONTACT_MM = 0.20
RF_WIDTH_MM = 1.2
PA_MATCH_WIDTH_MM = 0.72
RF_GAP_MM = 0.6
VIA_SIZE_MM = 0.6
VIA_DRILL_MM = 0.3
DEFAULT_WIDTH_MM = 0.2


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
        elif ORIG.with_suffix(suf).exists():
            shutil.copy2(ORIG.with_suffix(suf), dst.with_suffix(suf))


def mm(v) -> float:
    return float(pcbnew.ToMM(v))


def pad_centers(board) -> dict[str, list[tuple[float, float, str]]]:
    out = {}
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        recs = []
        for pad in fp.Pads():
            p = pad.GetPosition()
            recs.append((mm(p.x), mm(p.y), pad.GetNetname() or ""))
        out[ref] = recs
    return out


def dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def near_any(pt, pads, net=None, tol=CONTACT_MM) -> bool:
    for x, y, n in pads:
        if net is not None and n != net:
            continue
        if dist(pt, (x, y)) <= tol:
            return True
    return False


def rf_nets_of(pcb: Path) -> list[str]:
    graph = build_graph(pcb)
    hops = rf_hops(graph)
    nets = []
    seen = set()
    for _a, _b, net in hops:
        if net and net not in seen:
            seen.add(net)
            nets.append(net)
    parts = {p["reference"]: p for p in graph["parts"]}
    for rec in (graph.get("rf") or {}).get("shunts") or []:
        net = rec.get("net")
        if net and net not in seen:
            seen.add(net)
            nets.append(net)
        part = parts.get(rec.get("ref"))
        if not part:
            continue
        for pad in part.get("pads") or []:
            n = pad.get("net_name")
            if n and n not in seen and n.upper() not in {"GND", "GNDA"}:
                # keep shunt signal nets only
                if n == net:
                    continue
    return nets


def board_tracks(board) -> list:
    tracks = getattr(board, "_v25_tracks_keep", None)
    if tracks is None or not hasattr(tracks, "size"):
        tracks = board.Tracks()
        board._v25_tracks_keep = tracks
    return [tracks[i] for i in range(tracks.size())]


def via_key(track) -> tuple[int, int]:
    p = track.GetPosition()
    return (int(p.x), int(p.y))


def restore_via_nets(board, original) -> list[dict]:
    """Undo via-net theft caused by saving a board after footprints moved onto vias."""
    old = {}
    for track in board_tracks(original):
        if track.Type() == pcbnew.PCB_VIA_T:
            old[via_key(track)] = track.GetNet()
    restored = []
    for track in board_tracks(board):
        if track.Type() != pcbnew.PCB_VIA_T:
            continue
        src = old.get(via_key(track))
        if src is None:
            continue
        before = track.GetNetname() or ""
        after = src.GetNetname() or ""
        if before != after:
            track.SetNet(src)
            p = track.GetPosition()
            restored.append(
                {
                    "x_mm": mm(p.x),
                    "y_mm": mm(p.y),
                    "from_net": before,
                    "to_net": after,
                    "reason": "via net changed when a moved pad landed on the via",
                }
            )
    return restored


def pad_boxes(board) -> list[tuple[float, float, float, float, str, str]]:
    boxes = []
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        for pad in fp.Pads():
            box = pad.GetBoundingBox()
            boxes.append(
                (
                    mm(box.GetLeft()),
                    mm(box.GetTop()),
                    mm(box.GetRight()),
                    mm(box.GetBottom()),
                    pad.GetNetname() or "",
                    ref,
                )
            )
    return boxes


def via_hits_foreign_pad(x: float, y: float, net: str, boxes, via_r: float) -> str | None:
    for left, top, right, bottom, pad_net, ref in boxes:
        if pad_net == net:
            continue
        if (left - via_r) <= x <= (right + via_r) and (top - via_r) <= y <= (bottom + via_r):
            return ref
    return None


def _top_blocks(text: str, kind: str) -> list[tuple[int, int, str]]:
    token = f"\n\t({kind}\n"
    out = []
    start = 0
    while True:
        i = text.find(token, start)
        if i < 0:
            break
        j = i + 1
        depth = 0
        k = j
        while k < len(text):
            ch = text[k]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    k += 1
                    break
            k += 1
        out.append((j, k, text[j:k]))
        start = k
    return out


def _field_xy(block: str, key: str) -> tuple[float, float] | None:
    token = f"({key} "
    i = block.find(token)
    if i < 0:
        return None
    rest = block[i + len(token) :].split(")", 1)[0].split()
    return float(rest[0]), float(rest[1])


def _field_str(block: str, key: str) -> str:
    token = f'({key} "'
    i = block.find(token)
    if i < 0:
        return ""
    return block[i + len(token) :].split('"', 1)[0]


def _set_net(block: str, net: str) -> str:
    token = '(net "'
    i = block.find(token)
    if i < 0:
        return block
    j = block.find('"', i + len(token))
    return block[: i + len(token)] + net + block[j:]


def collect_board_geom(pcb: Path) -> dict:
    board = pcbnew.LoadBoard(str(pcb))
    pads = pad_centers(board)
    boxes = pad_boxes(board)
    return {"pads": pads, "boxes": boxes}


def remove_invalid_copper(placed: Path, original: Path, moved: list[str], rf_nets: set[str]) -> dict:
    old_geom = collect_board_geom(original)
    new_geom = collect_board_geom(placed)
    old_pads = old_geom["pads"]
    new_pads = new_geom["pads"]
    moved_set = set(moved)
    old_moved_pads = []
    new_moved_pads = []
    for ref in moved_set:
        old_moved_pads.extend([(x, y, n, ref) for x, y, n in old_pads.get(ref, [])])
        new_moved_pads.extend([(x, y, n, ref) for x, y, n in new_pads.get(ref, [])])

    orig_text = original.read_text(encoding="utf-8")
    text = placed.read_text(encoding="utf-8")
    orig_via_net = {}
    for _a, _b, block in _top_blocks(orig_text, "via"):
        uid = _field_str(block, "uuid")
        if uid:
            orig_via_net[uid] = _field_str(block, "net")

    restored_vias = []
    via_blocks = _top_blocks(text, "via")
    replacements = []
    for a, b, block in via_blocks:
        uid = _field_str(block, "uuid")
        want = orig_via_net.get(uid)
        have = _field_str(block, "net")
        if want and have != want:
            xy = _field_xy(block, "at") or (0.0, 0.0)
            restored_vias.append(
                {
                    "x_mm": xy[0],
                    "y_mm": xy[1],
                    "from_net": have,
                    "to_net": want,
                    "reason": "via net changed when a moved pad landed on the via",
                }
            )
            replacements.append((a, b, _set_net(block, want)))
    if replacements:
        parts = []
        last = 0
        for a, b, nb in replacements:
            parts.append(text[last:a])
            parts.append(nb)
            last = b
        parts.append(text[last:])
        text = "".join(parts)

    boxes = new_geom["boxes"]
    via_r = 0.5 * VIA_SIZE_MM
    removed_vias = []
    drop_spans = []
    for a, b, block in _top_blocks(text, "via"):
        xy = _field_xy(block, "at")
        if xy is None:
            continue
        net = _field_str(block, "net")
        hit_ref = via_hits_foreign_pad(xy[0], xy[1], net, boxes, via_r)
        hit_old = any(dist(xy, (x, y)) <= 0.6 and ref in moved_set for x, y, n, ref in old_moved_pads)
        hit_new = any(dist(xy, (x, y)) <= 0.6 for x, y, n, ref in new_moved_pads)
        if hit_ref or (hit_old and not hit_new):
            drop_spans.append((a, b))
            removed_vias.append(
                {
                    "net": net,
                    "x_mm": xy[0],
                    "y_mm": xy[1],
                    "reason": (
                        f"via copper hits pad on {hit_ref}"
                        if hit_ref
                        else "via sat on a moved pad old position and no longer meets the moved part"
                    ),
                }
            )

    removed_tracks = []
    kept_segments = []
    for a, b, block in _top_blocks(text, "segment"):
        net = _field_str(block, "net")
        s = _field_xy(block, "start")
        e = _field_xy(block, "end")
        if s is None or e is None:
            kept_segments.append((net, s, e, block, a, b))
            continue
        invalid = False
        reason = None
        for pt in (s, e):
            near_old = None
            for x, y, n, ref in old_moved_pads:
                if dist(pt, (x, y)) <= CONTACT_MM:
                    near_old = (ref, n)
                    break
            if near_old is None:
                continue
            near_new = any(dist(pt, (x, y)) <= CONTACT_MM for x, y, n, ref in new_moved_pads)
            if not near_new:
                invalid = True
                reason = f"ended on moved {near_old[0]} old pad"
                break
        if invalid:
            drop_spans.append((a, b))
            removed_tracks.append(
                {
                    "net": net,
                    "layer": _field_str(block, "layer"),
                    "x1_mm": s[0],
                    "y1_mm": s[1],
                    "x2_mm": e[0],
                    "y2_mm": e[1],
                    "reason": reason,
                }
            )
        else:
            kept_segments.append((net, s, e, block, a, b))

    pads_now = []
    for ref, recs in new_pads.items():
        for x, y, n in recs:
            pads_now.append((x, y, n, ref))
    dangling = []
    changed = True
    live = [(net, s, e, block, a, b) for net, s, e, block, a, b in kept_segments if s and e]
    while changed:
        changed = False
        for idx, (net, s, e, block, a, b) in enumerate(live):
            if net not in rf_nets:
                continue
            connected_ends = 0
            for pt in (s, e):
                if any(n == net and dist(pt, (x, y)) <= CONTACT_MM for x, y, n, _r in pads_now):
                    connected_ends += 1
                    continue
                hit = False
                for j, (onet, os_, oe, _ob, _oa, _obb) in enumerate(live):
                    if j == idx or onet != net or os_ is None:
                        continue
                    if dist(pt, os_) <= CONTACT_MM or dist(pt, oe) <= CONTACT_MM:
                        hit = True
                        break
                if hit:
                    connected_ends += 1
            if connected_ends == 0:
                dangling.append(
                    {
                        "net": net,
                        "layer": _field_str(block, "layer"),
                        "x1_mm": s[0],
                        "y1_mm": s[1],
                        "x2_mm": e[0],
                        "y2_mm": e[1],
                        "reason": "RF copper left floating after the moved pads detached",
                    }
                )
                drop_spans.append((a, b))
                live.pop(idx)
                changed = True
                break

    if drop_spans:
        drop_spans.sort()
        parts = []
        last = 0
        for a, b in drop_spans:
            cut_a = a - 1 if a > 0 and text[a - 1] == "\n" else a
            parts.append(text[last:cut_a])
            last = b
        parts.append(text[last:])
        text = "".join(parts)
    placed.write_text(text, encoding="utf-8")
    return {
        "moved": moved,
        "restored_vias": restored_vias,
        "removed_tracks": removed_tracks,
        "removed_vias": removed_vias,
        "removed_dangling": dangling,
        "n_restored_vias": len(restored_vias),
        "n_removed_tracks": len(removed_tracks) + len(dangling),
        "n_removed_vias": len(removed_vias),
    }



def route_rf(src: Path, dst: Path, nets: list[str], log: Path) -> dict:
    py = str(KRT_PY if KRT_PY.exists() else sys.executable)
    cmd = [
        py,
        str(KRT / "py_router" / "route.py"),
        str(src),
        str(dst),
        "--nets",
        *nets,
        "--track-width",
        str(DEFAULT_WIDTH_MM),
        "--class-track-widths",
        "--layers",
        "F.Cu",
        "--ordering",
        "mps",
        "--escalation",
        "board",
        "--fab-tier",
        "standard",
        "--no-fix-drc-settings",
    ]
    t0 = time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as lf:
        lf.write("CMD " + " ".join(cmd) + "\n")
        lf.flush()
        r = subprocess.run(cmd, cwd=str(KRT), stdout=lf, stderr=subprocess.STDOUT, text=True)
    return {"ok": r.returncode == 0 and dst.exists(), "rc": r.returncode, "elapsed_s": time.time() - t0, "log": str(log)}


def add_gnd_vias(pcb: Path, rf_nets: set[str], shunt_refs: list[str]) -> dict:
    board = pcbnew.LoadBoard(str(pcb))
    gnd = board.FindNet("GND")
    if gnd is None:
        for i in range(board.GetNetCount()):
            net = board.FindNet(i)
            if net and (net.GetNetname() or "").upper() in {"GND", "GNDA"}:
                gnd = net
                break
    if gnd is None:
        return {"added": 0, "reason": "no GND net"}
    existing = []
    for track in board_tracks(board):
        if track.Type() == pcbnew.PCB_VIA_T and (track.GetNetname() or "").upper() in {"GND", "GNDA"}:
            p = track.GetPosition()
            existing.append((mm(p.x), mm(p.y)))
    added = []

    boxes = pad_boxes(board)
    via_r = 0.5 * VIA_SIZE_MM

    def try_add(x, y, why):
        if any(dist((x, y), p) < 0.7 for p in existing):
            return
        if via_hits_foreign_pad(x, y, "GND", boxes, via_r + 0.15):
            return
        # keep vias off RF copper
        for track in board_tracks(board):
            if track.Type() == pcbnew.PCB_VIA_T:
                continue
            if (track.GetNetname() or "") not in rf_nets:
                continue
            s = track.GetStart()
            e = track.GetEnd()
            # distance to segment
            ax, ay, bx, by = mm(s.x), mm(s.y), mm(e.x), mm(e.y)
            vx, vy = bx - ax, by - ay
            L2 = vx * vx + vy * vy
            t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / L2))
            d = math.hypot(x - (ax + t * vx), y - (ay + t * vy))
            if d < 0.5 * RF_WIDTH_MM + 0.15:
                return
        via = pcbnew.PCB_VIA(board)
        via.SetPosition(pcbnew.VECTOR2I(int(pcbnew.FromMM(x)), int(pcbnew.FromMM(y))))
        via.SetWidth(int(pcbnew.FromMM(VIA_SIZE_MM)))
        via.SetDrill(int(pcbnew.FromMM(VIA_DRILL_MM)))
        via.SetNet(gnd)
        via.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
        board.Add(via)
        existing.append((x, y))
        added.append({"x_mm": x, "y_mm": y, "why": why})

    offset = 0.5 * RF_WIDTH_MM + RF_GAP_MM + 0.5 * VIA_SIZE_MM
    for track in board_tracks(board):
        if track.Type() == pcbnew.PCB_VIA_T:
            continue
        if (track.GetNetname() or "") not in rf_nets:
            continue
        if track.GetLayerName() != "F.Cu":
            continue
        s = track.GetStart()
        e = track.GetEnd()
        ax, ay, bx, by = mm(s.x), mm(s.y), mm(e.x), mm(e.y)
        length = math.hypot(bx - ax, by - ay)
        if length < 1.0:
            continue
        ux, uy = (bx - ax) / length, (by - ay) / length
        px, py = -uy, ux
        n = max(1, int(length / 4.0))
        for i in range(n):
            t = (i + 0.5) / n
            cx, cy = ax + t * (bx - ax), ay + t * (by - ay)
            try_add(cx + px * offset, cy + py * offset, "beside_rf_trace")
            try_add(cx - px * offset, cy - py * offset, "beside_rf_trace")

    for fp in board.GetFootprints():
        if fp.GetReference() not in set(shunt_refs):
            continue
        p = fp.GetPosition()
        x, y = mm(p.x), mm(p.y)
        try_add(x + 1.2, y, "shunt")
        try_add(x - 1.2, y, "shunt")
        try_add(x, y + 1.2, "shunt")
        try_add(x, y - 1.2, "shunt")

    filler = pcbnew.ZONE_FILLER(board)
    filler.Fill(board.Zones())
    pcbnew.SaveBoard(str(pcb), board)
    return {"added": len(added), "vias": added[:80], "n_vias": len(added)}


def run_drc(pcb: Path) -> dict:
    report = pcb.with_suffix(".drc.json")
    r = subprocess.run(
        ["kicad-cli", "pcb", "drc", "--format", "json", "--severity-all", "--output", str(report), str(pcb)],
        capture_output=True,
        text=True,
    )
    data = json.loads(report.read_text()) if report.exists() else {}
    viol = data.get("violations") or []
    types = {}
    for v in viol:
        types[v.get("type")] = types.get(v.get("type"), 0) + 1
    unconn = data.get("unconnected_items") or []
    return {
        "returncode": r.returncode,
        "n_violations": len(viol),
        "types": types,
        "n_shorts": types.get("shorting_items", 0),
        "n_courtyard": types.get("courtyards_overlap", 0),
        "unconnected": unconn,
        "n_unconnected": len(unconn),
        "report": str(report),
    }


def _norm_net(name: str) -> str:
    return (name or "").replace("/", "{slash}")


def unconnected_nets(item: dict) -> set[str]:
    names = set()
    for rec in item.get("items") or []:
        desc = rec.get("description") or ""
        if "[" in desc and "]" in desc:
            names.add(_norm_net(desc.split("[", 1)[1].split("]", 1)[0]))
    return names


def rf_unconnected(drc: dict, rf_nets: set[str]) -> list:
    wanted = {_norm_net(n) for n in rf_nets}
    out = []
    for item in drc.get("unconnected") or []:
        if unconnected_nets(item) & wanted:
            out.append(item)
    return out


def non_rf_unconnected(drc: dict, rf_nets: set[str]) -> list:
    wanted = {_norm_net(n) for n in rf_nets}
    out = []
    for item in drc.get("unconnected") or []:
        if not (unconnected_nets(item) & wanted):
            out.append(item)
    return out


def locked_unchanged(orig: Path, placed: Path, locks: list[str]) -> list[str]:
    a = pcbnew.LoadBoard(str(orig))
    b = pcbnew.LoadBoard(str(placed))
    moved = []
    for ref in locks:
        fa = a.FindFootprintByReference(ref)
        fb = b.FindFootprintByReference(ref)
        if fa is None or fb is None:
            continue
        pa, pb = fa.GetPosition(), fb.GetPosition()
        if abs(pa.x - pb.x) > 1000 or abs(pa.y - pb.y) > 1000:
            moved.append(ref)
        if abs(fa.GetOrientationDegrees() - fb.GetOrientationDegrees()) > 0.05:
            moved.append(ref)
    return sorted(set(moved))


def process_one(name: str, src: Path, orig_drc: dict, rf_nets: list[str], shunts: list[str], locks: list[str]) -> dict:
    work = ROUTE / name
    work.mkdir(parents=True, exist_ok=True)
    placed = work / f"{name}_placed.kicad_pcb"
    copy_board(src, placed)
    moved = moved_refs(ORIG, src) if src.resolve() != ORIG.resolve() else []
    cleanup = remove_invalid_copper(placed, ORIG, moved, set(rf_nets))
    cleaned = work / f"{name}_cleaned.kicad_pcb"
    copy_board(placed, cleaned)
    routed = work / f"{name}_routed.kicad_pcb"
    route = route_rf(cleaned, routed, rf_nets, work / "route_log.txt")
    vias = {"added": 0}
    if route["ok"]:
        copy_board(routed, work / f"{name}_final.kicad_pcb")
        final = work / f"{name}_final.kicad_pcb"
        vias = add_gnd_vias(final, set(rf_nets), shunts)
    else:
        final = routed if routed.exists() else cleaned
    drc = run_drc(final) if final.exists() else {"n_shorts": 999, "types": {}, "unconnected": [], "n_unconnected": 0}
    rf_open = rf_unconnected(drc, set(rf_nets))
    new_types = {}
    for k, v in (drc.get("types") or {}).items():
        base = (orig_drc.get("types") or {}).get(k, 0)
        if v > base:
            new_types[k] = {"now": v, "original": base}
    locked_moved = locked_unchanged(ORIG, final, locks) if final.exists() else locks
    passed = (
        route["ok"]
        and not rf_open
        and drc.get("n_shorts", 1) <= orig_drc.get("n_shorts", 0)
        and not locked_moved
        and "shorting_items" not in new_types
        and drc.get("n_courtyard", 99) <= orig_drc.get("n_courtyard", 0) + 0
    )
    # Courtyard count must not grow. Other new DRC types fail the layout.
    hard_new = {k: v for k, v in new_types.items() if k not in {"silk_overlap", "silk_over_copper", "silk_edge_clearance", "lib_footprint_issues"}}
    if hard_new:
        passed = False
    rec = {
        "name": name,
        "src": str(src),
        "final": str(final),
        "moved": moved,
        "cleanup": cleanup,
        "route": route,
        "gnd_vias": {"added": vias.get("added"), "n_vias": vias.get("n_vias", vias.get("added"))},
        "drc": {k: drc[k] for k in drc if k != "unconnected"},
        "rf_unconnected": rf_open,
        "non_rf_unconnected_n": len(non_rf_unconnected(drc, set(rf_nets))),
        "new_drc_types": new_types,
        "hard_new_drc": hard_new,
        "locked_moved": locked_moved,
        "pass": passed,
    }
    write_json(work / "result.json", rec)
    print(name, "pass", passed, "route", route.get("ok"), "rf_open", len(rf_open), "shorts", drc.get("n_shorts"), "elapsed", round(route.get("elapsed_s") or 0, 1))
    return rec


def main() -> None:
    ROUTE.mkdir(parents=True, exist_ok=True)
    graph = build_graph(ORIG)
    rf_nets = rf_nets_of(ORIG)
    shunts = list((graph.get("rf") or {}).get("shunt_refs") or [])
    locks = [p["reference"] for p in graph["parts"] if p.get("locked")]
    stack = parse_stackup(ORIG)
    orig_drc = run_drc(ORIG)
    meta = {
        "stackup": stack,
        "rf_width_mm": RF_WIDTH_MM,
        "pa_match_width_mm": PA_MATCH_WIDTH_MM,
        "ground_gap_mm": RF_GAP_MM,
        "width_source": "board net classes and .kicad_dru: RF_50/RF_145M/RF_435M/RF_50_LONG 1.20 mm outside U* courtyards; PA_MATCH 0.72 mm; neck-down only inside U* courtyards. Design note: h_eff 0.635 mm with In1 cleared under RF_50_LONG.",
        "route_flags": [
            "--class-track-widths",
            "--layers F.Cu",
            "--escalation board",
            "--fab-tier standard",
            "--no-fix-drc-settings",
        ],
        "rf_nets": rf_nets,
        "original_drc": {k: orig_drc[k] for k in orig_drc if k != "unconnected"},
        "original_unconnected_n": orig_drc["n_unconnected"],
    }
    write_json(ROUTE / "setup.json", meta)
    print("RF nets", len(rf_nets), rf_nets)
    print("original shorts", orig_drc["n_shorts"], "courtyard", orig_drc["n_courtyard"], "unconn", orig_drc["n_unconnected"])

    jobs = [("baseline", ORIG)]
    for i in range(1, 6):
        jobs.append((f"layout{i}", BOARDS / f"sdr-repeater_layout{i}.kicad_pcb"))

    # Time the first layout route before committing to all six.
    t0 = time.time()
    first = process_one(jobs[1][0], jobs[1][1], orig_drc, rf_nets, shunts, locks)
    one = time.time() - t0
    estimate = one * len(jobs)
    print("one layout seconds", round(one, 1), "estimate six", round(estimate, 1))
    if estimate > 7200:
        write_json(ROUTE / "aborted.json", {"estimate_s": estimate, "first": first})
        raise SystemExit(f"routing estimate {estimate:.0f}s exceeds 2 hours")

    rows = [first]
    rows.append(process_one(jobs[0][0], jobs[0][1], orig_drc, rf_nets, shunts, locks))
    for name, src in jobs[2:]:
        rows.append(process_one(name, src, orig_drc, rf_nets, shunts, locks))
    write_json(ROUTE / "routing_table.json", {"setup": meta, "rows": rows, "estimate_s": estimate})


if __name__ == "__main__":
    main()
