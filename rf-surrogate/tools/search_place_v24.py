#!/usr/bin/env python3
"""Chain-aware legal placement search for v24 RF parts."""

from __future__ import annotations

import math
import random
import time
from typing import Any

from shapely.geometry import Point

from kicad_pcb_parse import rotate_local
from legal_place_v24 import PlaceState, pad_xy, world_pads


HOP_W = 10.0
MAX_HOP_W = 2.0
SHUNT_W = 3.0
CROSS_W = 2.0


def rf_movable_refs(graph: dict) -> list[str]:
    rf = set((graph.get("rf") or {}).get("rf_refs") or [])
    rf.update((graph.get("rf") or {}).get("shunt_refs") or [])
    out = []
    for part in graph["parts"]:
        ref = part["reference"]
        if ref in rf and not part.get("locked"):
            out.append(ref)
    return out


def hop_distances(state: PlaceState, hops: list[tuple[str, str, str]]) -> list[float]:
    out = []
    for a, b, _net in hops:
        ax, ay = pad_xy(state, a)
        bx, by = pad_xy(state, b)
        out.append(math.hypot(ax - bx, ay - by))
    return out


def mean_hop(state: PlaceState, hops: list[tuple[str, str, str]]) -> float:
    ds = hop_distances(state, hops)
    return float(sum(ds) / len(ds)) if ds else 0.0


def _shunt_targets(graph: dict) -> list[tuple[str, str, str]]:
    """Return (shunt_pad, node_pad, net) pairs."""
    parts = {p["reference"]: p for p in graph["parts"]}
    pairs = []
    seen = set()
    for rec in (graph.get("rf") or {}).get("shunts") or []:
        ref = rec["ref"]
        net = rec["net"]
        node = rec["node"]
        part = parts.get(ref)
        if not part:
            continue
        shunt_pad = None
        for pad in part.get("pads") or []:
            if pad.get("net_name") == net:
                shunt_pad = f"{ref}.{pad.get('number')}"
                break
        if not shunt_pad:
            continue
        key = (shunt_pad, node, net)
        if key in seen:
            continue
        seen.add(key)
        pairs.append(key)
    return pairs


def _orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _cross(a, b, c, d) -> bool:
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    return (o1 * o2 < 0) and (o3 * o4 < 0)


def cost_terms(
    state: PlaceState,
    hops: list[tuple[str, str, str]],
    overlap_penalty: float = 0.0,
) -> dict[str, float]:
    ds = hop_distances(state, hops)
    hop_sum = float(sum(ds))
    max_hop = float(max(ds) if ds else 0.0)
    shunt_sum = 0.0
    graph = state.graph
    for shunt_pad, node_pad, _net in _shunt_targets(graph):
        sref = shunt_pad.split(".", 1)[0]
        nref = node_pad.split(".", 1)[0]
        if sref not in state.pose or nref not in state.pose:
            continue
        if sref in state.movable and sref not in state.active:
            continue
        sx, sy = pad_xy(state, shunt_pad)
        nx, ny = pad_xy(state, node_pad)
        shunt_sum += math.hypot(sx - nx, sy - ny)
    segs = []
    for a, b, net in hops:
        segs.append((pad_xy(state, a), pad_xy(state, b), net))
    crossings = 0
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            if segs[i][2] == segs[j][2]:
                continue
            if _cross(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                crossings += 1
    overlap = 0.0
    if overlap_penalty > 0:
        for ref in state.movable:
            if ref in state.active:
                overlap += state.overlap_area(ref)
    terms = {
        "hop_sum_mm": hop_sum,
        "max_hop_mm": max_hop,
        "shunt_sum_mm": shunt_sum,
        "crossings": float(crossings),
        "overlap_area_mm2": overlap,
        "w_hop": HOP_W * hop_sum,
        "w_max_hop": MAX_HOP_W * max_hop,
        "w_shunt": SHUNT_W * shunt_sum,
        "w_cross": CROSS_W * crossings,
        "w_overlap": overlap_penalty * overlap,
    }
    terms["cost"] = (
        terms["w_hop"] + terms["w_max_hop"] + terms["w_shunt"] + terms["w_cross"] + terms["w_overlap"]
    )
    return terms


def cost_of_search(
    state: PlaceState,
    hops: list[tuple[str, str, str]],
    overlap_penalty: float = 0.0,
) -> float:
    return float(cost_terms(state, hops, overlap_penalty)["cost"])


def connected_pad_targets(state: PlaceState, ref: str, hops: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    """Return (own_pad, other_pad) for hops that touch ref and a placed part."""
    out = []
    for a, b, _net in hops:
        ra, rb = a.split(".", 1)[0], b.split(".", 1)[0]
        if ra == ref and (rb in state.active or rb not in state.movable):
            out.append((a, b))
        elif rb == ref and (ra in state.active or ra not in state.movable):
            out.append((b, a))
    return out


def _pad_local(part: dict, pad_key: str) -> tuple[float, float] | None:
    num = pad_key.split(".", 1)[1]
    for pad in part.get("pads") or []:
        if str(pad.get("number")) == str(num):
            return float(pad["lx_mm"]), float(pad["ly_mm"])
    return None


def place_pad_near(
    state: PlaceState,
    ref: str,
    own_pad: str,
    target_xy: tuple[float, float],
    rot: float,
) -> None:
    part = state.parts[ref]
    local = _pad_local(part, own_pad)
    if local is None:
        state.set_pose(ref, target_xy[0], target_xy[1], rot)
        return
    rx, ry = rotate_local(local[0], local[1], rot)
    state.set_pose(ref, target_xy[0] - rx, target_xy[1] - ry, rot)


def nearest_legal_pose(
    state: PlaceState,
    ref: str,
    own_pad: str | None,
    target_xy: tuple[float, float],
    rng: random.Random,
    allow_overlap: bool = False,
) -> bool:
    bbox = state.outline.bounds
    rots = [0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0]
    orig_rot = state.pose[ref][2]
    if orig_rot not in rots:
        rots = [orig_rot] + rots
    radii = [0.0, 0.6, 1.2, 2.0, 3.2, 5.0, 8.0, 12.0]
    angles = [i * math.pi / 6.0 for i in range(12)]
    best = None
    best_score = 1e18
    for rot in rots:
        for rad in radii:
            for ang in angles if rad > 0 else [0.0]:
                tx = target_xy[0] + rad * math.cos(ang)
                ty = target_xy[1] + rad * math.sin(ang)
                if own_pad:
                    place_pad_near(state, ref, own_pad, (tx, ty), rot)
                else:
                    state.set_pose(ref, tx, ty, rot)
                x, y, r = state.pose[ref]
                if not (bbox[0] - 1 <= x <= bbox[2] + 1 and bbox[1] - 1 <= y <= bbox[3] + 1):
                    continue
                legal = state.legal_ref(ref)
                if not legal and not allow_overlap:
                    continue
                if not legal and allow_overlap:
                    # Still require pads inside the outline.
                    part = state.parts[ref]
                    pads_ok = True
                    for px, py, _pad in world_pads(part, x, y, r):
                        if not state.outline.contains(Point(px, py)):
                            pads_ok = False
                            break
                    if not pads_ok:
                        continue
                score = rad + (0.0 if legal else 20.0 + state.overlap_area(ref))
                if score < best_score:
                    best_score = score
                    best = (x, y, r, legal)
                    if legal and rad <= 0.6:
                        state.set_pose(ref, x, y, r)
                        return True
    if best is None:
        return False
    state.set_pose(ref, best[0], best[1], best[2])
    return bool(best[3] or allow_overlap)


def place_best_connected(
    state: PlaceState,
    ref: str,
    targets: list[tuple[str, str]],
    rng: random.Random,
    allow_overlap: bool = False,
) -> bool:
    """Place ref so its connected pads sit next to already placed pads."""
    if not targets:
        return False
    own_pad, other_pad = targets[0]
    tx, ty = pad_xy(state, other_pad)
    bbox = state.outline.bounds
    rots = [0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0]
    radii = [0.15, 0.4, 0.8, 1.3, 2.0, 3.0, 4.5, 7.0, 10.0]
    angles = [i * math.pi / 6.0 for i in range(12)]
    best = None
    best_score = 1e18
    for rot in rots:
        for rad in radii:
            for ang in angles:
                gx = tx + rad * math.cos(ang)
                gy = ty + rad * math.sin(ang)
                place_pad_near(state, ref, own_pad, (gx, gy), rot)
                x, y, r = state.pose[ref]
                if not (bbox[0] - 1 <= x <= bbox[2] + 1 and bbox[1] - 1 <= y <= bbox[3] + 1):
                    continue
                legal = state.legal_ref(ref)
                if not legal and not allow_overlap:
                    continue
                hop = 0.0
                for op, tp in targets:
                    ax, ay = pad_xy(state, op)
                    bx, by = pad_xy(state, tp)
                    hop += math.hypot(ax - bx, ay - by)
                score = hop + (0.0 if legal else 25.0 + state.overlap_area(ref))
                if score < best_score:
                    best_score = score
                    best = (x, y, r, legal)
                    if legal and hop <= 0.6 * len(targets):
                        state.set_pose(ref, x, y, r)
                        return True
    if best is None:
        return nearest_legal_pose(state, ref, own_pad, (tx, ty), rng, allow_overlap=allow_overlap)
    state.set_pose(ref, best[0], best[1], best[2])
    return bool(best[3] or allow_overlap)


def chain_built_start(
    state: PlaceState,
    hops: list[tuple[str, str, str]],
    rng: random.Random,
) -> dict[str, Any]:
    graph = state.graph
    chain = list((graph.get("rf") or {}).get("order") or [])
    shunts = list((graph.get("rf") or {}).get("shunt_refs") or [])
    movable = set(state.movable)
    state.active = set(state.parts) - movable
    placed = []
    failed = []
    # Place chain parts from locked starts outward.
    pending = [r for r in chain if r in movable]
    guard = 0
    while pending and guard < 400:
        guard += 1
        progress = False
        for ref in list(pending):
            targets = connected_pad_targets(state, ref, hops)
            if not targets:
                continue
            ok = place_best_connected(state, ref, targets, rng, allow_overlap=False)
            if not ok:
                ok = place_best_connected(state, ref, targets, rng, allow_overlap=True)
            if ok:
                state.active.add(ref)
                placed.append(ref)
                pending.remove(ref)
                progress = True
        if not progress:
            break
    # Remaining chain parts with no placed neighbour yet: park near board RF start.
    bbox = state.outline.bounds
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    for ref in pending:
        nearest_legal_pose(state, ref, None, (cx, cy), rng, allow_overlap=True)
        state.active.add(ref)
        failed.append(ref)
    # Shunts next to their chain node.
    shunt_recs = (graph.get("rf") or {}).get("shunts") or []
    node_of = {}
    for rec in shunt_recs:
        node_of.setdefault(rec["ref"], rec["node"])
    for ref in shunts:
        if ref not in movable:
            continue
        node = node_of.get(ref)
        own_pad = None
        part = state.parts[ref]
        target = (cx, cy)
        if node and node.split(".", 1)[0] in state.pose:
            target = pad_xy(state, node)
            net = None
            for rec in shunt_recs:
                if rec["ref"] == ref:
                    net = rec["net"]
                    break
            if net:
                for pad in part.get("pads") or []:
                    if pad.get("net_name") == net:
                        own_pad = f"{ref}.{pad.get('number')}"
                        break
        ok = nearest_legal_pose(state, ref, own_pad, target, rng, allow_overlap=False)
        if not ok:
            ok = nearest_legal_pose(state, ref, own_pad, target, rng, allow_overlap=True)
        if not ok:
            failed.append(ref)
        state.active.add(ref)
        placed.append(ref)
    # Any leftover movable RF part.
    for ref in state.movable:
        if ref not in state.active:
            nearest_legal_pose(state, ref, None, (cx, cy), rng, allow_overlap=True)
            state.active.add(ref)
            failed.append(ref)
    if hasattr(state, "refresh_illegal"):
        state.refresh_illegal()
    return {"placed": placed, "failed": failed, "legal": state.all_movable_legal()}


def refine_connected(state: PlaceState, hops: list[tuple[str, str, str]], rng: random.Random, rounds: int = 3) -> None:
    """Greedy legal tighten: move each part next to its connected pads."""
    movable = list(state.movable)
    for _ in range(rounds):
        rng.shuffle(movable)
        for ref in movable:
            targets = connected_pad_targets(state, ref, hops)
            if not targets:
                continue
            old = state.pose[ref]
            old_cost = cost_of_search(state, hops)
            place_best_connected(state, ref, targets, rng, allow_overlap=False)
            if (not state.legal_ref(ref)) or cost_of_search(state, hops) > old_cost + 1e-9:
                state.set_pose(ref, *old)


def _group_refs(graph: dict, ref: str, movable: set[str]) -> list[str]:
    group = {ref}
    hops = (graph.get("rf") or {}).get("hops") or []
    for rec in hops:
        a, b = str(rec[0]).split(".", 1)[0], str(rec[1]).split(".", 1)[0]
        if a == ref and b in movable:
            group.add(b)
        if b == ref and a in movable:
            group.add(a)
    return list(group)


def search_anneal(
    state: PlaceState,
    hops: list[tuple[str, str, str]],
    rng: random.Random,
    seconds: float,
    log_every: int = 200,
) -> dict[str, Any]:
    movable = list(state.movable)
    bbox = state.outline.bounds
    diag = math.hypot(bbox[2] - bbox[0], bbox[3] - bbox[1])
    t_end = time.time() + seconds
    t0_wall = time.time()
    # Temperature from sampled cost changes on the current placement.
    deltas = []
    base = cost_of_search(state, hops)
    for _ in range(80):
        if not movable:
            break
        ref = rng.choice(movable)
        old = state.pose[ref]
        state.set_pose(ref, old[0] + rng.uniform(-2.0, 2.0), old[1] + rng.uniform(-2.0, 2.0), old[2])
        if state.legal_ref(ref):
            deltas.append(abs(cost_of_search(state, hops) - base))
        state.set_pose(ref, *old)
    pos = [d for d in deltas if d > 1e-6]
    t_start = max(1.0, (sorted(pos)[len(pos) // 2] if pos else 8.0) * 1.5)
    t_end_temp = max(0.05, t_start * 0.02)
    step_start = max(2.0, 0.22 * diag)
    step_end = 0.25
    cur = base
    start_cost = base
    start_legal = state.all_movable_legal()
    best_legal_cost = cur if start_legal else 1e18
    best_legal_pose = state.copy_pose() if start_legal else None
    best_any_cost = cur
    best_any_pose = state.copy_pose()
    n_try = 0
    n_acc = 0
    reasons = {
        "illegal": 0,
        "reject_sa": 0,
        "accept": 0,
        "better": 0,
    }
    history = []
    step_hist = []
    temp_hist = []
    movable_set = set(movable)
    while time.time() < t_end and movable:
        n_try += 1
        frac = max(0.0, (t_end - time.time()) / max(seconds, 1e-6))
        temp = t_end_temp + (t_start - t_end_temp) * frac
        step = step_end + (step_start - step_end) * frac
        overlap_penalty = 0.0
        if not state.all_movable_legal():
            overlap_penalty = 8.0 + 80.0 * (1.0 - frac)
        snapshot = state.copy_pose()
        move = rng.random()
        ref = rng.choice(movable)
        moved = [ref]
        kind = "translate"
        if move < 0.28:
            kind = "translate"
            old = state.pose[ref]
            x = min(max(old[0] + rng.uniform(-step, step), bbox[0] + 0.3), bbox[2] - 0.3)
            y = min(max(old[1] + rng.uniform(-step, step), bbox[1] + 0.3), bbox[3] - 0.3)
            state.set_pose(ref, x, y, old[2])
        elif move < 0.46:
            kind = "next_to_pad"
            targets = connected_pad_targets(state, ref, hops)
            if not targets:
                reasons["illegal"] += 1
                state.pose = snapshot
                continue
            own_pad, other_pad = rng.choice(targets)
            tx, ty = pad_xy(state, other_pad)
            rot = state.pose[ref][2]
            jitter = rng.uniform(0.0, max(0.3, 0.35 * step))
            ang = rng.uniform(0.0, 2 * math.pi)
            place_pad_near(state, ref, own_pad, (tx + jitter * math.cos(ang), ty + jitter * math.sin(ang)), rot)
        elif move < 0.62:
            kind = "rotate_face"
            targets = connected_pad_targets(state, ref, hops)
            old = state.pose[ref]
            best_rot = old[2]
            best_d = 1e18
            for rot in (0.0, 90.0, 180.0, 270.0, 45.0, 135.0, 225.0, 315.0):
                state.set_pose(ref, old[0], old[1], rot)
                d = 0.0
                for own_pad, other_pad in targets or []:
                    ax, ay = pad_xy(state, own_pad)
                    bx, by = pad_xy(state, other_pad)
                    d += math.hypot(ax - bx, ay - by)
                if d < best_d:
                    best_d = d
                    best_rot = rot
            state.set_pose(ref, old[0], old[1], best_rot)
        elif move < 0.78:
            kind = "swap"
            other = rng.choice(movable)
            if other == ref:
                state.pose = snapshot
                continue
            a = state.pose[ref]
            b = state.pose[other]
            state.set_pose(ref, b[0], b[1], a[2])
            state.set_pose(other, a[0], a[1], b[2])
            moved = [ref, other]
        elif move < 0.90:
            kind = "group"
            group = _group_refs(state.graph, ref, movable_set)
            dx = rng.uniform(-step, step)
            dy = rng.uniform(-step, step)
            for gref in group:
                x, y, rot = state.pose[gref]
                state.set_pose(gref, x + dx, y + dy, rot)
            moved = list(group)
        else:
            kind = "rotate"
            old = state.pose[ref]
            rot = (old[2] + rng.choice([-90.0, 90.0, 180.0, 45.0, -45.0])) % 360.0
            state.set_pose(ref, old[0], old[1], rot)
        legal_now = all(state.legal_ref(r) for r in moved)
        if not legal_now and overlap_penalty <= 0:
            reasons["illegal"] += 1
            state.pose = snapshot
            continue
        new = cost_of_search(state, hops, overlap_penalty)
        state_pose_new = state.copy_pose()
        state.pose = snapshot
        cur_pen = cost_of_search(state, hops, overlap_penalty)
        state.pose = state_pose_new
        accept = new <= cur_pen or rng.random() < math.exp((cur_pen - new) / max(temp, 1e-6))
        if accept:
            n_acc += 1
            reasons["accept"] += 1
            if new < cur_pen:
                reasons["better"] += 1
            cur = cost_of_search(state, hops, 0.0)
            if new < best_any_cost:
                best_any_cost = new
                best_any_pose = state.copy_pose()
            if state.all_movable_legal():
                legal_cost = cost_of_search(state, hops, 0.0)
                if legal_cost < best_legal_cost:
                    best_legal_cost = legal_cost
                    best_legal_pose = state.copy_pose()
        else:
            reasons["reject_sa"] += 1
            state.pose = snapshot
        if n_try % log_every == 0 or n_try == 1:
            history.append(
                {
                    "try": n_try,
                    "cost": cost_of_search(state, hops, 0.0),
                    "best_legal": None if best_legal_pose is None else best_legal_cost,
                    "temp": temp,
                    "step": step,
                    "legal": state.all_movable_legal(),
                }
            )
            step_hist.append(step)
            temp_hist.append(temp)
    # Always return the best legal placement seen.
    # A chain-built placement is also a legal candidate when annealing is stuck.
    saved = state.copy_pose()
    chain_built_start(state, hops, rng)
    if state.all_movable_legal():
        chain_cost = cost_of_search(state, hops, 0.0)
        if chain_cost < best_legal_cost:
            best_legal_cost = chain_cost
            best_legal_pose = state.copy_pose()
    if best_legal_pose is not None:
        state.pose = best_legal_pose
    else:
        state.pose = saved if start_legal else best_any_pose
    elapsed = max(1e-6, time.time() - t0_wall)
    return {
        "cost": cost_of_search(state, hops, 0.0),
        "start_cost": start_cost,
        "best_legal_cost": None if best_legal_pose is None else best_legal_cost,
        "accepted": n_acc,
        "tries": n_try,
        "moves_per_s": n_try / elapsed,
        "reasons": reasons,
        "history": history,
        "t_start": t_start,
        "t_end": t_end_temp,
        "step_start": step_start,
        "step_end": step_end,
        "step_min_seen": min(step_hist) if step_hist else step_end,
        "step_max_seen": max(step_hist) if step_hist else step_start,
        "legal": state.all_movable_legal(),
        "elapsed_s": elapsed,
        "pose": state.copy_pose(),
        "start_legal": start_legal,
    }
