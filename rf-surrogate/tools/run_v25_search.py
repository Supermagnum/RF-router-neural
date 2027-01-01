#!/usr/bin/env python3
"""v25 placement search: profile, speed, agreement, LinHT seeds, SDR layouts."""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pcbnew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_graph_v24 import build_graph  # noqa: E402
from compare_linht_v24 import RX_ORDER  # noqa: E402
from fast_place_v25 import (  # noqa: E402
    FastCost,
    FastPlaceState,
    apply_poses as apply_fast_poses,
    mean_hop_fast,
    pose_map as fast_pose_map,
    search_anneal_fast,
)
from legal_place_v24 import PlaceState, random_legal_start, rf_hops  # noqa: E402
from render_v25 import (  # noqa: E402
    LINHT_RX,
    LINHT_SHARED,
    LINHT_TX,
    SDR_RX,
    SDR_SHARED,
    SDR_TX,
    render_area,
    unique_hops,
)
from run_v24_search_fix import (  # noqa: E402
    apply_poses as apply_pcb_poses,
    evaluate_linht,
    pads_outside_and_cutouts,
    poses_from_pcb,
    run_drc,
    legalize_refs,
)
from search_place_v24 import chain_built_start, refine_connected, rf_movable_refs  # noqa: E402

OUT = ROOT / "out" / "v25_route"
BOARDS = OUT / "boards"
SEARCH = OUT / "search"
IMG = OUT / "images"
LINHT_SRC = BOARDS / "linht-hw_orig.kicad_pcb"
SDR_SRC = BOARDS / "sdr-repeater_orig.kicad_pcb"
SDR_V24 = BOARDS / "sdr-repeater_v24.kicad_pcb"
LOCKS_LINHT = ["J1", "J4"]
SEEDS = [11, 22, 33, 44, 55]
SDR_SEEDS = [11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133]
SDR_EXISTING = {
    frozenset(("R45", "C73")),
    frozenset(("C75", "C16")),
    frozenset(("C75", "C77")),
    frozenset(("R49", "C76")),
    frozenset(("C72", "C74")),
    frozenset(("C16", "C76")),
    frozenset(("C76", "C77")),
    frozenset(("C74", "C73")),
}
LINHT_SEARCH_S = 22.0
SDR_SEARCH_S = 16.0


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


def _sexpr_block_end(text: str, start: int) -> int:
    """Return the index just after the sexp that starts at start. Quotes are skipped."""
    depth = 0
    i = start
    in_str = False
    while i < len(text):
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < len(text):
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def _via_net_token(block: str) -> str:
    for line in block.splitlines():
        s = line.strip()
        if s.startswith("(net "):
            return s[5:-1].strip() if s.endswith(")") else s[5:].strip()
    return ""


def _via_uuid(block: str) -> str:
    for line in block.splitlines():
        s = line.strip()
        if s.startswith("(uuid "):
            return s[6:-1].strip().strip('"') if s.endswith(")") else s[6:].strip().strip('"')
    return ""


def restore_via_nets_sexpr(src: Path, dst: Path) -> int:
    """Put via nets back after pcbnew SaveBoard reassigned vias under moved pads."""
    src_text = src.read_text(encoding="utf-8", errors="replace")
    dst_text = dst.read_text(encoding="utf-8", errors="replace")

    def via_nets(text: str) -> dict[str, str]:
        out = {}
        i = 0
        while True:
            j = text.find("(via", i)
            if j < 0:
                break
            if j > 0 and text[j - 1] not in " \n\t(":
                i = j + 4
                continue
            k = _sexpr_block_end(text, j)
            block = text[j:k]
            uid = _via_uuid(block)
            if uid:
                out[uid] = _via_net_token(block)
            i = k
        return out

    want = via_nets(src_text)
    if not want:
        return 0
    changed = 0
    out = []
    i = 0
    text = dst_text
    while True:
        j = text.find("(via", i)
        if j < 0:
            out.append(text[i:])
            break
        if j > 0 and text[j - 1] not in " \n\t(":
            out.append(text[i : j + 4])
            i = j + 4
            continue
        k = _sexpr_block_end(text, j)
        block = text[j:k]
        uid = _via_uuid(block)
        if uid in want:
            lines = block.splitlines(keepends=True)
            new_lines = []
            replaced = False
            for line in lines:
                stripped = line.strip()
                if stripped.startswith("(net ") and not replaced:
                    old = _via_net_token(stripped if stripped.endswith(")") else stripped + ")")
                    if old != want[uid]:
                        indent = line[: len(line) - len(line.lstrip(" \t"))]
                        nl = "\n" if line.endswith("\n") else ""
                        line = f"{indent}(net {want[uid]}){nl}"
                        changed += 1
                    replaced = True
                new_lines.append(line)
            block = "".join(new_lines)
        out.append(text[i:j])
        out.append(block)
        i = k
    if changed:
        dst.write_text("".join(out), encoding="utf-8")
    return changed


def save_poses(src: Path, dst: Path, poses: dict) -> None:
    copy_board(src, dst)
    apply_pcb_poses(dst, poses)
    restore_via_nets_sexpr(src, dst)


def make_full(graph, movable) -> PlaceState:
    locked = [p["reference"] for p in graph["parts"] if p["reference"] not in movable]
    state = PlaceState(graph, movable, locked)
    state.active = set(state.parts)
    return state


def make_fast(graph, movable) -> FastPlaceState:
    locked = [p["reference"] for p in graph["parts"] if p["reference"] not in movable]
    state = FastPlaceState(graph, movable, locked)
    state.active = set(state.parts)
    return state


def sync_full(full: PlaceState, poses: dict) -> None:
    for ref, rec in poses.items():
        if ref in full.pose:
            if isinstance(rec, dict):
                full.set_pose(ref, rec["x_mm"], rec["y_mm"], rec["rotation_deg"])
            else:
                full.set_pose(ref, rec[0], rec[1], rec[2])
    full.active = set(full.parts)


def linht_cost(state) -> FastCost:
    hops = rf_hops(state.graph)
    return FastCost(state, hops, LINHT_TX, LINHT_RX, 0.2, 0.17)


def sdr_cost(state) -> FastCost:
    hops = rf_hops(state.graph)
    return FastCost(state, hops, SDR_TX, SDR_RX, 1.2, 0.6)


def profile_board(name: str, pcb: Path, locks, tx, rx, tw, gap) -> dict:
    graph = build_graph(pcb, lock_refs=locks)
    hops = rf_hops(graph)
    movable = rf_movable_refs(graph)
    fast = make_fast(graph, movable)
    apply_fast_poses(fast, poses_from_pcb(pcb))
    cost = FastCost(fast, hops, tx, rx, tw, gap)
    n = 1500
    ref = movable[0]
    t0 = time.perf_counter()
    for _ in range(n):
        x, y, r = fast.pose[ref]
        fast.set_pose(ref, x + 0.05, y, r)
        fast.legal_ref(ref)
        fast.set_pose(ref, x, y, r)
    legal_ms = (time.perf_counter() - t0) * 1000.0 / n
    t0 = time.perf_counter()
    for _ in range(n):
        cost.refresh_after_move([ref])
        cost.terms()
    cost_ms = (time.perf_counter() - t0) * 1000.0 / n
    t0 = time.perf_counter()
    for _ in range(400):
        cost.recompute_all()
    full_cost_ms = (time.perf_counter() - t0) * 1000.0 / 400
    t0 = time.perf_counter()
    tries = 0
    rng = random.Random(1)
    t_end = time.perf_counter() + 1.0
    while time.perf_counter() < t_end:
        tries += 1
        rref = rng.choice(movable)
        x, y, r = fast.pose[rref]
        fast.set_pose(rref, x + rng.uniform(-0.4, 0.4), y + rng.uniform(-0.4, 0.4), r)
        ok = fast.legal_ref(rref)
        if ok:
            cost.refresh_after_move([rref])
            cost.cost()
        fast.set_pose(rref, x, y, r)
        if ok:
            cost.refresh_after_move([rref])
    tight = tries / 1.0
    apply_fast_poses(fast, poses_from_pcb(pcb))
    cost.recompute_all()
    anneal = search_anneal_fast(fast, hops, random.Random(2), 4.0, cost, allow_chain_fallback=False)
    return {
        "board": name,
        "n_parts": len(fast.refs),
        "n_movable": len(movable),
        "n_hops": len(hops),
        "legal_ref_ms": legal_ms,
        "incremental_cost_ms": cost_ms,
        "full_cost_ms": full_cost_ms,
        "tight_loop_moves_per_s": tight,
        "anneal_moves_per_s": anneal["moves_per_s"],
        "anneal_tries": anneal["tries"],
        "anneal_reasons": anneal["reasons"],
    }


def agree_moves(name: str, pcb: Path, locks, tx, rx, tw, gap, n: int, seed: int) -> dict:
    graph = build_graph(pcb, lock_refs=locks)
    hops = rf_hops(graph)
    movable = rf_movable_refs(graph)
    start = poses_from_pcb(pcb)
    full = make_full(graph, movable)
    fast = make_fast(graph, movable)
    sync_full(full, start)
    apply_fast_poses(fast, start)
    cost = FastCost(fast, hops, tx, rx, tw, gap)
    rng = random.Random(seed)
    bbox = fast.outline.bounds
    n_legal_mis = 0
    n_cost_mis = 0
    n_pair_mis = 0
    examples = []
    t0 = time.time()
    for i in range(n):
        ref = rng.choice(movable)
        old = start[ref]
        x = min(max(old["x_mm"] + rng.uniform(-4.0, 4.0), bbox[0] + 0.4), bbox[2] - 0.4)
        y = min(max(old["y_mm"] + rng.uniform(-4.0, 4.0), bbox[1] + 0.4), bbox[3] - 0.4)
        rot = rng.choice([old["rotation_deg"], (old["rotation_deg"] + 90.0) % 360.0, rng.choice([0.0, 90.0, 180.0, 270.0])])
        full.set_pose(ref, x, y, rot)
        fast.set_pose(ref, x, y, rot)
        check_refs = [ref]
        check_refs.extend(sorted(fast._neighbour_refs(ref)))
        legal_ok = True
        for cref in check_refs:
            if cref not in full.parts:
                continue
            if bool(full.legal_ref(cref)) != bool(fast.legal_ref(cref)):
                legal_ok = False
                break
        cost.refresh_after_move([ref])
        inc = cost.terms()
        snap_cost = inc["cost"]
        full_terms = cost.recompute_all()
        cost_ok = abs(snap_cost - full_terms["cost"]) < 1e-6 and abs(inc["crossings"] - full_terms["crossings"]) < 1e-9
        if not legal_ok:
            n_legal_mis += 1
            if len(examples) < 8:
                examples.append(
                    {
                        "i": i,
                        "ref": ref,
                        "full_ok": full.legal_ref(ref),
                        "fast_ok": fast.legal_ref(ref),
                    }
                )
        if not cost_ok:
            n_cost_mis += 1
            if len(examples) < 8:
                examples.append({"i": i, "ref": ref, "inc_cost": snap_cost, "full_cost": full_terms["cost"]})
        if i % 200 == 0:
            full_pairs = {(min(a, b), max(a, b)) for a, b, _ar in full.courtyard_overlap_pairs()}
            fast_pairs = {(min(a, b), max(a, b)) for a, b, _ar in fast.courtyard_overlap_pairs()}
            if full_pairs != fast_pairs:
                n_pair_mis += 1
        # restore start
        full.set_pose(ref, old["x_mm"], old["y_mm"], old["rotation_deg"])
        fast.set_pose(ref, old["x_mm"], old["y_mm"], old["rotation_deg"])
        cost.recompute_all()
        fast.illegal_movable = {r for r in movable if not fast.legal_ref(r)}
    return {
        "board": name,
        "n": n,
        "legal_mismatches": n_legal_mis,
        "cost_mismatches": n_cost_mis,
        "pair_mismatches": n_pair_mis,
        "examples": examples,
        "elapsed_s": time.time() - t0,
        "pass": n_legal_mis == 0 and n_cost_mis == 0 and n_pair_mis == 0,
    }


def _drc_one(args):
    pcb, report = args
    return run_drc(Path(pcb), Path(report))


LINHT_ORIG_SHORTS: set[str] = set()


SDR_ORIG_SHORTS = {
    "Pad 1 [Net-(C1-Pad2)] of L29 on F.Cu | Pad 3 [Net-(Q4-D)] of Q4 on F.Cu",
    "Pad 2 [GND] of L29 on F.Cu | Pad 3 [Net-(Q4-D)] of Q4 on F.Cu",
    "Pad 1 [Net-(U2-V_{EN1})] of C16 on F.Cu | Pad 2 [+5V] of C76 on F.Cu",
}


def drc_short_keys(report: Path) -> list[str]:
    data = json.loads(report.read_text()) if report.exists() else {}
    keys = []
    for v in data.get("violations") or []:
        if v.get("type") != "shorting_items":
            continue
        items = sorted(str(it.get("description") or "") for it in v.get("items") or [])
        keys.append(" | ".join(items))
    return keys


def kicad_pairs(report: Path) -> set[tuple[str, str]]:
    data = json.loads(report.read_text()) if report.exists() else {}
    out = set()
    for v in data.get("violations") or []:
        if v.get("type") != "courtyards_overlap":
            continue
        refs = []
        for item in v.get("items") or []:
            desc = str(item.get("description") or "")
            if desc.startswith("Footprint "):
                refs.append(desc.split(" ", 1)[1].strip())
        if len(refs) >= 2:
            a, b = refs[0], refs[1]
            out.add((min(a, b), max(a, b)))
    return out


def agree_drc(name: str, pcb: Path, locks, n: int, seed: int, workers: int = 8, work: Path | None = None) -> dict:
    graph = build_graph(pcb, lock_refs=locks)
    movable = rf_movable_refs(graph)
    start = poses_from_pcb(pcb)
    work = Path(work) if work is not None else SEARCH / f"drc_{name}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    bbox = graph["outline"]["bbox"] if isinstance(graph.get("outline"), dict) and graph["outline"].get("bbox") else None
    fast = make_fast(graph, movable)
    apply_fast_poses(fast, start)
    bb = fast.outline.bounds
    jobs = []
    checker = []
    t0 = time.time()
    for i in range(n):
        poses = {ref: dict(rec) for ref, rec in start.items()}
        k = rng.randint(1, 4)
        for ref in rng.sample(movable, k=min(k, len(movable))):
            rec = poses[ref]
            rec["x_mm"] = min(max(rec["x_mm"] + rng.uniform(-6.0, 6.0), bb[0] + 0.5), bb[2] - 0.5)
            rec["y_mm"] = min(max(rec["y_mm"] + rng.uniform(-6.0, 6.0), bb[1] + 0.5), bb[3] - 0.5)
            if rng.random() < 0.35:
                rec["rotation_deg"] = rng.choice([0.0, 90.0, 180.0, 270.0, 45.0])
        apply_fast_poses(fast, poses)
        pairs = {(min(a, b), max(a, b)) for a, b, _ar in fast.courtyard_overlap_pairs()}
        dst = work / f"p{i:03d}.kicad_pcb"
        save_poses(pcb, dst, poses)
        jobs.append((str(dst), str(dst.with_suffix(".drc.json"))))
        if (i + 1) % 20 == 0:
            print(name, "prepared", i + 1, "/", n)
        checker.append(pairs)
    results = [None] * n
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_drc_one, jobs[i]): i for i in range(n)}
        for fut in as_completed(futs):
            i = futs[fut]
            results[i] = fut.result()
    n_agree = 0
    mismatches = []
    n_overlap_chk = 0
    n_overlap_drc = 0
    for i in range(n):
        drc_pairs = kicad_pairs(Path(jobs[i][1]))
        chk = checker[i]
        if chk:
            n_overlap_chk += 1
        if drc_pairs:
            n_overlap_drc += 1
        if chk == drc_pairs:
            n_agree += 1
        elif len(mismatches) < 12:
            mismatches.append(
                {
                    "i": i,
                    "checker_only": sorted(list(chk - drc_pairs)),
                    "drc_only": sorted(list(drc_pairs - chk)),
                    "n_checker": len(chk),
                    "n_drc": len(drc_pairs),
                }
            )
    return {
        "board": name,
        "n": n,
        "n_agree": n_agree,
        "n_mismatch": n - n_agree,
        "n_with_overlap_search": n_overlap_chk,
        "n_with_overlap_drc": n_overlap_drc,
        "mismatches": mismatches,
        "elapsed_s": time.time() - t0,
        "pass": n_agree == n,
        "bbox_unused": bbox,
    }


def sdr_eval(graph, movable, hops, poses, pcb: Path | None, locks) -> dict:
    full = make_full(graph, movable)
    sync_full(full, poses)
    pads_out, cutouts = pads_outside_and_cutouts(full, list(movable))
    overlaps = full.courtyard_overlap_pairs()
    new_pairs = []
    for a, b, area in overlaps:
        if frozenset((a, b)) not in SDR_EXISTING:
            new_pairs.append((a, b, area))
    rec = {
        "mean_rf_hop_mm": mean_hop_fast(make_fast_from_full(full), hops) if False else None,
        "pads_outside": pads_out,
        "parts_in_cutout": cutouts,
        "locked_moved": [
            ref
            for ref in locks
            if ref in poses
            and (
                abs(poses[ref]["x_mm"] - {p["reference"]: p for p in graph["parts"]}[ref]["x_mm"]) > 0.01
                or abs(poses[ref]["y_mm"] - {p["reference"]: p for p in graph["parts"]}[ref]["y_mm"]) > 0.01
            )
        ],
        "checker_overlaps": [(a, b, area) for a, b, area in overlaps],
        "new_overlaps": new_pairs,
        "movable_legal": full.all_movable_legal(),
        "legal": full.all_movable_legal() and not new_pairs and pads_out == 0 and cutouts == 0,
    }
    # mean hop with PlaceState pads
    ds = []
    from search_place_v24 import hop_distances, mean_hop

    rec["mean_rf_hop_mm"] = mean_hop(full, hops)
    rec["max_rf_hop_mm"] = max(hop_distances(full, hops) or [0.0])
    if pcb is not None:
        rec["drc"] = run_drc(pcb, pcb.with_suffix(".drc.json"))
        drc_pairs = kicad_pairs(pcb.with_suffix(".drc.json"))
        rec["drc_pairs"] = sorted(list(drc_pairs))
        rec["drc_new_pairs"] = [list(p) for p in sorted(drc_pairs) if frozenset(p) not in SDR_EXISTING]
        rec["legal"] = rec["legal"] and not rec["drc_new_pairs"]
        n_shorts = ((rec.get("drc") or {}).get("types") or {}).get("shorting_items", 0)
        rec["n_shorts"] = n_shorts
        short_keys = drc_short_keys(pcb.with_suffix(".drc.json"))
        rec["short_keys"] = short_keys
        rec["new_shorts"] = [k for k in short_keys if k not in SDR_ORIG_SHORTS]
        rec["legal"] = rec["legal"] and not rec["new_shorts"]
    return rec


def make_fast_from_full(full):
    return full


def diversity(a: dict, b: dict, movable: list[str]) -> float:
    s = 0.0
    n = 0
    for ref in movable:
        if ref not in a or ref not in b:
            continue
        s += math.hypot(a[ref]["x_mm"] - b[ref]["x_mm"], a[ref]["y_mm"] - b[ref]["y_mm"])
        n += 1
    return s / max(n, 1)


def pick_diverse(cands: list[dict], movable: list[str], k: int, min_mm: float) -> list[dict]:
    if not cands:
        return []
    ranked = sorted(cands, key=lambda r: (r["metrics"]["mean_rf_hop_mm"], r["cost"]))
    chosen = [ranked[0]]
    rest = ranked[1:]
    while len(chosen) < k and rest:
        best = None
        best_d = -1.0
        for rec in rest:
            d = min(diversity(rec["poses"], c["poses"], movable) for c in chosen)
            if d > best_d:
                best_d = d
                best = rec
        if best is None or best_d < min_mm:
            break
        chosen.append(best)
        rest = [r for r in rest if r is not best]
    return chosen


def run_linht_seed(seed: int, method: str, search_s: float, allow_fallback: bool) -> dict:
    graph = build_graph(LINHT_SRC, lock_refs=LOCKS_LINHT)
    hops = rf_hops(graph)
    movable = rf_movable_refs(graph)
    rng = random.Random(seed)
    fast = make_fast(graph, movable)
    t0 = time.time()
    start_info = {}
    if method == "random":
        fast.active = set(fast.parts) - set(movable)
        ok = random_legal_start(fast, rng)
        fast.active = set(fast.parts)
        start_info = {"random_start_ok": ok, "start_hop": mean_hop_fast(fast, hops) if ok else None}
        if not ok:
            return {"seed": seed, "method": method, "ok": False, "start": start_info}
    elif method == "chain_search":
        start_info = chain_built_start(fast, hops, rng)
        refine_connected(fast, hops, rng, rounds=1)
        fast.active = set(fast.parts)
        if hasattr(fast, "refresh_illegal"):
            fast.refresh_illegal()
        if not fast.all_movable_legal():
            legalize_refs(fast, list(movable), rng)
            fast.active = set(fast.parts)
            if hasattr(fast, "refresh_illegal"):
                fast.refresh_illegal()
        start_info["legal_after"] = bool(fast.all_movable_legal())
        if not fast.all_movable_legal():
            apply_fast_poses(fast, poses_from_pcb(LINHT_SRC))
            start_info["fell_back_to_original"] = True
            start_info["legal_after"] = bool(fast.all_movable_legal())
    elif method == "original":
        apply_fast_poses(fast, poses_from_pcb(LINHT_SRC))
    cost = linht_cost(fast)
    search = search_anneal_fast(fast, hops, rng, search_s, cost, allow_chain_fallback=allow_fallback)
    poses = fast_pose_map(fast)
    out_dir = SEARCH / "linht"
    pcb = out_dir / f"{method}_s{seed}.kicad_pcb"
    save_poses(LINHT_SRC, pcb, poses)
    ev = evaluate_linht(graph, movable, hops, poses, pcb, LOCKS_LINHT)
    short_keys = drc_short_keys(pcb.with_suffix(".drc.json"))
    ev["short_keys"] = short_keys
    ev["new_shorts"] = [k for k in short_keys if k not in LINHT_ORIG_SHORTS]
    ev["legal"] = bool(ev.get("legal")) and not ev["new_shorts"]
    rec = {
        "method": method,
        "seed": seed,
        "start": start_info,
        "search": {k: search[k] for k in search if k not in ("history", "pose")},
        "metrics": ev,
        "pcb": str(pcb.relative_to(ROOT)),
        "runtime_s": time.time() - t0,
        "poses": poses,
        "cost": search["cost"],
    }
    print(method, seed, "hop", round(ev["mean_rf_hop_mm"], 3), "drc", ev.get("drc", {}).get("n_courtyard"), "legal", ev["legal"], "mps", round(search["moves_per_s"], 1))
    return rec


def linht_pass(rec: dict, limit: float) -> bool:
    m = rec["metrics"]
    drc_n = (m.get("drc") or {}).get("n_courtyard")
    new_shorts = m.get("new_shorts") or []
    return (
        drc_n == 0
        and m["pads_outside"] == 0
        and m["parts_in_cutout"] == 0
        and not m["locked_moved"]
        and m["u11_u2"]["ok"]
        and m["mean_rf_hop_mm"] <= limit + 1e-9
        and not new_shorts
        and bool(m.get("legal"))
    )


def run_sdr_candidate(seed: int, start: str) -> dict:
    src_graph = SDR_V24 if start == "v24" else SDR_SRC
    graph = build_graph(src_graph)
    hops = rf_hops(graph)
    movable = rf_movable_refs(graph)
    locks = [p["reference"] for p in graph["parts"] if p.get("locked")]
    rng = random.Random(seed)
    fast = make_fast(graph, movable)
    t0 = time.time()
    start_info = {"kind": start}
    if start == "v24":
        apply_fast_poses(fast, poses_from_pcb(SDR_V24))
        fast.illegal_movable = {ref for ref in movable if not fast.legal_ref(ref)}
    elif start == "chain":
        start_info.update(chain_built_start(fast, hops, rng) or {})
        refine_connected(fast, hops, rng, rounds=1)
        fast.active = set(fast.parts)
        if hasattr(fast, "refresh_illegal"):
            fast.refresh_illegal()
        if not fast.all_movable_legal():
            legalize_refs(fast, list(movable), rng)
            fast.active = set(fast.parts)
            if hasattr(fast, "refresh_illegal"):
                fast.refresh_illegal()
        start_info["legal_after"] = bool(fast.all_movable_legal())
    elif start == "random":
        fast.active = set(fast.parts) - set(movable)
        ok = random_legal_start(fast, rng)
        fast.active = set(fast.parts)
        start_info["random_start_ok"] = ok
        start_info["start_hop"] = mean_hop_fast(fast, hops) if ok else None
        if not ok:
            return {"seed": seed, "start": start_info, "ok": False}
    cost = sdr_cost(fast)
    allow_fallback = start != "random"
    search = search_anneal_fast(fast, hops, rng, SDR_SEARCH_S, cost, allow_chain_fallback=allow_fallback)
    poses = fast_pose_map(fast)
    pcb = SEARCH / "sdr" / f"{start}_s{seed}.kicad_pcb"
    save_poses(SDR_SRC, pcb, poses)
    ev = sdr_eval(graph, movable, hops, poses, pcb, locks)
    rec = {
        "seed": seed,
        "start": start_info,
        "search": {k: search[k] for k in search if k not in ("history", "pose")},
        "metrics": ev,
        "pcb": str(pcb.relative_to(ROOT)),
        "runtime_s": time.time() - t0,
        "poses": poses,
        "cost": search["cost"],
        "ok": bool(ev["legal"]),
    }
    print("sdr", start, seed, "hop", round(ev["mean_rf_hop_mm"], 3), "legal", ev["legal"], "new", ev.get("drc_new_pairs"), "mps", round(search["moves_per_s"], 1))
    return rec


def main() -> None:
    SEARCH.mkdir(parents=True, exist_ok=True)
    IMG.mkdir(parents=True, exist_ok=True)
    phase = {"png_paths": [str(p) for p in sorted(IMG.glob("*.png"))]}

    print("PHASE2 profile")
    profile = {
        "linht": profile_board("linht", LINHT_SRC, LOCKS_LINHT, LINHT_TX, LINHT_RX, 0.2, 0.17),
        "sdr": profile_board("sdr", SDR_V24, None, SDR_TX, SDR_RX, 1.2, 0.6),
        "sdr_orig_start": profile_board("sdr", SDR_SRC, None, SDR_TX, SDR_RX, 1.2, 0.6),
        "notes": [
            "v24 search spent most of each try in full-board courtyard scans, repeated world pad transforms, and a full cost rebuild.",
            "v25 caches local courtyard coordinates, tests only AABB neighbours, skips cost updates on illegal tries, and updates hop, crossing, shunt, decap and via-room terms incrementally.",
            "Pad boxes reject different-net copper overlaps, including locked shields that have no courtyard.",
            "On the convex SDR outline, rectangular courtyards at 0/90/180/270 degrees use AABB tests. Other cases keep polygon tests.",
            "KiCad is not called inside the search loop.",
        ],
    }
    write_json(OUT / "phase2_profile.json", profile)
    print(
        "profile linht anneal",
        profile["linht"]["anneal_moves_per_s"],
        "sdr",
        profile["sdr"]["anneal_moves_per_s"],
        "sdr orig",
        profile["sdr_orig_start"]["anneal_moves_per_s"],
    )

    print("PHASE2 10000-move agreement")
    agree_l = agree_moves("linht", LINHT_SRC, LOCKS_LINHT, LINHT_TX, LINHT_RX, 0.2, 0.17, 5000, 7)
    agree_s = agree_moves("sdr", SDR_V24, None, SDR_TX, SDR_RX, 1.2, 0.6, 5000, 8)
    agree = {
        "linht": agree_l,
        "sdr": agree_s,
        "n_total": 10000,
        "pass": agree_l["pass"] and agree_s["pass"],
    }
    write_json(OUT / "phase2_agree_moves.json", agree)
    print("agree moves", agree["pass"], agree_l["legal_mismatches"], agree_s["legal_mismatches"])
    if not agree["pass"]:
        raise SystemExit("fast checks disagreed with the full calculation")

    drc_path = OUT / "phase2_agree_drc.json"
    linht_path = OUT / "phase2_linht.json"
    if False and drc_path.exists() and json.loads(drc_path.read_text()).get("pass") and linht_path.exists() and json.loads(linht_path.read_text()).get("pass"):
        print("PHASE2 DRC/LinHT reused")
        drc = json.loads(drc_path.read_text())
        drc_l = drc["linht"]
        drc_s = drc["sdr"]
        linht_ok = True
        profile_speed = profile
    else:
        print("PHASE2 200-placement KiCad DRC")
        drc_l = agree_drc("linht", LINHT_SRC, LOCKS_LINHT, 200, 17)
        write_json(OUT / "phase2_agree_drc_linht.json", drc_l)
        print("drc linht", drc_l["n_agree"], "/", drc_l["n"], "elapsed", round(drc_l["elapsed_s"], 1))
        drc_s = agree_drc("sdr", SDR_V24, None, 200, 18)
        write_json(OUT / "phase2_agree_drc_sdr.json", drc_s)
        print("drc sdr", drc_s["n_agree"], "/", drc_s["n"], "elapsed", round(drc_s["elapsed_s"], 1))
        drc = {"linht": drc_l, "sdr": drc_s, "pass": drc_l["pass"] and drc_s["pass"]}
        write_json(OUT / "phase2_agree_drc.json", drc)
        if not drc["pass"]:
            raise SystemExit("fast courtyard check disagreed with KiCad DRC")

        print("PHASE2 LinHT random-start, no chain fallback")
        g_l = build_graph(LINHT_SRC, lock_refs=LOCKS_LINHT)
        orig_hop = None
        hops_l = rf_hops(g_l)
        full_l = make_full(g_l, rf_movable_refs(g_l))
        from search_place_v24 import mean_hop

        orig_hop = mean_hop(full_l, hops_l)
        limit = 1.5 * orig_hop
        random_rows = [run_linht_seed(seed, "random", LINHT_SEARCH_S, False) for seed in SEEDS]
        random_pass = []
        for rec in random_rows:
            rec["pass"] = bool(rec.get("metrics") and linht_pass(rec, limit))
            random_pass.append(rec["pass"])
            rec.pop("poses", None)
        write_json(OUT / "phase2_linht_random.json", {"limit_mm": limit, "orig_hop_mm": orig_hop, "rows": random_rows, "all_pass": all(random_pass)})

        print("PHASE2 LinHT 5 seeds normal mode")
        linht_rows = [run_linht_seed(seed, "chain_search", LINHT_SEARCH_S, True) for seed in SEEDS]
        seed_pass = {}
        for rec in linht_rows:
            seed_pass[str(rec["seed"])] = linht_pass(rec, limit)
            rec["pass"] = seed_pass[str(rec["seed"])]
            rec.pop("poses", None)
        linht_ok = all(seed_pass.values())
        write_json(
            OUT / "phase2_linht.json",
            {"orig_hop_mm": orig_hop, "limit_mm": limit, "rows": linht_rows, "seed_pass": seed_pass, "pass": linht_ok},
        )
        print("LinHT pass", linht_ok, seed_pass)
        if not linht_ok:
            raise SystemExit("LinHT pass rules failed")

    print("PHASE2 SDR candidates")
    cands = []
    for seed in SDR_SEEDS:
        rec = run_sdr_candidate(seed, "v24")
        if rec.get("ok"):
            cands.append(rec)
    for seed in SEEDS:
        rec = run_sdr_candidate(seed, "chain")
        if rec.get("ok"):
            cands.append(rec)
    random_sdr = []
    for seed in SEEDS:
        rec = run_sdr_candidate(seed, "random")
        random_sdr.append({k: rec[k] for k in rec if k != "poses"})
    write_json(OUT / "phase2_sdr_random.json", {"rows": random_sdr})

    graph_s = build_graph(SDR_SRC)
    movable_s = rf_movable_refs(graph_s)
    chosen = pick_diverse(cands, movable_s, 5, 1.5)
    if len(chosen) < 5:
        chosen = pick_diverse(cands, movable_s, 5, 0.8)
    if len(chosen) < 5:
        raise SystemExit(f"only {len(chosen)} diverse legal SDR layouts")
    crop = json.loads((OUT / "phase1_images.json").read_text())["sdr_crop_mm"]
    hops_u = unique_hops(rf_hops(graph_s))
    layouts = []
    for i, rec in enumerate(chosen, 1):
        dst = BOARDS / f"sdr-repeater_layout{i}.kicad_pcb"
        save_poses(SDR_SRC, dst, rec["poses"])
        png = IMG / f"sdr_layout{i}_chain.png"
        meta = render_area(
            dst,
            png,
            f"SDR-repeater layout {i}, numbered RF pad hops",
            tuple(crop),
            SDR_TX,
            SDR_RX,
            SDR_SHARED,
            hops=hops_u,
        )
        layouts.append(
            {
                "id": i,
                "seed": rec["seed"],
                "start": rec["start"],
                "pcb": str(dst.relative_to(ROOT)),
                "png": str(png.relative_to(ROOT)),
                "png_meta": meta,
                "mean_rf_hop_mm": rec["metrics"]["mean_rf_hop_mm"],
                "cost": rec["cost"],
                "metrics": {k: rec["metrics"][k] for k in rec["metrics"] if k != "checker_overlaps"},
            }
        )
    divers = []
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            divers.append(
                {
                    "a": i + 1,
                    "b": j + 1,
                    "mean_movable_shift_mm": diversity(chosen[i]["poses"], chosen[j]["poses"], movable_s),
                }
            )
    write_json(
        OUT / "phase2_sdr.json",
        {
            "n_legal_candidates": len(cands),
            "layouts": layouts,
            "diversity": divers,
            "pass": len(layouts) == 5 and all(x["metrics"]["legal"] for x in layouts),
        },
    )
    print("SDR layouts", [(x["id"], x["mean_rf_hop_mm"], x["png"]) for x in layouts])
    write_json(
        OUT / "phase2_summary.json",
        {
            "profile": profile,
            "agree_moves": {"pass": agree["pass"], "n": 10000},
            "agree_drc": {"pass": drc["pass"], "linht": drc_l["n_agree"], "sdr": drc_s["n_agree"]},
            "speed": {
                "linht_anneal": profile["linht"]["anneal_moves_per_s"],
                "sdr_anneal": profile["sdr"]["anneal_moves_per_s"],
                "linht_tight": profile["linht"]["tight_loop_moves_per_s"],
                "sdr_tight": profile["sdr"]["tight_loop_moves_per_s"],
            },
            "linht_pass": linht_ok,
            "sdr_layouts": [x["pcb"] for x in layouts],
        },
    )


if __name__ == "__main__":
    main()
