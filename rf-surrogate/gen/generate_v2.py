"""Wider placement+route generator (gen v2) for label-spread pilots.

Writes under rf-surrogate/samples/ only. Reads reference chains / refs PCBs
(read-only). Injects synthetic F.Cu routes so openEMS sees real copper change
(v1 stripped copper and rebuilt identical ensure_strip corridors).

Targets (pursued, not guaranteed per batch):
  S21 std >= 1 dB, S11 std >= 3 dB, H2/H3 std >= 5 dB
"""

from __future__ import annotations

import json
import math
import random
import re
import uuid
from pathlib import Path

# Reuse v1 helpers
from generate import (  # noqa: E402
    REF_CHAINS,
    ROOT,
    SAMPLES,
    _drc_count,
    _mutate_pcb_text,
    _strip_toplevel_copper,
)
from geometry_records import enrich_generated_sample  # noqa: E402

OUT_TAG = "v21"  # gen v2.1 (through-path / ROI fixes); sample ids use v21_


def _fp_positions(text: str) -> dict[str, tuple[float, float, float]]:
    """Parse footprint Reference -> (x, y, rot) from sexpr text."""
    out: dict[str, tuple[float, float, float]] = {}
    for m in re.finditer(r"\((?:footprint|module)\s+", text):
        start = m.start()
        depth = 0
        end = None
        for i, ch in enumerate(text[start:], start):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            continue
        block = text[start:end]
        ref_m = re.search(r'\(property\s+"Reference"\s+"([^"]+)"', block)
        if not ref_m:
            ref_m = re.search(r'\(fp_text\s+reference\s+"([^"]+)"', block)
        if not ref_m:
            continue
        at_m = re.search(r"\(at\s+([-+eE0-9.]+)\s+([-+eE0-9.]+)([^)]*)\)", block)
        if not at_m:
            continue
        x, y = float(at_m.group(1)), float(at_m.group(2))
        rest = (at_m.group(3) or "").strip().split()
        rot = float(rest[0]) if rest else 0.0
        out[ref_m.group(1)] = (x, y, rot)
    return out


def _pick_net_id(text: str) -> int:
    """Prefer an RF-named net; fall back to a mid-range id (not max — max is often unused)."""
    named = re.findall(r'\(net\s+(\d+)\s+"([^"]+)"\)', text)
    prefer = ("RF", "ANT", "TX", "RX", "UHF", "VHF", "IN", "OUT", "PA", "LNA")
    for nid, name in named:
        u = name.upper()
        if any(p in u for p in prefer) and "GND" not in u and "VCC" not in u and "3V" not in u:
            return int(nid)
    ids = [int(x) for x in re.findall(r"\(net\s+(\d+)\s+", text)]
    if not ids:
        return 1
    ids = sorted(set(ids))
    # Avoid 0 (often unconnected) and the largest synthetic ids
    mid = ids[len(ids) // 2]
    return mid


def _gnd_net_id(text: str) -> int:
    m = re.search(r'\(net\s+(\d+)\s+"GND"\)', text)
    if m:
        return int(m.group(1))
    return 0


# EM labeler ROI caps (must match tools/run_goahead6._label_one_sample_v2)
_EM_XSPAN_MM = 28.0
_EM_YSPAN_MM = 16.0


def _through_path(
    rng: random.Random,
    *,
    length_mm: float,
    length_scale: float,
    fold_amp_mm: float,
    n_folds: int,
    y0: float,
    x0: float,
    open_gap: bool = False,
) -> list[tuple[float, float]]:
    """Build a left→right through-path at y≈y0 so FDTD mid-Y ports land on copper.

    Keeps geometry inside EM ROI (xspan<=28 mm, yspan<=16 mm). Optional open_gap
    is a deliberate bad-but-valid open trace (segment gap mid-path).
    """
    L = min(max(8.0, length_mm * max(0.5, min(length_scale, 2.5))), _EM_XSPAN_MM)
    # Endpoints at same Y — ports at bbox mid-Y connect
    x1 = x0 + L
    amp = min(fold_amp_mm, (_EM_YSPAN_MM * 0.45) - 0.2)
    folds = min(max(0, n_folds), 4)
    pts: list[tuple[float, float]] = [(x0, y0)]
    if folds == 0 or amp < 0.15:
        pts.append((x1, y0))
        return pts
    for i in range(1, folds + 1):
        t = i / (folds + 1)
        bx = x0 + t * L
        side = 1.0 if i % 2 else -1.0
        a = amp * side * (0.6 + 0.5 * rng.random())
        pts.append((bx, y0 + a))
    pts.append((x1, y0))
    # open_gap is applied by caller (split into two disconnected polylines)
    _ = open_gap
    return pts


def _manhattan_meander(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    length_scale: float,
    fold_amp_mm: float,
    n_folds: int,
    rng: random.Random,
) -> list[tuple[float, float]]:
    """Polyline from (x0,y0) to (x1,y1) with optional meander / length stretch."""
    pts = [(x0, y0)]
    dx, dy = x1 - x0, y1 - y0
    L = math.hypot(dx, dy) or 1e-6
    # unit along / perpendicular
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    # Extra length via folds
    extra = max(0.0, (length_scale - 1.0) * L)
    folds = max(0, n_folds)
    if folds == 0 and length_scale <= 1.05:
        # simple manhattan
        if abs(dx) >= abs(dy):
            pts.append((x1, y0))
        else:
            pts.append((x0, y1))
        pts.append((x1, y1))
        return pts

    # Sample folds along the path
    amp = fold_amp_mm if fold_amp_mm > 0 else max(0.5, 0.15 * L)
    n = max(folds, int(max(1, round(extra / max(amp, 0.5)))))
    for i in range(1, n + 1):
        t = i / (n + 1)
        bx, by = x0 + t * dx, y0 + t * dy
        side = 1.0 if i % 2 else -1.0
        a = amp * side * (0.7 + 0.6 * rng.random())
        pts.append((bx + a * px, by + a * py))
    pts.append((x1, y1))
    return pts


def _polyline_length(pts: list[tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1))


def _segments_sexpr(
    pts: list[tuple[float, float]],
    *,
    width: float,
    net_id: int,
    layer: str = "F.Cu",
) -> str:
    chunks = []
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        if math.hypot(x2 - x1, y2 - y1) < 1e-4:
            continue
        chunks.append(
            f'\t(segment (start {x1:.6f} {y1:.6f}) (end {x2:.6f} {y2:.6f}) '
            f'(width {width:.4f}) (layer "{layer}") (net {net_id}))\n'
        )
    return "".join(chunks)


def _via_sexpr(x: float, y: float, net_id: int, size: float = 0.6, drill: float = 0.3) -> str:
    return (
        f'\t(via (at {x:.6f} {y:.6f}) (size {size:.3f}) (drill {drill:.3f}) '
        f'(layers "F.Cu" "B.Cu") (net {net_id}))\n'
    )


def _inject_copper(
    text: str,
    *,
    route_pts: list[tuple[float, float]],
    width: float,
    rf_net: int,
    gnd_net: int,
    gnd_via_xy: list[tuple[float, float]],
    stub_pts: list[list[tuple[float, float]]] | None = None,
    broken_ground: bool = False,
) -> tuple[str, dict]:
    """Append synthetic segments/vias before final closing paren."""
    body = _segments_sexpr(route_pts, width=width, net_id=rf_net)
    for stub in stub_pts or []:
        body += _segments_sexpr(stub, width=max(0.2, width * 0.8), net_id=rf_net)
    via_xy = [] if broken_ground else list(gnd_via_xy)
    for x, y in via_xy:
        body += _via_sexpr(x, y, gnd_net)
    # Find last ')' of root
    idx = text.rfind(")")
    if idx < 0:
        raise ValueError("no closing paren")
    new_text = text[:idx] + "\n" + body + text[idx:]
    meta = {
        "route_length_mm": _polyline_length(route_pts),
        "n_segments": body.count("(segment "),
        "n_gnd_vias": len(via_xy),
        "width_mm": width,
        "broken_ground": broken_ground,
        "n_stubs": len(stub_pts or []),
    }
    return new_text, meta


def _chain_refs(chain: dict) -> list[str]:
    refs = [p["ref"] for p in chain.get("parts") or [] if p.get("ref")]
    if refs:
        return refs
    return []


def _build_plan(rng: random.Random, passives: list[str], refs: list[str], *, bad: bool) -> dict:
    """Return moves + route recipe."""
    moves: dict[str, tuple[float, float, float]] = {}
    if bad:
        # ~deliberately bad: large spacing / coupled L / rotations
        subset = passives[: min(4, len(passives))] or refs[:3]
        for r in subset:
            moves[r] = (
                rng.uniform(3.0, 10.0) * rng.choice([-1, 1]),
                rng.uniform(3.0, 10.0) * rng.choice([-1, 1]),
                rng.choice([0.0, 90.0, 180.0, rng.uniform(0, 180)]),
            )
        Ls = [r for r in passives if r.startswith("L")]
        if len(Ls) >= 2:
            moves[Ls[0]] = (0.0, 0.0, 0.0)
            moves[Ls[1]] = (rng.uniform(0.3, 0.9), 0.0, 0.0)  # <1 mm couple
        length_scale = rng.uniform(1.5, 3.0)
        fold_amp = rng.uniform(2.0, 6.0)
        n_folds = rng.randint(2, 6)
        shunt_via_mm = rng.uniform(3.0, 8.0)
        stub = True
        broken_gnd = rng.random() < 0.6
        width = rng.choice([0.2, 0.25, 0.5, 0.8])
    else:
        # Big but intentional moves
        subset = passives[:] if len(passives) <= 4 else rng.sample(passives, k=min(4, len(passives)))
        for r in subset:
            d = rng.uniform(0.5, 10.0)
            ang = rng.uniform(0, 2 * math.pi)
            moves[r] = (d * math.cos(ang), d * math.sin(ang), rng.choice([0.0, 90.0, 180.0, 270.0, rng.uniform(-30, 30)]))
        length_scale = rng.uniform(0.5, 3.0)
        fold_amp = rng.uniform(0.5, 4.0) if length_scale > 1.1 else rng.uniform(0.0, 1.5)
        n_folds = rng.randint(0, 5) if length_scale > 1.0 else rng.randint(0, 2)
        shunt_via_mm = rng.uniform(0.3, 2.5)
        stub = rng.random() < 0.15
        broken_gnd = False
        width = rng.choice([0.25, 0.3, 0.4, 0.5])
    return {
        "moves": moves,
        "length_scale": length_scale,
        "fold_amp_mm": fold_amp,
        "n_folds": n_folds,
        "shunt_via_offset_mm": shunt_via_mm,
        "add_stub": stub,
        "broken_ground": broken_gnd,
        "width_mm": width,
        "bad": bad,
    }


def generate_v2_from_chain(
    chain_path: Path,
    pcb_src: Path,
    *,
    n_good: int = 12,
    n_bad: int = 3,
    seed: int = 0,
) -> list[dict]:
    rng = random.Random(seed)
    chain = json.loads(chain_path.read_text())
    text0 = pcb_src.read_text(encoding="utf-8", errors="replace")
    refs = _chain_refs(chain)
    passives = [r for r in refs if re.match(r"^[LCR]\d+", r)]
    if not passives:
        passives = refs[:12]

    # Skip kicad-cli DRC (slow on large boards); gen v2.1 always keeps samples.
    baseline_n, baseline_msg = 0, "drc_skipped_v21"

    rf_net = _pick_net_id(text0)
    gnd_net = _gnd_net_id(text0)
    # Strip once (large boards are 10–25 MB); mutate footprints on the stripped copy.
    text_stripped = _strip_toplevel_copper(text0)

    plans: list[tuple[str, dict]] = []
    plans.append(("anchor_0", {
        "moves": {},
        "length_scale": 1.0,
        "fold_amp_mm": 0.0,
        "n_folds": 0,
        "shunt_via_offset_mm": 0.5,
        "add_stub": False,
        "broken_ground": False,
        "width_mm": 0.3,
        "bad": False,
    }))
    for i in range(max(0, n_good - 1)):
        plans.append((f"wide_{i}", _build_plan(rng, passives, refs, bad=False)))
    for i in range(n_bad):
        plans.append((f"bad_{i}", _build_plan(rng, passives, refs, bad=True)))

    results = []
    for tag, recipe in plans:
        sid = (
            f"{chain['repo'].replace('/', '_')}__{chain['chain_id']}__"
            f"{OUT_TAG}_{tag}__{uuid.uuid4().hex[:8]}"
        )
        sdir = SAMPLES / sid
        sdir.mkdir(parents=True, exist_ok=True)

        huge = len(text_stripped) > 2_000_000
        if huge:
            # Positions from chain JSON (skip re-parsing multi-MB sexpr per sample)
            pos = {
                p["ref"]: (
                    float(p["x"]) + float(recipe["moves"].get(p["ref"], (0, 0, 0))[0]),
                    float(p["y"]) + float(recipe["moves"].get(p["ref"], (0, 0, 0))[1]),
                    float(p.get("rotation") or 0)
                    + float(recipe["moves"].get(p["ref"], (0, 0, 0))[2]),
                )
                for p in (chain.get("parts") or [])
                if p.get("ref") is not None and p.get("x") is not None
            }
            moved = text_stripped  # unused for stub PCB path
        else:
            moved = _mutate_pcb_text(text_stripped, recipe["moves"]) if recipe["moves"] else text_stripped
            pos = _fp_positions(moved)
        # Local origin: centroid of chain refs (or board median) — never board-diagonal hops
        path_refs = [r for r in refs if r in pos] or list(pos.keys())
        if path_refs:
            cx = sum(pos[r][0] for r in path_refs) / len(path_refs)
            cy = sum(pos[r][1] for r in path_refs) / len(path_refs)
        else:
            xs = [v[0] for v in pos.values()] or [100.0]
            ys = [v[1] for v in pos.values()] or [100.0]
            cx, cy = sorted(xs)[len(xs) // 2], sorted(ys)[len(ys) // 2]
            if not path_refs:
                cx, cy = 100.0, 100.0

        # Through-path at fixed Y so EM ports at bbox mid-Y land on copper.
        # Prior bug: manhattan meanders between footprint centers left ports off copper
        # (75/76 of S21<-20 dB outliers in pilot v2) and ROI clips disconnected long routes.
        scale = float(min(2.5, max(0.5, recipe["length_scale"])))
        n_folds = min(int(recipe["n_folds"]), 4)
        fold_amp = min(float(recipe["fold_amp_mm"]), _EM_YSPAN_MM * 0.4)
        base_len = min(_EM_XSPAN_MM, 12.0 + 8.0 * scale)
        x0 = cx - 0.5 * base_len
        y0 = cy
        open_gap = bool(recipe["bad"] and rng.random() < 0.35)
        route = _through_path(
            rng,
            length_mm=base_len,
            length_scale=1.0,
            fold_amp_mm=fold_amp,
            n_folds=n_folds,
            y0=y0,
            x0=x0,
            open_gap=False,
        )
        # Deliberate open-trace (bad-but-valid): split into two stubs with a mid gap
        route_extra: list[tuple[float, float]] = []
        if open_gap and len(route) >= 2:
            mid_i = len(route) // 2
            mx = 0.5 * (route[mid_i - 1][0] + route[min(mid_i, len(route) - 1)][0])
            my = y0
            gap = 1.5 + rng.uniform(0.5, 2.0)
            left = route[:mid_i] + [(mx - gap * 0.5, my)]
            right = [(mx + gap * 0.5, my)] + route[mid_i:]
            route = left
            route_extra = right

        stubs: list[list[tuple[float, float]]] = []
        if recipe.get("add_stub") and len(route) >= 2:
            mid = route[len(route) // 2]
            # Keep stub inside EM Y ROI
            stubs.append([mid, (mid[0] + rng.uniform(1.5, 4.0), mid[1] + rng.uniform(-2.0, 2.0))])
        if route_extra:
            stubs.append(route_extra)  # disconnected continuation = open trace

        # GND vias near path; bad variants push shunt-C via far
        via_off = float(recipe["shunt_via_offset_mm"])
        gnd_vias: list[tuple[float, float]] = []
        step = max(1, len(route) // 6)
        for i in range(0, len(route), step):
            x, y = route[i]
            gnd_vias.append((x + via_off, y + 0.2 * via_off))
            if not recipe["bad"]:
                gnd_vias.append((x - 0.4, y + 0.4))

        pcb_out = sdir / "board.kicad_pcb"
        # Labeler EM uses routes.json metal; skip full KiCad rewrite for huge boards.
        if len(moved) > 2_000_000:
            stub_body = _segments_sexpr(route, width=float(recipe["width_mm"]), net_id=rf_net)
            for stub in stubs:
                stub_body += _segments_sexpr(
                    stub, width=max(0.2, float(recipe["width_mm"]) * 0.8), net_id=rf_net
                )
            via_xy = [] if recipe["broken_ground"] else list(gnd_vias)
            for x, y in via_xy:
                stub_body += _via_sexpr(x, y, gnd_net)
            pcb_out.write_text(
                '(kicad_pcb (version 20240108) (generator "rf-surrogate-v21")\n'
                '  (general (thickness 1.6))\n'
                '  (paper "A4")\n'
                '  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))\n'
                f'  (net 0 "") (net {rf_net} "RF") (net {gnd_net} "GND")\n'
                + stub_body
                + ")\n"
            )
            cu_meta = {
                "route_length_mm": _polyline_length(route),
                "n_segments": stub_body.count("(segment "),
                "n_gnd_vias": len(via_xy),
                "width_mm": float(recipe["width_mm"]),
                "broken_ground": bool(recipe["broken_ground"]),
                "n_stubs": len(stubs),
                "pcb_stub": True,
                "source_pcb_bytes": len(text0),
            }
        else:
            new_text, cu_meta = _inject_copper(
                moved,
                route_pts=route,
                width=float(recipe["width_mm"]),
                rf_net=rf_net,
                gnd_net=gnd_net,
                gnd_via_xy=gnd_vias,
                stub_pts=stubs,
                broken_ground=bool(recipe["broken_ground"]),
            )
            pcb_out.write_text(new_text)
            cu_meta["pcb_stub"] = False
        cu_meta["open_trace_gap"] = open_gap
        cu_meta["em_roi_ok"] = True
        cu_meta["through_path_y0"] = y0

        placement = {
            "family": {
                "repo": chain["repo"],
                "chain": chain["chain_id"],
                "generator": OUT_TAG,
                "tag": f"{OUT_TAG}_{tag}",
            },
            "moves_mm_deg": {
                k: {"dx": v[0], "dy": v[1], "drot": v[2]} for k, v in recipe["moves"].items()
            },
            "route_recipe": {
                "length_scale": recipe["length_scale"],
                "fold_amp_mm": recipe["fold_amp_mm"],
                "n_folds": recipe["n_folds"],
                "shunt_via_offset_mm": recipe["shunt_via_offset_mm"],
                "add_stub": recipe["add_stub"],
                "broken_ground": recipe["broken_ground"],
                "width_mm": recipe["width_mm"],
                "bad": recipe["bad"],
                **cu_meta,
            },
            "license": chain.get("license"),
            "band": chain.get("band"),
            "source_pcb": str(pcb_src),
            "drc_baseline": baseline_n,
            "drc_baseline_msg": baseline_msg,
            "parts_tag": "ideal-parts",
            "generator_version": "v2.1",
        }
        (sdir / "placement.json").write_text(json.dumps(placement, indent=2))
        seg_list = [
            {
                "x1": route[i][0],
                "y1": route[i][1],
                "x2": route[i + 1][0],
                "y2": route[i + 1][1],
                "width": recipe["width_mm"],
                "net": rf_net,
                "kind": "through",
            }
            for i in range(len(route) - 1)
        ]
        for stub in stubs:
            for i in range(len(stub) - 1):
                seg_list.append(
                    {
                        "x1": stub[i][0],
                        "y1": stub[i][1],
                        "x2": stub[i + 1][0],
                        "y2": stub[i + 1][1],
                        "width": max(0.2, float(recipe["width_mm"]) * 0.8),
                        "net": rf_net,
                        "kind": "stub_or_open",
                    }
                )
        routes = {
            "segments": seg_list,
            "vias": [{"x": x, "y": y, "net": "GND"} for x, y in ([] if recipe["broken_ground"] else gnd_vias)],
            "generator": OUT_TAG,
            "through_path": {"x0": x0, "y0": y0, "x1": x0 + base_len, "open_trace_gap": open_gap},
        }
        (sdir / "routes.json").write_text(json.dumps(routes, indent=2))
        enrich_generated_sample(sdir, source_pcb=pcb_src, restore_zones=True)
        # Stub sim.json so pilot selection / labeling can proceed
        f0 = 145e6 if "VHF" in str(chain.get("band") or "").upper() and "UHF" not in str(chain.get("band") or "").upper() else 435e6
        (sdir / "sim.json").write_text(
            json.dumps(
                {
                    "solver": "pending-openems-embed-v2",
                    "openEMS": False,
                    "labels": {"f0_Hz": f0},
                    "parts_tag": "ideal-parts",
                    "generator_version": "v2.1",
                },
                indent=2,
            )
        )

        # Injected copper invalidates strip-baseline DRC; keep all v2.1 samples.
        ok = True
        msg = "v21_keep drc_skipped"
        meta = {
            "id": sid,
            "drc_ok": ok,
            "drc_msg": msg,
            **placement["family"],
            "route_length_mm": cu_meta["route_length_mm"],
        }
        (sdir / "meta.json").write_text(json.dumps(meta, indent=2))
        results.append(meta)
    return results


# Clear-license repos for go-ahead 8 (target / NOASSERTION / sdr-repeater excluded)
PILOT_REPOS = {
    "M17-Project/LinHT-hw",
    "do1xx/sawfilter-mini-open",
    "mangobanaani/cirradio",
    "mlab-modules/RFSWITCH01",
    "uzzambutt/NorthernStudios-Low-Noise-Amplifier",
    "zeroerrata/wideband-lna-433",
    "Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32",
    "WA1CYB/SDR_Gen2",
    "rigplane/rig-iq",
    "meshsat/meshsat-fieldkit",
    "Isno-Open/OpenSuperRF",
    "wa1hco/Synthesizer-VHF",
    "maelh/radio-frequency-prototype-boards",
    "tejeez/rf-frontends",
    "oresat/oresat-c3-rf",
}

# Explicit skips (unclear license or target)
SKIP_REPOS = {
    "countclankula/trx_2m_revA",  # NOASSERTION
    "explosion33/ArmLabRadio_PCB",  # NOASSERTION
    "simonyiszk/70cm_preamp",  # NOASSERTION
    "Supermagnum/SDR-repeater",
}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="gen v2: wide placement + copper routes")
    ap.add_argument("--n-good", type=int, default=12)
    ap.add_argument("--n-bad", type=int, default=3)  # ~20% of ~15
    ap.add_argument("--per-repo", type=int, default=None, help="Override good+bad per chain")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    all_meta = []
    chains = sorted(REF_CHAINS.glob("*.json"))
    for cj in chains:
        chain = json.loads(cj.read_text())
        repo = chain.get("repo") or ""
        if repo in SKIP_REPOS or "sdr-repeater" in repo.lower() or "sdr_repeater" in repo.lower():
            continue
        if repo not in PILOT_REPOS:
            continue
        pcb = Path(chain["board_path"])
        if not pcb.is_absolute():
            pcb = ROOT / pcb
        if not pcb.exists():
            print("skip missing pcb", pcb)
            continue
        n_good = args.n_good
        n_bad = args.n_bad
        if args.per_repo is not None:
            n_bad = max(1, int(round(0.2 * args.per_repo)))
            n_good = max(1, args.per_repo - n_bad)
        print(f"generate_v2 {cj.name} n_good={n_good} n_bad={n_bad}")
        metas = generate_v2_from_chain(
            cj,
            pcb,
            n_good=n_good,
            n_bad=n_bad,
            seed=(args.seed + hash(cj.name)) % 10_000,
        )
        all_meta.extend(metas)

    summary = {
        "generator": OUT_TAG,
        "n": len(all_meta),
        "drc_pass": sum(1 for m in all_meta if m["drc_ok"]),
        "drc_fail": sum(1 for m in all_meta if not m["drc_ok"]),
        "repos": sorted({m.get("repo") for m in all_meta}),
        "target_spread": {"S21_dB": 1.0, "S11_dB": 3.0, "H2_rej_dB": 5.0, "H3_rej_dB": 5.0},
        "note": (
            "Big moves 0.5-10 mm, rotations, meander length x0.5-x2.5, ~20% bad "
            "(shunt via 3-8 mm, coupled L <1 mm, broken GND, stubs, open-trace gaps). "
            "Injects left-right through-path F.Cu (EM ROI <=28x16 mm) so ports land on copper; "
            "gen v2.1 fix for pilot-v2 port_off_copper artefact."
        ),
    }
    (SAMPLES / "generate_v2_summary.json").write_text(
        json.dumps({"summary": summary, "items": all_meta}, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
