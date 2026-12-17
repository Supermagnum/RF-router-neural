"""Cheap geometric features for samples and chains."""

from __future__ import annotations

import json
import math
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kicad_pcb_parse import load_board


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def features_from_pcb(pcb_path: Path, band: str = "UHF", routes: dict | None = None) -> dict:
    b = load_board(pcb_path)
    fps = [f for f in b.footprints if f.ref]
    by_ref = {f.ref: f for f in fps}
    Ls = [f for f in fps if f.ref.startswith("L")]
    Cs = [f for f in fps if f.ref.startswith("C")]
    Us = [f for f in fps if f.ref.startswith("U")]

    # Prefer board copper; fall back to chain routes.json (placement samples strip Cu)
    segments = b.segments
    vias = b.vias
    if (not segments) and routes:
        segments = routes.get("segments") or []
        vias = routes.get("vias") or vias

    # RF path length from segments
    path_len = sum(math.hypot(s["x2"] - s["x1"], s["y2"] - s["y1"]) for s in segments)
    bends = 0
    # approximate bend count: consecutive segments with direction change
    by_net: dict[int, list] = {}
    for s in segments:
        by_net.setdefault(s["net"], []).append(s)
    for segs in by_net.values():
        for i in range(len(segs) - 1):
            a, c = segs[i], segs[i + 1]
            v1 = (a["x2"] - a["x1"], a["y2"] - a["y1"])
            v2 = (c["x2"] - c["x1"], c["y2"] - c["y1"])
            n1 = math.hypot(*v1) or 1
            n2 = math.hypot(*v2) or 1
            dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
            if dot < 0.95:
                bends += 1

    # shunt C to nearest via
    c_via = []
    for c in Cs:
        if not vias:
            c_via.append(999.0)
            continue
        c_via.append(min(math.hypot(c.x - v["x"], c.y - v["y"]) for v in vias))

    # inductor pairs
    L_pair_d = []
    L_pair_ang = []
    for i in range(len(Ls)):
        for j in range(i + 1, len(Ls)):
            L_pair_d.append(_dist((Ls[i].x, Ls[i].y), (Ls[j].x, Ls[j].y)))
            dang = abs((Ls[i].rot - Ls[j].rot) % 180)
            L_pair_ang.append(min(dang, 180 - dang))

    # PA-ish = first U* ; match = nearest L/C cluster
    pa = Us[0] if Us else (fps[0] if fps else None)
    match_parts = Ls[:3] + Cs[:3]
    pa_match = 0.0
    if pa and match_parts:
        pa_match = min(_dist((pa.x, pa.y), (m.x, m.y)) for m in match_parts)

    # in/out separation: leftmost vs rightmost RF-ish
    if fps:
        xs = sorted(fps, key=lambda f: f.x)
        inout = abs(xs[-1].x - xs[0].x)
    else:
        inout = 0.0

    # crude 50Ω error placeholder (needs stackup Er/H); use track width vs 0.3mm @1.6mm FR4 ~50Ω
    w_err = 0.0
    if segments:
        widths = [s["width"] for s in segments if s.get("width")]
        if widths:
            med = sorted(widths)[len(widths) // 2]
            w_err = abs(med - 0.3) / 0.3

    return {
        "band": band,
        "rf_path_length_mm": path_len,
        "bend_count": bends,
        "shuntC_via_min_mm": min(c_via) if c_via else None,
        "shuntC_via_mean_mm": (sum(c_via) / len(c_via)) if c_via else None,
        "inout_separation_mm": inout,
        "inductor_pair_min_mm": min(L_pair_d) if L_pair_d else None,
        "inductor_pair_min_angle_deg": min(L_pair_ang) if L_pair_ang else None,
        "pa_to_match_mm": pa_match,
        "pour_gap_proxy": None,  # needs zone parsing
        "z50_width_rel_error": w_err,
        "n_segments": len(segments),
        "n_vias": len(vias),
        "n_footprints": len(fps),
    }


def annotate_samples(samples_dir: Path) -> int:
    n = 0
    for sdir in sorted(samples_dir.iterdir()):
        if not sdir.is_dir():
            continue
        pcb = sdir / "board.kicad_pcb"
        if not pcb.exists():
            continue
        band = "UHF"
        pj = sdir / "placement.json"
        if pj.exists():
            band = json.loads(pj.read_text()).get("band") or band
        routes = None
        rj = sdir / "routes.json"
        if rj.exists():
            routes = json.loads(rj.read_text())
        feat = features_from_pcb(pcb, band=band, routes=routes)
        (sdir / "features.json").write_text(json.dumps(feat, indent=2))
        n += 1
    return n


if __name__ == "__main__":
    print("annotated", annotate_samples(Path(__file__).resolve().parents[1] / "samples"))
