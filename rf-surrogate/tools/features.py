"""Cheap geometric + RF-physics features for samples and chains.

For gen-v2 samples, path metrics are taken from routes.json / board copper
injected by the generator (not leftover v1 stripped geometry).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kicad_pcb_parse import load_board


FEATURE_SCHEMA_VERSION = "rf-physics-v2.2-stage"

# Documented feature keys (schema). Geometry must match v2 copper when generator_version=v2.
FEATURE_SCHEMA = {
    "band": "str",
    "rf_path_length_mm": "float — total RF path length (through + stubs)",
    "bend_count": "int — direction-change bends along RF segments",
    "shuntC_via_min_mm": "float — min shunt-pad (C*) to GND-via distance",
    "shuntC_via_mean_mm": "float — mean C* to nearest GND via",
    "return_via_count_along_path": "int — GND vias within 3 mm of RF path",
    "return_via_min_mm": "float — min distance path→GND via",
    "return_via_mean_mm": "float — mean nearest-via distance sampled along path",
    "ground_pour_gap_under_rf": "float — proxy gap under RF (zone hole / broken GND)",
    "closest_LL_spacing_mm": "float — min inductor–inductor spacing",
    "stub_length_total_mm": "float — sum of stub / open-continuation lengths",
    "stub_count": "int",
    "Z_proxy_mean": "float — mean segment impedance proxy (50Ω ref width 0.3 mm)",
    "Z_proxy_std": "float",
    "Z_proxy_min": "float",
    "Z_proxy_max": "float",
    "inout_separation_mm": "float",
    "inductor_pair_min_mm": "float — alias closest_LL_spacing_mm",
    "inductor_pair_min_angle_deg": "float",
    "pa_to_match_mm": "float",
    "pour_gap_proxy": "float — legacy 0/1 broken-ground flag",
    "z50_width_rel_error": "float — |w-0.3|/0.3 on median width",
    "n_segments": "int",
    "n_vias": "int",
    "n_footprints": "int",
    "generator_version": "str",
    "features_from_v2_copper": "bool",
    "feature_schema_version": "str",
    # Reflection / impedance-step features (v2)
    "Z_step_count": "int — count of |ΔZ_proxy| jumps above threshold along RF path",
    "Z_step_largest_ohm": "float — max |ΔZ| between adjacent path samples",
    "Z_step_sum_abs_ohm": "float — sum |ΔZ| along path",
    "Gamma_step_sum_abs": "float — sum |Γ_step| from Z_i→Z_{i+1} vs 50Ω cascade steps",
    "Gamma_step_max_abs": "float — max |Γ_step|",
    "beta_l_145MHz": "float — electrical length βl (rad) of through path @ 145 MHz",
    "beta_l_435MHz": "float — electrical length βl (rad) of through path @ 435 MHz",
    "Z_step_pos_beta_l_145_mean": "float — mean βl position of large Z steps @ 145 MHz",
    "Z_step_pos_beta_l_435_mean": "float — mean βl position of large Z steps @ 435 MHz",
    "stub_beta_l_145MHz": "float — stub electrical length sum @ 145 MHz",
    "stub_beta_l_435MHz": "float — stub electrical length sum @ 435 MHz",
    "pad_Z_step_count": "int — Z jumps near part pads",
    "via_Z_step_count": "int — Z jumps near vias",
    "width_Z_step_count": "int — Z jumps from width changes",
    # Per-stage features (v2.2) — path split at midpoint (seg_left / seg_right)
    "stage_left_length_mm": "float — through length of left half-stage",
    "stage_right_length_mm": "float — through length of right half-stage",
    "stage_left_Z_proxy_mean": "float — mean Z_proxy on left stage segments",
    "stage_right_Z_proxy_mean": "float — mean Z_proxy on right stage segments",
    "stage_left_return_via_density": "float — GND vias / mm within 3 mm of left stage",
    "stage_right_return_via_density": "float — GND vias / mm within 3 mm of right stage",
    "pad_via_min_C_mm": "float — min C*-pad to nearest GND via",
    "pad_via_mean_C_mm": "float — mean C*-pad to nearest GND via",
    "pad_via_min_L_mm": "float — min L*-pad to nearest GND via",
    "pad_via_mean_L_mm": "float — mean L*-pad to nearest GND via",
    "pad_via_min_U_mm": "float — min U*-pad to nearest GND via",
    "pad_via_mean_U_mm": "float — mean U*-pad to nearest GND via",
    "pad_via_min_R_mm": "float — min R*-pad to nearest GND via",
    "pad_via_mean_R_mm": "float — mean R*-pad to nearest GND via",
}


def _dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _seg_len(s: dict) -> float:
    return math.hypot(float(s["x2"]) - float(s["x1"]), float(s["y2"]) - float(s["y1"]))


def _point_to_seg(px: float, py: float, s: dict) -> float:
    x1, y1, x2, y2 = float(s["x1"]), float(s["y1"]), float(s["x2"]), float(s["y2"])
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    if L2 < 1e-18:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / L2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _sample_path_points(segments: list[dict], n: int = 24) -> list[tuple[float, float]]:
    if not segments:
        return []
    lengths = [_seg_len(s) for s in segments]
    total = sum(lengths) or 1e-9
    pts: list[tuple[float, float]] = []
    for k in range(n):
        target = (k + 0.5) / n * total
        acc = 0.0
        for s, L in zip(segments, lengths):
            if acc + L >= target or s is segments[-1]:
                t = 0.0 if L < 1e-12 else (target - acc) / L
                t = max(0.0, min(1.0, t))
                pts.append(
                    (
                        float(s["x1"]) + t * (float(s["x2"]) - float(s["x1"])),
                        float(s["y1"]) + t * (float(s["y2"]) - float(s["y1"])),
                    )
                )
                break
            acc += L
    return pts


def _Z_proxy(width_mm: float, h_mm: float = 1.6, er: float = 4.4) -> float:
    """Crude microstrip Z0 proxy (Hammerstad-ish), ohms."""
    w = max(float(width_mm), 0.05)
    u = w / h_mm
    # Effective width / simplified closed form
    if u <= 1:
        z = (60.0 / math.sqrt(er)) * math.log(8.0 / u + 0.25 * u)
    else:
        z = (120.0 * math.pi / math.sqrt(er)) / (u + 1.393 + 0.667 * math.log(u + 1.444))
    return float(z)


C0_MM_S = 299792458000.0  # mm/s
ER_EFF_DEFAULT = 3.55  # FR4-ish microstrip effective er


def _beta_rad_per_mm(f_Hz: float, er_eff: float = ER_EFF_DEFAULT) -> float:
    """Propagation constant β (rad/mm) at frequency f."""
    lam_mm = C0_MM_S / (float(f_Hz) * math.sqrt(er_eff))
    return 2.0 * math.pi / max(lam_mm, 1e-12)


def _gamma_step(z_a: float, z_b: float, z0: float = 50.0) -> float:
    """Single-interface |Γ| between two real Z proxies (approx)."""
    # Cascade of two mismatches vs Z0: prefer interface reflection (Za-Zb)/(Za+Zb)
    za, zb = max(float(z_a), 1.0), max(float(z_b), 1.0)
    return abs((zb - za) / (zb + za + 1e-12))


def _ordered_through_polyline(through: list[dict]) -> list[dict]:
    """Return through segments in path order (greedy nearest-neighbour from leftmost)."""
    if not through:
        return []
    unused = list(through)
    # start at leftmost endpoint
    best_i, best_x, flip = 0, 1e99, False
    for i, s in enumerate(unused):
        for fl, x in ((False, float(s["x1"])), (True, float(s["x2"]))):
            if x < best_x:
                best_i, best_x, flip = i, x, fl
    ordered = []
    cur = unused.pop(best_i)
    if flip:
        cur = {
            **cur,
            "x1": cur["x2"],
            "y1": cur["y2"],
            "x2": cur["x1"],
            "y2": cur["y1"],
        }
    ordered.append(cur)
    tip = (float(cur["x2"]), float(cur["y2"]))
    while unused:
        j_best, d_best, flip_best = 0, 1e99, False
        for j, s in enumerate(unused):
            d1 = _dist(tip, (float(s["x1"]), float(s["y1"])))
            d2 = _dist(tip, (float(s["x2"]), float(s["y2"])))
            if d1 < d_best:
                j_best, d_best, flip_best = j, d1, False
            if d2 < d_best:
                j_best, d_best, flip_best = j, d2, True
        s = unused.pop(j_best)
        if flip_best:
            s = {
                **s,
                "x1": s["x2"],
                "y1": s["y2"],
                "x2": s["x1"],
                "y2": s["y1"],
            }
        ordered.append(s)
        tip = (float(s["x2"]), float(s["y2"]))
    return ordered


def stage_features_from_routes(
    through: list[dict],
    vias: list[dict],
    footprints: list | None = None,
    *,
    near_mm: float = 3.0,
) -> dict:
    """Per-stage length, Z_proxy, return-via density, and pad-to-via distances by part type."""
    ordered = _ordered_through_polyline(through)
    total = sum(_seg_len(s) for s in ordered)
    # Split by cumulative length at midpoint
    mid = 0.5 * total
    left, right = [], []
    acc = 0.0
    for s in ordered:
        L = _seg_len(s)
        if acc + 0.5 * L <= mid:
            left.append(s)
        else:
            right.append(s)
        acc += L
    if not left and ordered:
        left = ordered[: max(1, len(ordered) // 2)]
        right = ordered[len(left) :]
    if not right and ordered:
        right = ordered[len(ordered) // 2 :]
        left = ordered[: len(ordered) - len(right)] or ordered[:1]

    def _stage_len(segs):
        return float(sum(_seg_len(s) for s in segs))

    def _stage_z(segs):
        zs = [_Z_proxy(float(s.get("width") or 0.3)) for s in segs]
        return float(sum(zs) / len(zs)) if zs else None

    gnd_vias = [v for v in vias if str(v.get("net", "")).upper() in ("GND", "0") or v.get("net") == 0]
    if not gnd_vias:
        gnd_vias = list(vias)

    def _via_density(segs) -> float:
        L = _stage_len(segs)
        if L < 1e-6 or not segs:
            return 0.0
        n = 0
        for v in gnd_vias:
            dmin = min(_point_to_seg(float(v["x"]), float(v["y"]), s) for s in segs)
            if dmin <= near_mm:
                n += 1
        return float(n / L)

    # Pad-to-via distances by part type prefix
    fps = footprints or []
    by_type: dict[str, list[float]] = {"C": [], "L": [], "U": [], "R": []}
    for f in fps:
        ref = getattr(f, "ref", None) or ""
        prefix = ref[:1].upper() if ref else ""
        if prefix not in by_type:
            continue
        if not gnd_vias:
            by_type[prefix].append(999.0)
            continue
        d = min(math.hypot(float(f.x) - float(v["x"]), float(f.y) - float(v["y"])) for v in gnd_vias)
        by_type[prefix].append(d)

    out = {
        "stage_left_length_mm": _stage_len(left),
        "stage_right_length_mm": _stage_len(right),
        "stage_left_Z_proxy_mean": _stage_z(left),
        "stage_right_Z_proxy_mean": _stage_z(right),
        "stage_left_return_via_density": _via_density(left),
        "stage_right_return_via_density": _via_density(right),
    }
    for pref, key in (("C", "C"), ("L", "L"), ("U", "U"), ("R", "R")):
        vals = by_type[pref]
        out[f"pad_via_min_{key}_mm"] = float(min(vals)) if vals else None
        out[f"pad_via_mean_{key}_mm"] = float(sum(vals) / len(vals)) if vals else None
    return out


def stage_features_from_sample_dir(sdir: Path) -> dict:
    """Lightweight stage features from routes.json (+ optional placement); no heavy PCB parse."""
    routes = {}
    rj = sdir / "routes.json"
    if rj.exists():
        routes = json.loads(rj.read_text())
    segs = list(routes.get("segments") or [])
    through = [s for s in segs if s.get("kind") in (None, "through")]
    if not through:
        through = segs
    vias = list(routes.get("vias") or [])
    # Fake footprint list from placement moves if present
    class _F:
        def __init__(self, ref, x, y):
            self.ref = ref
            self.x = x
            self.y = y

    fps = []
    pj = sdir / "placement.json"
    if pj.exists():
        place = json.loads(pj.read_text())
        moves = place.get("moves_mm_deg") or {}
        for ref, mv in moves.items():
            if isinstance(mv, (list, tuple)) and len(mv) >= 2:
                fps.append(_F(ref, float(mv[0]), float(mv[1])))
            elif isinstance(mv, dict):
                fps.append(_F(ref, float(mv.get("x", 0)), float(mv.get("y", 0))))
    return stage_features_from_routes(through, vias, fps)


def reflection_features_from_path(
    through: list[dict],
    stubs: list[dict],
    vias: list[dict],
    footprints: list,
    *,
    er_eff: float = ER_EFF_DEFAULT,
    z_step_thr_ohm: float = 5.0,
    near_mm: float = 1.5,
) -> dict:
    """Impedance-step / electrical-length reflection features along RF path."""
    ordered = _ordered_through_polyline(through)
    # Sample Z along path at segment endpoints + midpoints; also width-change nodes
    samples: list[tuple[float, float, float, float]] = []  # s_mm, x, y, Z
    acc = 0.0
    for s in ordered:
        L = _seg_len(s)
        w = float(s.get("width") or 0.3)
        z = _Z_proxy(w)
        x1, y1 = float(s["x1"]), float(s["y1"])
        x2, y2 = float(s["x2"]), float(s["y2"])
        samples.append((acc, x1, y1, z))
        samples.append((acc + 0.5 * L, 0.5 * (x1 + x2), 0.5 * (y1 + y2), z))
        acc += L
        samples.append((acc, x2, y2, z))
    # Dedup nearly coincident samples
    cleaned: list[tuple[float, float, float, float]] = []
    for samp in samples:
        if not cleaned or abs(samp[0] - cleaned[-1][0]) > 1e-4 or abs(samp[3] - cleaned[-1][3]) > 0.5:
            cleaned.append(samp)
    samples = cleaned
    path_len = acc if ordered else 0.0

    # Inject pad / via local Z perturbations as virtual samples near path
    pad_pts = [(float(f.x), float(f.y)) for f in footprints] if footprints else []
    via_pts = [(float(v["x"]), float(v["y"])) for v in vias] if vias else []

    def _near_any(x, y, pts) -> bool:
        return any(math.hypot(x - px, y - py) <= near_mm for px, py in pts)

    # Perturb Z at samples near pads (lower Z / wider pad) and vias (via discontinuity)
    PAD_Z_FACTOR = 0.7
    VIA_Z_DELTA = 15.0  # ohm discontinuity proxy
    pert_samples: list[tuple[float, float, float, float]] = []
    for s_mm, x, y, z in samples:
        zz = z
        if _near_any(x, y, pad_pts):
            zz = z * PAD_Z_FACTOR
        if _near_any(x, y, via_pts):
            zz = zz + VIA_Z_DELTA
        pert_samples.append((s_mm, x, y, zz))
    samples = pert_samples

    dZ = []
    g_steps = []
    step_s = []  # arc length of steps
    pad_steps = 0
    via_steps = 0
    width_steps = 0
    for i in range(len(samples) - 1):
        s0, x0, y0, z0 = samples[i]
        s1, x1, y1, z1 = samples[i + 1]
        dz = abs(z1 - z0)
        if dz < 0.5:
            continue
        dZ.append(dz)
        g_steps.append(_gamma_step(z0, z1))
        mid_s = 0.5 * (s0 + s1)
        step_s.append(mid_s)
        mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        near_pad = _near_any(mx, my, pad_pts) or _near_any(x0, y0, pad_pts) or _near_any(x1, y1, pad_pts)
        near_via = _near_any(mx, my, via_pts) or _near_any(x0, y0, via_pts) or _near_any(x1, y1, via_pts)
        if near_pad:
            pad_steps += 1
        if near_via:
            via_steps += 1
        # width-driven: segment join with Z change not explained only by pad/via
        if dz >= z_step_thr_ohm and not near_pad and not near_via:
            width_steps += 1
    # Width-change steps from ordered segment geometry (independent of pad/via)
    for i in range(len(ordered) - 1):
        w0 = float(ordered[i].get("width") or 0.3)
        w1 = float(ordered[i + 1].get("width") or 0.3)
        if abs(_Z_proxy(w1) - _Z_proxy(w0)) >= z_step_thr_ohm:
            width_steps += 1

    large = [i for i, dz in enumerate(dZ) if dz >= z_step_thr_ohm]
    beta145 = _beta_rad_per_mm(145e6, er_eff)
    beta435 = _beta_rad_per_mm(435e6, er_eff)
    stub_len = sum(_seg_len(s) for s in stubs)

    def _mean_beta_pos(beta: float) -> float | None:
        if not large or path_len <= 0:
            return None
        return float(sum(beta * step_s[i] for i in large) / len(large))

    return {
        "Z_step_count": int(sum(1 for dz in dZ if dz >= z_step_thr_ohm)),
        "Z_step_largest_ohm": float(max(dZ)) if dZ else 0.0,
        "Z_step_sum_abs_ohm": float(sum(dZ)) if dZ else 0.0,
        "Gamma_step_sum_abs": float(sum(g_steps)) if g_steps else 0.0,
        "Gamma_step_max_abs": float(max(g_steps)) if g_steps else 0.0,
        "beta_l_145MHz": float(beta145 * path_len),
        "beta_l_435MHz": float(beta435 * path_len),
        "Z_step_pos_beta_l_145_mean": _mean_beta_pos(beta145),
        "Z_step_pos_beta_l_435_mean": _mean_beta_pos(beta435),
        "stub_beta_l_145MHz": float(beta145 * stub_len),
        "stub_beta_l_435MHz": float(beta435 * stub_len),
        "pad_Z_step_count": int(pad_steps),
        "via_Z_step_count": int(via_steps),
        "width_Z_step_count": int(width_steps),
    }


def features_from_pcb(
    pcb_path: Path,
    band: str = "UHF",
    routes: dict | None = None,
    placement: dict | None = None,
) -> dict:
    b = load_board(pcb_path)
    fps = [f for f in b.footprints if f.ref]
    by_ref = {f.ref: f for f in fps}
    Ls = [f for f in fps if f.ref.startswith("L")]
    Cs = [f for f in fps if f.ref.startswith("C")]
    Us = [f for f in fps if f.ref.startswith("U")]

    placement = placement or {}
    rr = placement.get("route_recipe") or {}
    gen_ver = placement.get("generator_version") or (placement.get("family") or {}).get("generator")

    # Prefer routes.json copper for v2 (matches EM metal); else board segments
    board_segs = list(b.segments or [])
    board_vias = list(b.vias or [])
    route_segs = list((routes or {}).get("segments") or [])
    route_vias = list((routes or {}).get("vias") or [])

    gen_s = str(gen_ver or "")
    route_gen = str((routes or {}).get("generator") or "")
    use_routes = bool(route_segs) and (
        gen_s.startswith("v2") or route_gen.startswith("v2") or route_gen in ("v21", "v2")
    )
    if use_routes:
        segments = route_segs
        vias = route_vias if route_vias else board_vias
        from_v2 = True
    else:
        segments = board_segs if board_segs else route_segs
        vias = board_vias if board_vias else route_vias
        from_v2 = bool(route_segs) and not board_segs

    through = [s for s in segments if s.get("kind") in (None, "through")]
    stubs = [s for s in segments if s.get("kind") == "stub_or_open"]
    if not through and segments:
        through = segments
        stubs = []

    path_len = sum(_seg_len(s) for s in through) + sum(_seg_len(s) for s in stubs)
    stub_len = sum(_seg_len(s) for s in stubs)
    stub_count = 0
    # count contiguous stub polylines roughly by gaps in stub list order
    if stubs:
        stub_count = 1
        for i in range(len(stubs) - 1):
            if _dist((stubs[i]["x2"], stubs[i]["y2"]), (stubs[i + 1]["x1"], stubs[i + 1]["y1"])) > 0.05:
                stub_count += 1
    # also from recipe
    if rr.get("add_stub") or rr.get("n_stubs"):
        stub_count = max(stub_count, int(rr.get("n_stubs") or 1))

    bends = 0
    by_net: dict = {}
    for s in through:
        by_net.setdefault(s.get("net", 0), []).append(s)
    for segs in by_net.values():
        for i in range(len(segs) - 1):
            a, c = segs[i], segs[i + 1]
            v1 = (float(a["x2"]) - float(a["x1"]), float(a["y2"]) - float(a["y1"]))
            v2 = (float(c["x2"]) - float(c["x1"]), float(c["y2"]) - float(c["y1"]))
            n1 = math.hypot(*v1) or 1
            n2 = math.hypot(*v2) or 1
            dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
            if dot < 0.95:
                bends += 1

    # shunt C to nearest via
    gnd_vias = [v for v in vias if str(v.get("net", "")).upper() in ("GND", "0") or v.get("net") == 0]
    if not gnd_vias:
        gnd_vias = list(vias)
    c_via = []
    for c in Cs:
        if not gnd_vias:
            c_via.append(999.0)
            continue
        c_via.append(min(math.hypot(c.x - float(v["x"]), c.y - float(v["y"])) for v in gnd_vias))

    # Return vias along RF path
    path_pts = _sample_path_points(through or segments, n=24)
    via_dists: list[float] = []
    return_count = 0
    for v in gnd_vias:
        if not (through or segments):
            break
        dmin = min(_point_to_seg(float(v["x"]), float(v["y"]), s) for s in (through or segments))
        if dmin <= 3.0:
            return_count += 1
        via_dists.append(dmin)
    along_dists = []
    for px, py in path_pts:
        if not gnd_vias:
            along_dists.append(999.0)
            continue
        along_dists.append(min(math.hypot(px - float(v["x"]), py - float(v["y"])) for v in gnd_vias))

    # inductor pairs
    L_pair_d = []
    L_pair_ang = []
    for i in range(len(Ls)):
        for j in range(i + 1, len(Ls)):
            L_pair_d.append(_dist((Ls[i].x, Ls[i].y), (Ls[j].x, Ls[j].y)))
            dang = abs((Ls[i].rot - Ls[j].rot) % 180)
            L_pair_ang.append(min(dang, 180 - dang))

    pa = Us[0] if Us else (fps[0] if fps else None)
    match_parts = Ls[:3] + Cs[:3]
    pa_match = 0.0
    if pa and match_parts:
        pa_match = min(_dist((pa.x, pa.y), (m.x, m.y)) for m in match_parts)

    if fps:
        xs = sorted(fps, key=lambda f: f.x)
        inout = abs(xs[-1].x - xs[0].x)
    else:
        inout = 0.0

    widths = [float(s["width"]) for s in segments if s.get("width")]
    w_err = 0.0
    z_vals = []
    if widths:
        med = sorted(widths)[len(widths) // 2]
        w_err = abs(med - 0.3) / 0.3
        z_vals = [_Z_proxy(w) for w in widths]

    broken = bool(rr.get("broken_ground"))
    # ground pour gap proxy: broken GND or large mean via distance
    pour_gap = 1.0 if broken else 0.0
    gap_under = 999.0 if broken else (float(sum(along_dists) / len(along_dists)) if along_dists else 999.0)
    if broken:
        gap_under = 999.0

    # Prefer recipe shunt offset when present (gen v2 annotated)
    shunt_min = min(c_via) if c_via else None
    if rr.get("shunt_via_offset_mm") is not None:
        shunt_min = float(rr["shunt_via_offset_mm"])

    closest_ll = min(L_pair_d) if L_pair_d else None

    refl = reflection_features_from_path(
        through or segments,
        stubs,
        vias,
        fps,
    )
    stage = stage_features_from_routes(through or segments, vias, fps)

    return {
        "band": band,
        "rf_path_length_mm": path_len,
        "bend_count": bends,
        "shuntC_via_min_mm": shunt_min,
        "shuntC_via_mean_mm": (sum(c_via) / len(c_via)) if c_via else None,
        "return_via_count_along_path": return_count,
        "return_via_min_mm": min(via_dists) if via_dists else None,
        "return_via_mean_mm": (sum(along_dists) / len(along_dists)) if along_dists else None,
        "ground_pour_gap_under_rf": gap_under,
        "closest_LL_spacing_mm": closest_ll,
        "stub_length_total_mm": stub_len,
        "stub_count": stub_count,
        "Z_proxy_mean": (sum(z_vals) / len(z_vals)) if z_vals else None,
        "Z_proxy_std": (
            math.sqrt(sum((z - sum(z_vals) / len(z_vals)) ** 2 for z in z_vals) / len(z_vals))
            if len(z_vals) > 1
            else 0.0
        )
        if z_vals
        else None,
        "Z_proxy_min": min(z_vals) if z_vals else None,
        "Z_proxy_max": max(z_vals) if z_vals else None,
        "inout_separation_mm": inout,
        "inductor_pair_min_mm": closest_ll,
        "inductor_pair_min_angle_deg": min(L_pair_ang) if L_pair_ang else None,
        "pa_to_match_mm": pa_match,
        "pour_gap_proxy": pour_gap,
        "z50_width_rel_error": w_err,
        "n_segments": len(segments),
        "n_vias": len(vias),
        "n_footprints": len(fps),
        "generator_version": gen_ver or ("v2" if from_v2 else None),
        "features_from_v2_copper": bool(use_routes or from_v2 or gen_ver == "v2"),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        **refl,
        **stage,
    }


def annotate_samples(samples_dir: Path, only_v2: bool = False) -> int:
    n = 0
    for sdir in sorted(samples_dir.iterdir()):
        if not sdir.is_dir():
            continue
        if only_v2 and "__v2_" not in sdir.name:
            continue
        pcb = sdir / "board.kicad_pcb"
        if not pcb.exists():
            continue
        band = "UHF"
        place = {}
        pj = sdir / "placement.json"
        if pj.exists():
            place = json.loads(pj.read_text())
            band = place.get("band") or band
        routes = None
        rj = sdir / "routes.json"
        if rj.exists():
            routes = json.loads(rj.read_text())
        feat = features_from_pcb(pcb, band=band, routes=routes, placement=place)
        if place.get("generator_version") == "v2" or (place.get("family") or {}).get("generator") == "v2":
            feat["generator_version"] = "v2"
            feat["features_from_v2_copper"] = True
        (sdir / "features.json").write_text(json.dumps(feat, indent=2))
        n += 1
    return n


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-only", action="store_true")
    ap.add_argument("--schema", action="store_true")
    args = ap.parse_args()
    if args.schema:
        print(json.dumps(FEATURE_SCHEMA, indent=2))
    else:
        print("annotated", annotate_samples(Path(__file__).resolve().parents[1] / "samples", only_v2=args.v2_only))
