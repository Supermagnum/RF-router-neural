#!/usr/bin/env python3
"""gen-v2.2 topology prototype. Disabled unless --enable-gen-v22 is passed.

Writes samples/<id>/ with __v22_ in the id so the running campaign, which
only queues __v21_ samples, does not pick them up. Does not modify
generate_v2.py or campaign scripts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "gen"))
sys.path.insert(0, str(ROOT / "tools"))

from generate_v2 import (  # noqa: E402
    _polyline_length,
    _segments_sexpr,
    _through_path,
    _via_sexpr,
)
from geometry_records import (  # noqa: E402
    enrich_generated_sample,
    footprint_sexpr,
    rect_zone_sexpr,
)

SAMPLES = ROOT / "samples"
OUT_TAG = "v22"

# Topologies taken from the newly accepted source boards.
TOPOLOGIES = (
    "wilkinson_divider",  # PocketSDR div_4px2
    "directional_coupler",  # LimeRFE SWR / coupled sense line
    "diplexer",  # SatNOGS UHF+S, kv4p VHF/UHF split
    "balun",  # HackRF / mixer differential launch
    "saw_lc_hybrid",  # ADSBee SAW + LC, STS1 BPF
    "lna_filter_switch",  # HackRF One, STS1, kv4p cascade
    "pa_match_harmonic",  # LimeRFE PA, STS1 PA+LPF, HackRF TX
    "cm23_lna_chain",  # ULNA-Lband-2S build D, PocketSDR 1.2 GHz
)


def _seg(x1, y1, x2, y2, width, net, kind) -> dict:
    return {
        "x1": float(x1),
        "y1": float(y1),
        "x2": float(x2),
        "y2": float(y2),
        "width": float(width),
        "net": int(net),
        "kind": kind,
    }


def _poly_segs(pts, width, net, kind) -> list[dict]:
    out = []
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        if math.hypot(x2 - x1, y2 - y1) < 1e-4:
            continue
        out.append(_seg(x1, y1, x2, y2, width, net, kind))
    return out


def build_topology(name: str, rng: random.Random) -> dict:
    """Return through path plus topology copper, all inside the EM ROI."""
    x0, y0 = 86.0, 100.0
    length = rng.uniform(14.0, 22.0)
    width = rng.choice([0.25, 0.30, 0.40, 0.50])
    n_folds = rng.randint(0, 2)
    fold_amp = rng.uniform(0.0, 1.2) if n_folds else 0.0
    through = _through_path(
        rng,
        length_mm=length,
        length_scale=1.0,
        fold_amp_mm=fold_amp,
        n_folds=n_folds,
        y0=y0,
        x0=x0,
        open_gap=False,
    )
    x1 = through[-1][0]
    extras: list[tuple[list[tuple[float, float]], float, str]] = []
    band = "UHF"
    f0 = 435e6

    if name == "wilkinson_divider":
        # Two quarter-wave-like arms leaving the through midpoint and rejoining.
        mx = 0.5 * (x0 + x1)
        arm = rng.uniform(3.0, 5.5)
        extras.append(([(mx, y0), (mx, y0 + arm), (mx + 2.0, y0 + arm)], width * 0.7, "divider_arm"))
        extras.append(([(mx, y0), (mx, y0 - arm), (mx + 2.0, y0 - arm)], width * 0.7, "divider_arm"))
        # Isolation resistor pads represented by a short cross stub, not a DC short.
        extras.append(([(mx + 2.0, y0 + arm), (mx + 2.0, y0 + arm - 0.6)], 0.25, "divider_iso"))
        extras.append(([(mx + 2.0, y0 - arm), (mx + 2.0, y0 - arm + 0.6)], 0.25, "divider_iso"))
    elif name == "directional_coupler":
        gap = rng.uniform(0.25, 0.55)
        c0 = x0 + 2.0
        c1 = x1 - 2.0
        extras.append(([(c0, y0 + gap + width), (c1, y0 + gap + width)], width, "coupled_line"))
        extras.append(([(c0, y0 + gap + width), (c0, y0 + gap + width + 1.5)], width, "coupled_port"))
        extras.append(([(c1, y0 + gap + width), (c1, y0 + gap + width + 1.5)], width, "coupled_port"))
    elif name == "diplexer":
        mx = 0.5 * (x0 + x1)
        extras.append(([(mx - 2.0, y0), (mx - 2.0, y0 + 4.0), (mx + 0.5, y0 + 4.0)], width, "diplex_high"))
        extras.append(([(mx + 2.0, y0), (mx + 2.0, y0 - 3.5), (mx + 4.0, y0 - 3.5)], width * 1.2, "diplex_low"))
        band = "VHF+UHF"
    elif name == "balun":
        extras.append(([(x0 + 1.0, y0 + 0.8), (x1 - 1.0, y0 + 0.8)], width * 0.8, "balun_pair"))
        extras.append(([(x0 + 1.0, y0 - 0.8), (x1 - 1.0, y0 - 0.8)], width * 0.8, "balun_pair"))
    elif name == "saw_lc_hybrid":
        # Series SAW pad gap is NOT opened: keep DC through for the labeler.
        # LC shunt stubs sit beside the through path.
        for k, xx in enumerate((x0 + 4.0, x0 + 8.0, x0 + 12.0)):
            stub_l = 1.2 + 0.4 * k
            extras.append(([(xx, y0), (xx, y0 + stub_l)], 0.25, "lc_shunt"))
        extras.append(([(x0 + 6.0, y0), (x0 + 6.0, y0 - 2.2), (x0 + 9.0, y0 - 2.2)], width, "saw_bypass"))
    elif name == "lna_filter_switch":
        extras.append(([(x0 + 3.0, y0), (x0 + 3.0, y0 + 2.5)], 0.3, "lna_bias"))
        extras.append(([(x0 + 8.0, y0), (x0 + 8.0, y0 - 3.0), (x0 + 11.0, y0 - 3.0)], width, "filter_stub"))
        extras.append(([(x1 - 3.0, y0), (x1 - 3.0, y0 + 2.0), (x1 - 1.0, y0 + 2.0)], width, "switch_throw"))
    elif name == "pa_match_harmonic":
        extras.append(([(x1 - 5.0, y0), (x1 - 5.0, y0 + 3.2)], width, "pa_match"))
        # Harmonic trap stub, shorter than the fundamental stub.
        extras.append(([(x1 - 2.5, y0), (x1 - 2.5, y0 - 1.6)], 0.25, "harmonic_trap"))
        extras.append(([(x1 - 2.5, y0 - 1.6), (x1 - 1.2, y0 - 1.6)], 0.25, "harmonic_trap"))
    elif name == "cm23_lna_chain":
        band = "23cm"
        f0 = 1296e6
        width = 0.35  # narrower 50 ohm-ish line on FR-4 at 23 cm is not this, keep EM-visible
        extras.append(([(x0 + 4.0, y0), (x0 + 4.0, y0 + 1.8)], 0.2, "lna_match"))
        extras.append(([(x0 + 10.0, y0), (x0 + 10.0, y0 - 1.8)], 0.2, "lna_match"))
        extras.append(([(x0 + 7.0, y0), (x0 + 7.0, y0 + 2.4), (x0 + 9.0, y0 + 2.4)], 0.25, "interstage"))
    else:
        raise ValueError(name)

    return {
        "through": through,
        "extras": extras,
        "width": width,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "band": band,
        "f0_Hz": f0,
        "length_mm": _polyline_length(through),
    }


def topology_parts(topo: str, geo: dict, rng: random.Random) -> list[dict]:
    """Synthetic placed parts for a gen-v2.2 topology.

    These are generator records, not recovered source-board footprints.
    """
    x0, y0, x1 = geo["x0"], geo["y0"], geo["x1"]
    mx = 0.5 * (x0 + x1)
    rot = float(rng.choice([0.0, 90.0, 180.0, 270.0]))
    parts: list[dict] = []

    def add(ref, value, footprint, x, y, rotation, kind):
        parts.append(
            {
                "reference": ref,
                "value": value,
                "footprint": footprint,
                "x": float(x),
                "y": float(y),
                "rot": float(rotation),
                "kind": kind,
            }
        )

    add("J1", "SMA", "Connector_Coaxial:SMA_Amphenol_132289_EdgeMount", x0 - 1.2, y0, 0.0, "connector")
    add("J2", "SMA", "Connector_Coaxial:SMA_Amphenol_132289_EdgeMount", x1 + 1.2, y0, 180.0, "connector")
    if topo == "wilkinson_divider":
        add("R1", "100", "Resistor_SMD:R_0603_1608Metric", mx + 2.0, y0, 90.0, "resistor")
    elif topo == "directional_coupler":
        add("R1", "50", "Resistor_SMD:R_0603_1608Metric", x0 + 2.0, y0 + 2.4, 0.0, "resistor")
        add("R2", "50", "Resistor_SMD:R_0603_1608Metric", x1 - 2.0, y0 + 2.4, 0.0, "resistor")
    elif topo == "diplexer":
        add("L1", "12nH", "Inductor_SMD:L_0603_1608Metric", mx - 2.0, y0 + 4.0, rot, "inductor")
        add("C1", "3.3pF", "Capacitor_SMD:C_0603_1608Metric", mx + 2.0, y0 - 3.5, rot, "capacitor")
    elif topo == "balun":
        add("L1", "18nH", "Inductor_SMD:L_0603_1608Metric", mx, y0 + 0.8, 0.0, "inductor")
        add("L2", "18nH", "Inductor_SMD:L_0603_1608Metric", mx, y0 - 0.8, 0.0, "inductor")
    elif topo == "saw_lc_hybrid":
        add("FL1", "SAW", "Filter:SAW_Generic", x0 + 6.0, y0, 0.0, "filter")
        add("L1", "8.2nH", "Inductor_SMD:L_0402_1005Metric", x0 + 4.0, y0 + 1.2, 90.0, "inductor")
        add("C1", "2.7pF", "Capacitor_SMD:C_0402_1005Metric", x0 + 8.0, y0 + 1.6, 90.0, "capacitor")
        add("C2", "1.8pF", "Capacitor_SMD:C_0402_1005Metric", x0 + 12.0, y0 + 2.0, 90.0, "capacitor")
    elif topo == "lna_filter_switch":
        add("U1", "LNA", "Package_DFN_QFN:QFN-16-1EP_3x3mm_P0.5mm", x0 + 3.0, y0 + 2.5, rot, "ic")
        add("FL1", "BPF", "Filter:BPF_Generic", x0 + 8.0, y0 - 3.0, 0.0, "filter")
        add("U2", "SW", "Package_DFN_QFN:DFN-8-1EP_2x2mm_P0.5mm", x1 - 3.0, y0 + 2.0, 0.0, "switch")
    elif topo == "pa_match_harmonic":
        add("U1", "PA", "Package_DFN_QFN:QFN-16-1EP_3x3mm_P0.5mm", x1 - 6.5, y0, 0.0, "ic")
        add("L1", "6.8nH", "Inductor_SMD:L_0402_1005Metric", x1 - 5.0, y0 + 3.2, 90.0, "inductor")
        add("C1", "1.5pF", "Capacitor_SMD:C_0402_1005Metric", x1 - 2.5, y0 - 1.6, 0.0, "capacitor")
    elif topo == "cm23_lna_chain":
        add("U1", "LNA", "Package_DFN_QFN:QFN-16-1EP_3x3mm_P0.5mm", x0 + 7.0, y0 + 2.4, rot, "ic")
        add("L1", "2.2nH", "Inductor_SMD:L_0402_1005Metric", x0 + 4.0, y0 + 1.8, 90.0, "inductor")
        add("C1", "0.8pF", "Capacitor_SMD:C_0402_1005Metric", x0 + 10.0, y0 - 1.8, 90.0, "capacitor")
    return parts


def write_sample(topo: str, idx: int, seed: int, samples_root: Path | None = None) -> dict:
    rng = random.Random(seed)
    geo = build_topology(topo, rng)
    sid = f"genv22_{topo}__v22_{idx}__{uuid.uuid4().hex[:8]}"
    root = Path(samples_root) if samples_root is not None else SAMPLES
    sdir = root / sid
    sdir.mkdir(parents=True, exist_ok=False)
    rf_net, gnd_net = 1, 2
    body = _segments_sexpr(geo["through"], width=geo["width"], net_id=rf_net)
    segs = _poly_segs(geo["through"], geo["width"], rf_net, "through")
    for pts, w, kind in geo["extras"]:
        body += _segments_sexpr(pts, width=w, net_id=rf_net)
        segs.extend(_poly_segs(pts, w, rf_net, kind))
    vias = []
    for i, (x, y) in enumerate(geo["through"][:: max(1, len(geo["through"]) // 4)]):
        vx, vy = x + 0.6, y + 0.6
        body += _via_sexpr(vx, vy, gnd_net)
        vias.append({"x": vx, "y": vy, "net": "GND"})
    parts = topology_parts(topo, geo, rng)
    for part in parts:
        body += footprint_sexpr(
            reference=part["reference"],
            value=part["value"],
            footprint=part["footprint"],
            x=part["x"],
            y=part["y"],
            rot=part["rot"],
        )
    zone_margin = 4.0
    body += rect_zone_sexpr(
        x0=geo["x0"] - zone_margin,
        y0=geo["y0"] - zone_margin,
        x1=geo["x1"] + zone_margin,
        y1=geo["y0"] + zone_margin,
        net_id=gnd_net,
        net_name="GND",
        layer="B.Cu",
        name="gnd_pour",
    )
    pcb = (
        '(kicad_pcb (version 20240108) (generator "rf-surrogate-v22")\n'
        "  (general (thickness 1.6))\n"
        '  (paper "A4")\n'
        '  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))\n'
        f'  (net 0 "") (net {rf_net} "RF") (net {gnd_net} "GND")\n'
        + body
        + ")\n"
    )
    (sdir / "board.kicad_pcb").write_text(pcb)
    routes = {
        "segments": segs,
        "traces": segs,
        "vias": vias,
        "generator": OUT_TAG,
        "topology": topo,
        "through_path": {
            "x0": geo["x0"],
            "y0": geo["y0"],
            "x1": geo["x1"],
            "open_trace_gap": False,
        },
    }
    (sdir / "routes.json").write_text(json.dumps(routes, indent=2))
    placement = {
        "family": {
            "repo": "gen-v2.2",
            "chain": topo,
            "generator": OUT_TAG,
            "tag": f"v22_{topo}_{idx}",
        },
        "route_recipe": {
            "width_mm": geo["width"],
            "topology": topo,
            "route_length_mm": geo["length_mm"],
            "n_segments": len(segs),
            "open_trace_gap": False,
        },
        "band": geo["band"],
        "generator_version": "v2.2",
        "parts_tag": "ideal-parts",
        "stackup_source": "default_FR-4",
        "moves_mm_deg": {},
    }
    (sdir / "placement.json").write_text(json.dumps(placement, indent=2))
    (sdir / "sim.json").write_text(
        json.dumps(
            {
                "solver": "pending-openems-embed-v2.2",
                "openEMS": False,
                "labels": {"f0_Hz": geo["f0_Hz"]},
                "parts_tag": "ideal-parts",
                "generator_version": "v2.2",
            },
            indent=2,
        )
    )
    feat = {
        "band": geo["band"],
        "rf_path_length_mm": geo["length_mm"],
        "stub_count": len(geo["extras"]),
        "stub_length_total_mm": sum(_polyline_length(pts) for pts, _, _ in geo["extras"]),
        "n_segments": len(segs),
        "n_vias": len(vias),
        "width_mm": geo["width"],
        "topology": topo,
        "generator_version": "v2.2",
        "inout_separation_mm": abs(geo["x1"] - geo["x0"]),
    }
    (sdir / "features.json").write_text(json.dumps(feat, indent=2))
    enrich_generated_sample(sdir, source_pcb=None, restore_zones=False)
    meta = {"id": sid, "topology": topo, "generator": OUT_TAG, "seed": seed}
    (sdir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def generate_smoke(n: int = 25, seed: int = 22, samples_root: Path | None = None) -> list[dict]:
    out = []
    for i in range(n):
        topo = TOPOLOGIES[i % len(TOPOLOGIES)]
        out.append(write_sample(topo, i, seed + 17 * i, samples_root=samples_root))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="gen v2.2 topology prototype (flag gated)")
    ap.add_argument("--enable-gen-v22", action="store_true", help="Required to generate")
    ap.add_argument("--n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=22)
    ap.add_argument("--samples-root", type=Path, default=None, help="Optional output root; default is samples/")
    args = ap.parse_args()
    if not args.enable_gen_v22:
        raise SystemExit("gen-v2.2 is disabled. Pass --enable-gen-v22 to prototype samples.")
    metas = generate_smoke(n=args.n, seed=args.seed, samples_root=args.samples_root)
    print(json.dumps({"n": len(metas), "ids": [m["id"] for m in metas]}, indent=2))


if __name__ == "__main__":
    main()
