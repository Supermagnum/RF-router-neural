#!/usr/bin/env python3
"""Build a netlist-aware placement graph from a .kicad_pcb file.

Pads already carry nets, so no separate netlist is required. Tracks and vias
are not used as graph inputs.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from board_components import kind_of
from kicad_pcb_parse import load_place_board

ROOT = Path(__file__).resolve().parents[1]

GND_RE = re.compile(r"(?i)(^|/)(gnd|agnd|dgnd|pgnd|vss|ground)([_/]|$)")
POWER_RE = re.compile(
    r"(?i)(^|/)(\+?\d+v\d*|\+\d+v|vcc|vdd|vin|vout|vbus|vbat|vbatt|\+batt|3v3|5v|1v8|1v2)([_/]|$)"
)
RF_CONN_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z])(sma|u\.?fl|ufl|coaxial|coax|antenna|mmcx)(?:[^A-Za-z]|$)"
)
CONTROL_NET_RE = re.compile(
    r"(?i)(clk|clock|mosi|miso|sck|cs\b|sda|scl|reset|enable|sw_ctrl|att_le|att_clk|att_data|i2s|gpio|irq)"
)
SKIP_CONN_RE = re.compile(r"(?i)(logo|silk|fiducial|mounting|testpoint|oshw)")
SERIES_KINDS = {"resistor", "inductor", "capacitor", "ferrite", "filter"}
RF_KINDS = {"filter", "connector", "ic", "transistor", "switch"}
RF_NET_RE = re.compile(r"(?i)(rf|ant|lna|\bpa\b|att|rfi|rfo| if |lo_)")
RF_VALUE_RE = re.compile(
    r"(?i)(lna|pa\b|atten|pe4312|sky13|grf|spf|saw|filter|sx12|adf|adl|bga|pga|lg77|gnss|rf)"
)


def net_class(name: str) -> str:
    n = name or ""
    if not n or n.startswith("unconnected"):
        return "none"
    if GND_RE.search(n.replace("-", "_")) or n.upper() in {"GND", "AGND", "DGND"}:
        return "gnd"
    if POWER_RE.search(n.replace(".", "v")):
        return "power"
    if n.startswith("+") or n.upper().startswith("VCC") or n.upper().startswith("VDD"):
        return "power"
    return "signal"


def is_rf_connector(part: dict) -> bool:
    blob = f"{part.get('reference','')} {part.get('value','')} {part.get('footprint','')}"
    if SKIP_CONN_RE.search(blob):
        return False
    kind = part.get("kind") or kind_of(part.get("reference") or "", part.get("footprint") or "", part.get("value") or "")
    if kind == "connector" and RF_CONN_RE.search(blob):
        return True
    if RF_CONN_RE.search(blob) and kind in ("connector", "other", None):
        return True
    return False


def _pad_key(ref: str, pad: dict) -> str:
    return f"{ref}.{pad.get('number')}"


def build_graph(pcb: Path, lock_refs: list[str] | None = None) -> dict[str, Any]:
    raw = load_place_board(pcb)
    lock_set = {r.upper() for r in (lock_refs or [])}
    parts = []
    for p in raw["parts"]:
        kind = kind_of(p["reference"], p["footprint"], p["value"]) or "other"
        ref = p.get("reference") or ""
        if kind in ("other", None) and ref.upper().startswith("IC"):
            kind = "ic"
        if kind in ("other", None) and ref.upper().startswith("FL"):
            kind = "filter"
        rec = dict(p)
        rec["kind"] = kind
        rec["locked"] = bool(p.get("locked") or (p.get("reference") or "").upper() in lock_set)
        rec["rf_connector"] = is_rf_connector(rec)
        rec["rf"] = False
        rec["chain_index"] = None
        parts.append(rec)

    by_ref = {p["reference"]: p for p in parts}
    net_pads: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for part in parts:
        for pad in part["pads"]:
            name = pad.get("net_name") or ""
            if not name or name.startswith("unconnected"):
                continue
            net_pads[name].append((part["reference"], pad))

    edges = []
    for name, members in net_pads.items():
        cls = net_class(name)
        fanout = len(members)
        if cls == "gnd":
            weight = 0.05
        elif cls == "power":
            weight = 0.15
        else:
            weight = 1.0 / max(1.0, math.log1p(fanout))
            if fanout > 12:
                weight *= 0.25
        # Connect unique part pairs on this net. High-fanout nets stay down-weighted.
        refs = []
        seen = set()
        for ref, pad in members:
            if ref not in seen:
                refs.append(ref)
                seen.add(ref)
        if cls == "gnd" and fanout > 8:
            # Do not connect every GND pad to every other GND pad.
            continue
        for i, a in enumerate(refs):
            for b in refs[i + 1 :]:
                edges.append(
                    {
                        "a": a,
                        "b": b,
                        "net": name,
                        "net_class": cls,
                        "fanout": fanout,
                        "weight": float(weight),
                    }
                )

    rf_info = mark_rf_chain(parts, net_pads)
    for part in parts:
        if part["reference"] in rf_info["rf_refs"]:
            part["rf"] = True
            part["chain_index"] = rf_info["order_index"].get(part["reference"])

    return {
        "pcb": str(pcb),
        "parts": parts,
        "edges": edges,
        "nets": {
            name: {
                "class": net_class(name),
                "fanout": len(members),
                "pads": [_pad_key(ref, pad) for ref, pad in members],
            }
            for name, members in net_pads.items()
        },
        "outline": raw["outline"],
        "keepouts": raw["keepouts"],
        "rf": rf_info,
        "n_parts": len(parts),
        "n_rf": len(rf_info["rf_refs"]),
        "lock_refs_config": list(lock_refs or []),
        "n_locked_flags": sum(1 for p in raw["parts"] if p.get("locked")),
    }


def mark_rf_chain(parts: list[dict], net_pads: dict[str, list[tuple[str, dict]]]) -> dict[str, Any]:
    by_ref = {p["reference"]: p for p in parts}
    pad_nets_of = {
        p["reference"]: {
            pad.get("net_name")
            for pad in p["pads"]
            if pad.get("net_name")
            and net_class(pad.get("net_name") or "") == "signal"
            and not CONTROL_NET_RE.search(pad.get("net_name") or "")
        }
        for p in parts
    }
    net_to_refs: dict[str, set[str]] = defaultdict(set)
    for name, members in net_pads.items():
        if net_class(name) != "signal":
            continue
        if CONTROL_NET_RE.search(name):
            continue
        for ref, _pad in members:
            net_to_refs[name].add(ref)

    starts = [p["reference"] for p in parts if p.get("rf_connector")]
    # If no named RF connector, start from SMA-like footprints already flagged,
    # else from pads whose net name contains RF/ANT.
    if not starts:
        for p in parts:
            nets = pad_nets_of.get(p["reference"]) or set()
            if any(re.search(r"(?i)(\brf\b|ant|lna|pa_)", n or "") for n in nets):
                if (p.get("kind") == "connector") or RF_CONN_RE.search(
                    f"{p.get('value','')} {p.get('footprint','')}"
                ):
                    starts.append(p["reference"])

    rf_refs: list[str] = []
    seen = set()
    order_index: dict[str, int] = {}
    queue = deque()
    for ref in starts:
        queue.append((ref, 0))
        seen.add(ref)

    def passable(ref: str) -> bool:
        part = by_ref[ref]
        kind = part.get("kind")
        if part.get("rf_connector"):
            return True
        if kind in SERIES_KINDS or kind in RF_KINDS:
            return True
        # Two-pad parts of unknown kind still pass RF.
        if int(part.get("n_pads") or 0) <= 3 and kind in ("other", "diode"):
            return True
        return False

    while queue:
        ref, dist = queue.popleft()
        rf_refs.append(ref)
        order_index[ref] = dist
        if not passable(ref) and ref not in starts:
            continue
        part = by_ref[ref]
        for net in pad_nets_of.get(ref) or []:
            if CONTROL_NET_RE.search(net or ""):
                continue
            members = net_to_refs.get(net) or set()
            # Stop flooding through a high-fanout digital net.
            if len(members) > 8:
                continue
            # Large digital ICs are endpoints: do not walk out through their other pins.
            if int(part.get("n_pads") or 0) >= 20 and ref not in starts and part.get("kind") == "ic":
                rf_like = bool(re.search(r"(?i)(rf|ant|lna|pa|att|rfi|rfo)", net or ""))
                if not rf_like and len(members) > 3:
                    continue
            for other in members:
                if other in seen:
                    continue
                op = by_ref[other]
                if op.get("kind") in ("mechanical",):
                    continue
                n_pads = int(op.get("n_pads") or 0)
                rf_net = bool(RF_NET_RE.search(net or ""))
                rf_val = bool(RF_VALUE_RE.search(f"{op.get('value','')} {op.get('footprint','')}"))
                series = op.get("kind") in SERIES_KINDS or n_pads <= 3
                rf_ic = op.get("kind") in ("ic", "transistor", "switch", "filter") and (rf_val or rf_net or n_pads <= 16)
                if n_pads > 32 and not op.get("rf_connector") and not rf_val:
                    continue
                if not (series or rf_ic or op.get("rf_connector") or rf_net):
                    continue
                seen.add(other)
                queue.append((other, dist + 1))

    keep = set()
    for ref in rf_refs:
        part = by_ref[ref]
        n_pads = int(part.get("n_pads") or 0)
        rf_val = bool(RF_VALUE_RE.search(f"{part.get('value','')} {part.get('footprint','')}"))
        if part.get("rf_connector"):
            keep.add(ref)
        elif part.get("kind") in SERIES_KINDS | {"filter"}:
            keep.add(ref)
        elif part.get("kind") in ("ic", "transistor", "switch") and (rf_val or n_pads <= 16):
            keep.add(ref)
        elif n_pads <= 3:
            keep.add(ref)
    keep.update(starts)

    chain = path_order(starts, keep, pad_nets_of, net_to_refs, by_ref)
    hops = nearest_rf_hops(chain, pad_nets_of, net_pads)
    return {
        "starts": starts,
        "rf_refs": chain,
        "order": chain,
        "order_index": {r: i for i, r in enumerate(chain)},
        "n_rf": len(chain),
        "hops": hops,
    }


def path_order(
    starts: list[str],
    keep: set[str],
    pad_nets_of: dict[str, set],
    net_to_refs: dict[str, set[str]],
    by_ref: dict[str, dict],
) -> list[str]:
    """Walk RF nets from the connectors and keep series order.

    Control nets are already excluded from pad_nets_of. High-fanout nets
    are not used as walk edges.
    """
    adj: dict[str, set[str]] = {r: set() for r in keep}
    for ref in keep:
        for net in pad_nets_of.get(ref) or []:
            members = [m for m in (net_to_refs.get(net) or set()) if m in keep]
            if len(members) > 8:
                continue
            for other in members:
                if other != ref:
                    adj[ref].add(other)
    order: list[str] = []
    seen: set[str] = set()

    def walk(start: str) -> None:
        stack = [start]
        while stack:
            ref = stack.pop()
            if ref in seen or ref not in keep:
                continue
            seen.add(ref)
            order.append(ref)
            nbrs = sorted(
                adj.get(ref) or [],
                key=lambda r: (
                    0 if (by_ref[r].get("kind") in SERIES_KINDS) else 1,
                    int(by_ref[r].get("n_pads") or 0),
                    r,
                ),
            )
            for nb in reversed(nbrs):
                if nb not in seen:
                    stack.append(nb)

    for start in starts:
        walk(start)
    for ref in sorted(keep):
        if ref not in seen:
            walk(ref)
    return order


def nearest_rf_hops(
    chain: list[str],
    pad_nets_of: dict[str, set],
    net_pads: dict[str, list[tuple[str, dict]]],
) -> list[list[str]]:
    """Pad-to-pad hops between RF parts that share a non-control signal net."""
    hops: list[list[str]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    chain_set = set(chain)
    pads_by_ref_net: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for name, members in net_pads.items():
        if net_class(name) != "signal":
            continue
        if CONTROL_NET_RE.search(name):
            continue
        for ref, pad in members:
            if ref in chain_set:
                pads_by_ref_net[(ref, name)].append(pad)
    for i, a in enumerate(chain):
        nets_a = pad_nets_of.get(a) or set()
        for b in chain[i + 1 :]:
            shared = nets_a & (pad_nets_of.get(b) or set())
            for net in shared:
                key = (a, b, net) if a < b else (b, a, net)
                if key in seen_pairs:
                    continue
                pads_a = pads_by_ref_net.get((a, net)) or []
                pads_b = pads_by_ref_net.get((b, net)) or []
                if not pads_a or not pads_b:
                    continue
                best = None
                best_d = 1e9
                for pa in pads_a:
                    for pb in pads_b:
                        d = math.hypot(
                            float(pa["x_mm"]) - float(pb["x_mm"]),
                            float(pa["y_mm"]) - float(pb["y_mm"]),
                        )
                        if d < best_d:
                            best_d = d
                            best = (f"{a}.{pa.get('number')}", f"{b}.{pb.get('number')}", net)
                if best:
                    seen_pairs.add(key)
                    hops.append([best[0], best[1], best[2]])
    return hops


def graph_to_jsonable(graph: dict) -> dict:
    out = dict(graph)
    # Keepouts can contain large polygons; keep a compact record.
    compact_keep = []
    for k in graph.get("keepouts") or []:
        compact_keep.append(
            {
                "name": k.get("name"),
                "layers": k.get("layers"),
                "n_outline_pts": k.get("n_outline_pts"),
            }
        )
    out["keepouts"] = compact_keep
    return out


def save_graph(graph: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph_to_jsonable(graph), indent=2) + "\n")


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("pcb", type=Path)
    ap.add_argument("--lock", nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    g = build_graph(args.pcb, lock_refs=args.lock)
    if args.out:
        save_graph(g, args.out)
    summary = {
        "pcb": str(args.pcb),
        "n_parts": g["n_parts"],
        "n_rf": g["n_rf"],
        "rf_starts": g["rf"]["starts"],
        "rf_order": g["rf"]["order"],
        "n_locked_flags": g["n_locked_flags"],
        "outline_area_mm2": (g.get("outline") or {}).get("area_mm2"),
        "n_cutouts": len((g.get("outline") or {}).get("cutouts") or []),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
