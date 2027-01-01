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
from kicad_pcb_parse import _find_all, _net_id, _prop, collect_nets, load_place_board, parse_pcb_text

ROOT = Path(__file__).resolve().parents[1]

GND_RE = re.compile(r"(?i)(^|/)(gnd|agnd|dgnd|pgnd|vss|ground)([_/]|$)")
POWER_RE = re.compile(
    r"(?i)(^|/)(\+?\d+v\d*|\+\d+v|vcc|vdd|vin|vout|vbus|vbat|vbatt|\+batt|3v3|5v|1v8|1v2)([_/]|$)"
)
RF_CONN_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z])(sma|u\.?fl|ufl|coaxial|coax|antenna|mmcx|n-50|n_50)(?:[^A-Za-z0-9]|$)"
)
CONTROL_NET_RE = re.compile(
    r"(?i)(clk|clock|mosi|miso|sck|cs\b|sda|scl|reset|enable|sw_ctrl|att_le|"
    r"att_clk|att_data|i2s|gpio|irq|band_sel|tr_sw|pa_en|ptt|ant_sw|nss|"
    r"dio[0-9_]|spi_|v_en|v\{en|rf_on|tcxo|temp|vswr|wakeup|rxd|txd|"
    r"i_in|i_out|q_in|q_out|vcc|v\{cc|pup)"
)
INTERNAL_RF_NET_RE = re.compile(
    r"(?i)(-C1\)|_C1\)|P\{slash\}S|P/S|V_\{?EN|V_EN|Q\d+-D\)|Q\d+-G\))"
)
RF_ANT_NET_RE = re.compile(r"(?i)(rf[-_ ]?ant|antenna)")
SUPPLY_NET_RE = re.compile(r"(?i)((^|/)VR_|VBAT|VREG|AVDD|DVDD|VANA|VDIG)")
SKIP_CONN_RE = re.compile(r"(?i)(logo|silk|fiducial|mounting|testpoint|oshw)")
SERIES_KINDS = {"resistor", "inductor", "capacitor", "ferrite", "filter"}
RF_KINDS = {"filter", "connector", "ic", "transistor", "switch"}
RF_NET_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])(rf|ant|antenna|lna|pa|att|atten|rfi|rfo|if|lo)(?:\d+)?(?:[^A-Za-z0-9]|$)"
)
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
    if SUPPLY_NET_RE.search(n):
        return "power"
    return "signal"


def is_blocked_net(name: str, extra: set[str] | None = None) -> bool:
    n = name or ""
    if not n or n.startswith("unconnected"):
        return True
    cls = net_class(n)
    if cls in ("gnd", "power", "none"):
        return True
    if CONTROL_NET_RE.search(n) or INTERNAL_RF_NET_RE.search(n):
        return True
    if extra and n in extra:
        return True
    return False


DIODE_SMA_RE = re.compile(r"(?i)(?:^|[:\\/_-])D_SM[A-C](?:$|[^A-Za-z0-9])")


def is_rf_connector(part: dict) -> bool:
    blob = f"{part.get('reference','')} {part.get('value','')} {part.get('footprint','')}"
    if SKIP_CONN_RE.search(blob):
        return False
    kind = part.get("kind") or kind_of(part.get("reference") or "", part.get("footprint") or "", part.get("value") or "")
    n_pads = int(part.get("n_pads") or len(part.get("pads") or []))
    footprint = str(part.get("footprint") or "")
    ref = str(part.get("reference") or "")
    # D_SMA is a diode package, not an SMA coax connector. Artwork with no pads
    # cannot start an RF chain.
    if kind == "diode" or ref.upper().startswith("D") or DIODE_SMA_RE.search(footprint) or DIODE_SMA_RE.search(blob):
        return False
    if n_pads <= 0:
        return False
    nets = [pad.get("net_name") or "" for pad in (part.get("pads") or [])]
    named_ant = any(RF_ANT_NET_RE.search(n) for n in nets)
    # Match coax on the footprint or reference. A long module description can
    # mention antenna leads without making a 70-pad socket an RF connector.
    coax_blob = f"{part.get('reference','')} {part.get('footprint','')}"
    if n_pads < 20:
        coax_blob = blob
    coax = bool(RF_CONN_RE.search(coax_blob))
    is_conn = kind == "connector" or ref.upper().startswith("J")
    # Large digital module headers are not RF starts, even if a pin is named ANT_SW.
    if is_conn and n_pads >= 20 and not coax and not named_ant:
        return False
    if is_conn and (coax or named_ant):
        return True
    if coax and kind in ("connector", "other", None):
        return True
    return False


def _pad_key(ref: str, pad: dict) -> str:
    return f"{ref}.{pad.get('number')}"


def load_board_vias(pcb: Path) -> list[dict[str, Any]]:
    """Copper vias used only for placement collision, not as a routing input."""
    text = Path(pcb).read_text(encoding="utf-8", errors="replace")
    if "(footprint " not in text and "(module " in text:
        text = text.replace("(module ", "(footprint ")
    tree = parse_pcb_text(text)
    nets, name_to_id = collect_nets(tree)
    vias = []
    for v in _find_all(tree, "via"):
        at = next((c for c in v[1:] if isinstance(c, list) and c and c[0] == "at"), None)
        if not at:
            continue
        nid = _net_id(v, name_to_id=name_to_id, nets=nets)
        size_raw = _prop(v, "size", 0)
        drill_raw = _prop(v, "drill", 0)
        vias.append(
            {
                "x": float(at[1]),
                "y": float(at[2]),
                "size": float(size_raw if size_raw is not None else 0.6),
                "drill": float(drill_raw if drill_raw is not None else 0.3),
                "net": nets.get(nid, ""),
            }
        )
    return vias


def _arc_points(x1: float, y1: float, xm: float, ym: float, x2: float, y2: float, n: int = 6) -> list[tuple[float, float]]:
    """Sample a circular arc given start, mid and end. Falls back to the chord."""
    d = 2.0 * (x1 * (ym - y2) + xm * (y2 - y1) + x2 * (y1 - ym))
    if abs(d) < 1e-12:
        return [(x1, y1), (x2, y2)]
    ux = ((x1 * x1 + y1 * y1) * (ym - y2) + (xm * xm + ym * ym) * (y2 - y1) + (x2 * x2 + y2 * y2) * (y1 - ym)) / d
    uy = ((x1 * x1 + y1 * y1) * (x2 - xm) + (xm * xm + ym * ym) * (x1 - x2) + (x2 * x2 + y2 * y2) * (xm - x1)) / d
    a0 = math.atan2(y1 - uy, x1 - ux)
    am = math.atan2(ym - uy, xm - ux)
    a1 = math.atan2(y2 - uy, x2 - ux)
    # Walk from start to end through the mid angle.
    def _norm(a: float) -> float:
        while a <= -math.pi:
            a += 2.0 * math.pi
        while a > math.pi:
            a -= 2.0 * math.pi
        return a

    sweep_mid = _norm(am - a0)
    sweep_end = _norm(a1 - a0)
    if sweep_mid * sweep_end < 0.0 or abs(sweep_mid) > abs(sweep_end):
        if sweep_end > 0.0:
            sweep_end -= 2.0 * math.pi
        else:
            sweep_end += 2.0 * math.pi
    pts = []
    for i in range(n + 1):
        a = a0 + sweep_end * (i / n)
        r = math.hypot(x1 - ux, y1 - uy)
        pts.append((ux + r * math.cos(a), uy + r * math.sin(a)))
    return pts


def load_board_tracks(pcb: Path) -> list[dict[str, Any]]:
    """Existing copper segments and arcs, used only for placement collision."""
    text = Path(pcb).read_text(encoding="utf-8", errors="replace")
    if "(footprint " not in text and "(module " in text:
        text = text.replace("(module ", "(footprint ")
    tree = parse_pcb_text(text)
    nets, name_to_id = collect_nets(tree)
    tracks = []

    def _add(x1, y1, x2, y2, width, layer, net):
        tracks.append(
            {
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "width": float(width or 0.2),
                "layer": str(layer or "F.Cu"),
                "net": net,
            }
        )

    for s in _find_all(tree, "segment"):
        st = next((c for c in s[1:] if isinstance(c, list) and c and c[0] == "start"), None)
        en = next((c for c in s[1:] if isinstance(c, list) and c and c[0] == "end"), None)
        if not st or not en:
            continue
        nid = _net_id(s, name_to_id=name_to_id, nets=nets)
        layer = str(_prop(s, "layer", "") or "F.Cu")
        width = float(_prop(s, "width", 0) or 0.2)
        _add(st[1], st[2], en[1], en[2], width, layer, nets.get(nid, ""))
    for a in _find_all(tree, "arc"):
        st = next((c for c in a[1:] if isinstance(c, list) and c and c[0] == "start"), None)
        md = next((c for c in a[1:] if isinstance(c, list) and c and c[0] == "mid"), None)
        en = next((c for c in a[1:] if isinstance(c, list) and c and c[0] == "end"), None)
        if not st or not md or not en:
            continue
        nid = _net_id(a, name_to_id=name_to_id, nets=nets)
        layer = str(_prop(a, "layer", "") or "F.Cu")
        width = float(_prop(a, "width", 0) or 0.2)
        pts = _arc_points(float(st[1]), float(st[2]), float(md[1]), float(md[2]), float(en[1]), float(en[2]))
        for i in range(len(pts) - 1):
            _add(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], width, layer, nets.get(nid, ""))
    return tracks


def load_net_clearances(pcb: Path) -> dict[str, float]:
    """Net name to class clearance from the sibling project file."""
    pro = Path(pcb).with_suffix(".kicad_pro")
    out: dict[str, float] = {"*": 0.1}
    if not pro.exists():
        return out
    try:
        data = json.loads(pro.read_text(encoding="utf-8"))
    except Exception:
        return out
    classes = ((data.get("net_settings") or {}).get("classes") or [])
    by_class = {"Default": 0.1}
    for rec in classes:
        by_class[str(rec.get("name") or "Default")] = float(rec.get("clearance") or 0.1)
    out["*"] = float(by_class.get("Default", 0.1))
    assigned = (data.get("net_settings") or {}).get("netclass_assignments") or {}
    for net, names in assigned.items():
        if isinstance(names, list) and names:
            out[str(net)] = float(by_class.get(str(names[0]), out["*"]))
        elif isinstance(names, str):
            out[str(net)] = float(by_class.get(names, out["*"]))
    patterns = (data.get("net_settings") or {}).get("netclass_patterns") or []
    out["_patterns"] = patterns  # type: ignore[assignment]
    out["_classes"] = by_class  # type: ignore[assignment]
    return out


def clearance_for_net(table: dict, net: str) -> float:
    if net in table and not str(net).startswith("_"):
        return float(table[net])
    patterns = table.get("_patterns") or []
    classes = table.get("_classes") or {}
    matched = None
    for rec in patterns:
        pat = str(rec.get("pattern") or "")
        cls = str(rec.get("netclass") or "")
        if not pat:
            continue
        try:
            if re.search(pat, net or ""):
                matched = float(classes.get(cls, table.get("*", 0.1)))
        except re.error:
            continue
    if matched is not None:
        return matched
    return float(table.get("*", 0.1))


def load_hole_clearance(pcb: Path) -> float:
    pro = Path(pcb).with_suffix(".kicad_pro")
    if not pro.exists():
        return 0.2
    try:
        data = json.loads(pro.read_text(encoding="utf-8"))
    except Exception:
        return 0.2
    rules = ((data.get("board") or {}).get("design_settings") or {}).get("rules") or {}
    return float(rules.get("min_hole_clearance") or 0.2)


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
        "vias": load_board_vias(pcb),
        "tracks": load_board_tracks(pcb),
        "net_clearance_mm": load_net_clearances(pcb),
        "hole_clearance_mm": load_hole_clearance(pcb),
    }


def _pad_id(ref: str, pad: dict, idx: int) -> str:
    num = pad.get("number")
    if num is None or str(num) == "":
        return f"{ref}.#{idx}"
    return f"{ref}.{num}"


def _open_pad_indexes(part: dict, extra: set[str] | None = None) -> list[int]:
    out = []
    for i, pad in enumerate(part.get("pads") or []):
        if not is_blocked_net(pad.get("net_name") or "", extra):
            out.append(i)
    return out


def _is_shunt_part(part: dict, extra: set[str] | None = None) -> bool:
    pads = part.get("pads") or []
    if len(pads) != 2:
        return False
    open_idxs = _open_pad_indexes(part, extra)
    return len(open_idxs) == 1


def _is_series_passive(part: dict, extra: set[str] | None = None) -> bool:
    pads = part.get("pads") or []
    if len(pads) != 2:
        return False
    return len(_open_pad_indexes(part, extra)) == 2


def bias_only_nets(parts: list[dict], pads_on_net: dict[str, list[tuple[str, int, dict]]]) -> set[str]:
    """Passive-only bias nodes fed from a supply, with no RF device pad."""
    by_ref = {p["reference"]: p for p in parts}
    extra: set[str] = set()
    rf_kinds = {"ic", "filter", "switch", "connector"}
    for name, members in pads_on_net.items():
        if is_blocked_net(name):
            continue
        has_supply_feed = False
        has_rf_device = False
        only_two_pad = True
        for ref, idx, _pad in members:
            part = by_ref[ref]
            kind = part.get("kind") or ""
            pads = part.get("pads") or []
            if kind in rf_kinds or part.get("rf_connector") or len(pads) > 2:
                has_rf_device = True
            if len(pads) != 2:
                only_two_pad = False
            elif idx in (0, 1):
                other = pads[1 - idx]
                oname = other.get("net_name") or ""
                if net_class(oname) == "power" or SUPPLY_NET_RE.search(oname or ""):
                    has_supply_feed = True
        if has_supply_feed and not has_rf_device and only_two_pad:
            extra.add(name)
    return extra


def _is_bias_transistor(part: dict) -> bool:
    if (part.get("kind") or "") != "transistor":
        return False
    nets = [pad.get("net_name") or "" for pad in part.get("pads") or []]
    has_gnd = any(net_class(n) == "gnd" for n in nets)
    has_ctrl = any(CONTROL_NET_RE.search(n or "") for n in nets)
    has_power = any(net_class(n) == "power" for n in nets)
    return has_gnd or has_ctrl or has_power


def mark_rf_chain(parts: list[dict], net_pads: dict[str, list[tuple[str, dict]]]) -> dict[str, Any]:
    """Walk RF chains through series parts, switches, filters, attenuators and amplifiers.

    GND, supply, bias and control nets are never used as chain links. Two-pad
    parts with one grounded or supply pad are recorded as shunts on a chain node.
    """
    by_ref = {p["reference"]: p for p in parts}
    pads_on_net: dict[str, list[tuple[str, int, dict]]] = defaultdict(list)
    for part in parts:
        for i, pad in enumerate(part.get("pads") or []):
            name = pad.get("net_name") or ""
            if name:
                pads_on_net[name].append((part["reference"], i, pad))

    extra_blocked = bias_only_nets(parts, pads_on_net)

    def blocked(name: str) -> bool:
        return is_blocked_net(name, extra_blocked)

    starts = [p["reference"] for p in parts if p.get("rf_connector")]
    if not starts:
        for p in parts:
            nets = [pad.get("net_name") or "" for pad in p.get("pads") or []]
            if any(RF_ANT_NET_RE.search(n) or RF_NET_RE.search(n) for n in nets):
                if is_rf_connector(p) or p.get("kind") == "connector":
                    starts.append(p["reference"])

    chain: list[str] = []
    seen_ref: set[str] = set()
    seen_pad: set[tuple[str, int]] = set()
    queue: deque[tuple[str, int]] = deque()
    links: list[dict[str, str]] = []
    shunts: list[dict[str, str]] = []
    reasons: dict[str, str] = {}

    def add_chain(ref: str, reason: str) -> None:
        if ref not in seen_ref:
            seen_ref.add(ref)
            chain.append(ref)
            reasons[ref] = reason

    for ref in starts:
        part = by_ref[ref]
        add_chain(ref, "RF connector")
        for i, pad in enumerate(part.get("pads") or []):
            if not blocked(pad.get("net_name") or ""):
                queue.append((ref, i))

    while queue:
        ref, idx = queue.popleft()
        if (ref, idx) in seen_pad:
            continue
        seen_pad.add((ref, idx))
        pad = by_ref[ref]["pads"][idx]
        net = pad.get("net_name") or ""
        if blocked(net):
            continue
        for oref, oidx, opad in pads_on_net.get(net) or []:
            if oref == ref:
                continue
            op = by_ref[oref]
            if op.get("kind") == "mechanical":
                continue
            # A net that also lands on a bias transistor is not an RF chain link.
            if any(_is_bias_transistor(by_ref[mref]) for mref, _mi, _mp in (pads_on_net.get(net) or [])):
                continue
            if _is_shunt_part(op, extra_blocked):
                shunts.append(
                    {
                        "ref": oref,
                        "node": f"{ref}.{pad.get('number')}",
                        "net": net,
                        "reason": "shunt or decoupling on chain node",
                    }
                )
                # Bias tees sit on a passive-only supply node next to the shunt.
                for spad in op.get("pads") or []:
                    snet = spad.get("net_name") or ""
                    if snet not in extra_blocked:
                        continue
                    for bref, bidx, bpad in pads_on_net.get(snet) or []:
                        if bref == oref:
                            continue
                        bp = by_ref[bref]
                        if _is_shunt_part(bp, extra_blocked) or (
                            len(bp.get("pads") or []) == 2
                            and any(
                                net_class(x.get("net_name") or "") == "power"
                                for x in bp.get("pads") or []
                            )
                        ):
                            shunts.append(
                                {
                                    "ref": bref,
                                    "node": f"{oref}.{spad.get('number')}",
                                    "net": snet,
                                    "reason": "bias part on supply node next to chain shunt",
                                }
                            )
                continue
            if _is_bias_transistor(op):
                continue
            if _is_series_passive(op, extra_blocked):
                add_chain(oref, "series part on RF net " + net)
                links.append(
                    {
                        "a": _pad_id(ref, pad, idx),
                        "net": net,
                        "b": _pad_id(oref, opad, oidx),
                    }
                )
                other = 1 - oidx if len(op.get("pads") or []) == 2 else None
                if other is not None and (oref, other) not in seen_pad:
                    queue.append((oref, other))
                continue
            open_idxs = _open_pad_indexes(op, extra_blocked)
            if oidx not in open_idxs:
                continue
            kind = op.get("kind") or ""
            if kind in ("ic", "filter", "switch", "connector") or op.get("rf_connector") or len(open_idxs) >= 2:
                role = {
                    "filter": "filter",
                    "switch": "switch",
                    "connector": "connector",
                    "ic": "switch, attenuator, amplifier or radio IC",
                }.get(kind, "multi-port RF part")
                add_chain(oref, role + " on RF net " + net)
                links.append(
                    {
                        "a": _pad_id(ref, pad, idx),
                        "net": net,
                        "b": _pad_id(oref, opad, oidx),
                    }
                )
                for k in open_idxs:
                    if (oref, k) not in seen_pad:
                        queue.append((oref, k))

    hops = chain_hops(chain, links, by_ref, pads_on_net)
    shunt_refs = []
    seen_sh = set()
    for rec in shunts:
        if rec["ref"] not in seen_sh:
            seen_sh.add(rec["ref"])
            shunt_refs.append(rec["ref"])
    return {
        "starts": starts,
        "rf_refs": chain,
        "order": chain,
        "order_index": {r: i for i, r in enumerate(chain)},
        "n_rf": len(chain),
        "hops": hops,
        "links": links,
        "shunts": shunts,
        "shunt_refs": shunt_refs,
        "reasons": reasons,
    }


def chain_hops(
    chain: list[str],
    links: list[dict[str, str]],
    by_ref: dict[str, dict],
    pads_on_net: dict[str, list[tuple[str, int, dict]]],
) -> list[list[str]]:
    """Pad-to-pad hops on chain nets. Distance is computed later from pad positions."""
    chain_set = set(chain)
    hops: list[list[str]] = []
    seen: set[tuple[str, str, str]] = set()
    nets = []
    seen_nets = set()
    for rec in links:
        net = rec["net"]
        if net not in seen_nets:
            seen_nets.add(net)
            nets.append(net)
    for net in nets:
        members = []
        for ref, idx, pad in pads_on_net.get(net) or []:
            if ref in chain_set:
                members.append((_pad_id(ref, pad, idx), pad, ref))
        # Unique pad ids; duplicate numbers on one part stay distinct by index if needed.
        uniq = []
        seen_ids = set()
        for pid, pad, ref in members:
            key = (pid, round(float(pad.get("x_mm") or 0), 4), round(float(pad.get("y_mm") or 0), 4))
            if key in seen_ids:
                continue
            seen_ids.add(key)
            uniq.append((pid, pad, ref))
        if len(uniq) < 2:
            continue
        # Minimum spanning tree of chain parts on this net, nearest pads.
        by_part: dict[str, list[tuple[str, dict]]] = defaultdict(list)
        for pid, pad, ref in uniq:
            by_part[ref].append((pid, pad))
        refs = list(by_part)
        if len(refs) < 2:
            continue
        edges = []
        for i, ra in enumerate(refs):
            for rb in refs[i + 1 :]:
                best = None
                best_d = 1e9
                for pid, pad in by_part[ra]:
                    for qid, qpad in by_part[rb]:
                        d = math.hypot(
                            float(pad.get("x_mm") or 0) - float(qpad.get("x_mm") or 0),
                            float(pad.get("y_mm") or 0) - float(qpad.get("y_mm") or 0),
                        )
                        if d < best_d:
                            best_d = d
                            best = (pid, qid)
                if best:
                    edges.append((best_d, ra, rb, best[0], best[1]))
        edges.sort()
        parent = {r: r for r in refs}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for _d, ra, rb, pid, qid in edges:
            pa, pb = find(ra), find(rb)
            if pa == pb:
                continue
            parent[pa] = pb
            a, b = (pid, qid) if pid < qid else (qid, pid)
            key = (a, b, net)
            if key not in seen:
                seen.add(key)
                hops.append([a, b, net])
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
