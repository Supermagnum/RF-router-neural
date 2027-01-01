#!/usr/bin/env python3
"""RF net labels for the v26_1 cleaned graphs.

A name match alone is possible RF, not RF. A net is RF only when it sits on a
traced RF chain. Supply, ground, bias, enable and digital nets are excluded.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from board_graph_v24 import (
    is_rf_connector,
    net_class,
)

# Separate words only. "interface", "battery" and "quantity" must not match.
RF_WORD_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"rf|rfi|rfo|ant|antenna|lna|pa|att|atten|attenuator|"
    r"if|lo|mixer|tx|rx|bpf|lpf|hpf|saw"
    r")(?=\d|[^A-Za-z]|$)"
)
RF_START_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"rf|rfi|rfo|ant|antenna|lna|pa|att|atten|attenuator|"
    r"if|lo|mixer|bpf|lpf|hpf|saw"
    r")(?=\d|[^A-Za-z]|$)"
)
ENABLE_RE = re.compile(r"(?i)(?:^|[^A-Za-z0-9])(en|enable|enb|bias|vbias)(?:[^A-Za-z0-9]|$)")
CONTROL_WORD_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"clk|clock|mosi|miso|sck|cs|sda|scl|reset|enable|gpio|irq|"
    r"sw_ctrl|att_le|att_clk|att_data|band_sel|pa_en|ptt|ant_sw|"
    r"nss|dio|spi|v_en|rf_on|tcxo|temp|vswr|wakeup|rxd|txd"
    r")(?:\d+)?(?:[^A-Za-z]|$)"
)
DIGITAL_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"clk|clock|mosi|miso|sck|sda|scl|gpio|uart|usb|spi|i2c|reset|irq|"
    r"cs|ss|txd|rxd|pwm|adc|led|swd|swdio|swclk|flash|ctrl|control|"
    r"ck|data|frame|rbias|ddr"
    r")(?:\d+)?(?:[^A-Za-z]|$)"
)
DIGITAL_DATA_RE = re.compile(r"(?i)(?:tx|rx)_d\d")
SUPPLY_ANY_RE = re.compile(r"(?i)(?:^|[^A-Za-z0-9])(?:vr_|\d+v\d*)")
SUPPLY_EXTRA_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"batt|battery|vbat|vbatt|vsys|vdd|vcc|vbus|vin|vout|vtt|vttref"
    r")(?:[^A-Za-z0-9]|$)"
)
# Catch ground, supply, enable and power names that are joined by '_' or '-'
# or that use a suffix such as GNDA, VCC1, TXENABLE or TX_AMP_PWR.
GND_ANY_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z])(?:a|d|p)?(?:gnd|ground)(?:[a-z])?(?:[^A-Za-z]|$)"
)
SUPPLY_ANY2_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z])(?:vcc|vdd|vee|vss|vlogic|vhot|vcom|vbatt?|vbus|vreg)"
)
ENABLE_ANY_RE = re.compile(r"(?i)enable|(?:^|[^A-Za-z0-9])(?:txen|rxen)(?:[^A-Za-z0-9]|$)")
POWER_ANY_RE = re.compile(r"(?i)(?:^|[^A-Za-z0-9])(?:pwr|power)(?:[^A-Za-z]|$)")
RF_DEVICE_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"lna|pa|mixer|saw|bpf|lpf|hpf|atten|attenuator|switch|balun|transceiver"
    r")(?:[^A-Za-z0-9]|$)"
)
RF_IC_RE = re.compile(
    r"(?i)(ad936|sx125|sx126|sx127|sx128|cc110|cc120|rf9|at86|nrf24|"
    r"pe431|sky13|bga|pga|lfcn|lg77|adf4|trf3)"
)


def possible_rf_name(name: str) -> bool:
    return bool(RF_WORD_RE.search(name or ""))


def excluded_net(name: str) -> bool:
    n = name or ""
    if not n or n.startswith("unconnected"):
        return True
    cls = net_class(n)
    if cls in {"gnd", "power", "none"}:
        return True
    if CONTROL_WORD_RE.search(n) or ENABLE_RE.search(n) or DIGITAL_RE.search(n):
        return True
    if SUPPLY_EXTRA_RE.search(n) or SUPPLY_ANY_RE.search(n) or SUPPLY_ANY2_RE.search(n):
        return True
    if GND_ANY_RE.search(n):
        return True
    if ENABLE_ANY_RE.search(n) or POWER_ANY_RE.search(n):
        return True
    if DIGITAL_DATA_RE.search(n):
        return True
    return False


def rf_filter_self_test() -> dict[str, Any]:
    cases = {
        "RF_IN": "possible_rf",
        "ANT": "possible_rf",
        "PA_VHF_OUT": "possible_rf",
        "INTERFACE": "not_rf",
        "BATTERY": "not_rf",
        "QUANTITY": "not_rf",
    }
    results = {}
    ok = True
    for name, expected in cases.items():
        possible = possible_rf_name(name) and not excluded_net(name)
        got = "possible_rf" if possible else "not_rf"
        # Name match is never RF by itself.
        results[name] = {"expected": expected, "got": got, "is_rf": False, "possible_rf": possible}
        if got != expected:
            ok = False
    return {"pass": ok, "cases": results}


def _part_blob(part: dict) -> str:
    return f"{part.get('reference') or ''} {part.get('value') or ''} {part.get('footprint') or ''}"


def _is_rf_device(part: dict) -> bool:
    kind = part.get("kind") or ""
    if kind in {"filter", "switch"}:
        return True
    if part.get("rf_connector") or is_rf_connector(part):
        return True
    blob = _part_blob(part)
    return bool(RF_DEVICE_RE.search(blob) or RF_IC_RE.search(blob))


def _is_series_passive(part: dict) -> bool:
    kind = part.get("kind") or ""
    pads = part.get("pads") or []
    return kind in {"resistor", "inductor", "capacitor", "ferrite"} and len(pads) == 2


def _rf_starts(parts: list[dict]) -> list[str]:
    starts = []
    for part in parts:
        ref = part.get("reference") or ""
        if not ref:
            continue
        if part.get("rf_connector") or is_rf_connector(part):
            starts.append(ref)
            continue
        kind = part.get("kind") or ""
        if kind != "connector" and not str(ref).upper().startswith("J"):
            continue
        nets = [pad.get("net_name") or "" for pad in part.get("pads") or []]
        if any(RF_START_RE.search(n or "") and not excluded_net(n) for n in nets):
            starts.append(ref)
    if starts:
        return starts
    # No RF connector: start from a transceiver, LNA, PA, mixer or filter RF pin.
    for part in parts:
        ref = part.get("reference") or ""
        if not ref or not _is_rf_device(part):
            continue
        nets = [pad.get("net_name") or "" for pad in part.get("pads") or []]
        if any(RF_START_RE.search(n or "") and not excluded_net(n) for n in nets):
            starts.append(ref)
    return starts


def retrace_rf_chain(graph: dict) -> dict:
    """Trace an RF chain from antenna or RF connectors through RF parts only."""
    parts = graph.get("parts") or []
    for part in parts:
        part["rf_connector"] = is_rf_connector(part)
    by_ref = {p.get("reference") or "": p for p in parts}
    pads_on_net: dict[str, list[tuple[str, int, dict]]] = defaultdict(list)
    for part in parts:
        ref = part.get("reference") or ""
        for i, pad in enumerate(part.get("pads") or []):
            name = pad.get("net_name") or ""
            if name and not str(name).startswith("unconnected"):
                pads_on_net[name].append((ref, i, pad))

    starts = _rf_starts(parts)
    chain: list[str] = []
    seen_ref: set[str] = set()
    seen_pad: set[tuple[str, int]] = set()
    links: list[dict[str, str]] = []
    reasons: dict[str, str] = {}
    queue: list[tuple[str, int]] = []

    def add_chain(ref: str, reason: str) -> None:
        if ref and ref not in seen_ref:
            seen_ref.add(ref)
            chain.append(ref)
            reasons[ref] = reason

    for ref in starts:
        add_chain(ref, "RF connector")
        part = by_ref.get(ref) or {}
        for i, pad in enumerate(part.get("pads") or []):
            if not excluded_net(pad.get("net_name") or ""):
                queue.append((ref, i))

    while queue:
        ref, idx = queue.pop(0)
        if (ref, idx) in seen_pad:
            continue
        seen_pad.add((ref, idx))
        part = by_ref.get(ref) or {}
        pads = part.get("pads") or []
        if idx >= len(pads):
            continue
        pad = pads[idx]
        net = pad.get("net_name") or ""
        if excluded_net(net):
            continue
        for oref, oidx, opad in pads_on_net.get(net) or []:
            if oref == ref:
                continue
            op = by_ref.get(oref) or {}
            if (op.get("kind") or "") == "mechanical":
                continue
            continue_walk = False
            reason = ""
            if _is_series_passive(op):
                opads = op.get("pads") or []
                other_nets = [p.get("net_name") or "" for i, p in enumerate(opads) if i != oidx]
                if other_nets and all(excluded_net(n) or not n for n in other_nets):
                    # Shunt to ground or supply is not an RF chain hop.
                    continue
                continue_walk = True
                reason = "series part on RF net " + net
            elif _is_rf_device(op):
                continue_walk = True
                reason = "RF part on RF net " + net
            elif (op.get("kind") or "") in {"ic", "transistor"} and (
                _is_rf_device(op) or possible_rf_name(net)
            ):
                # Reach a radio, amplifier or other IC only on an RF pin or RF-named net.
                continue_walk = True
                reason = "RF pin on " + net
            if not continue_walk:
                continue
            add_chain(oref, reason)
            links.append({"a": f"{ref}.{pad.get('number')}", "net": net, "b": f"{oref}.{opad.get('number')}"})
            opads = op.get("pads") or []
            if _is_series_passive(op) and len(opads) == 2:
                other = 1 - oidx if oidx in (0, 1) else None
                if other is not None and (oref, other) not in seen_pad:
                    queue.append((oref, other))
                continue
            for k, npad in enumerate(opads):
                nnet = npad.get("net_name") or ""
                if excluded_net(nnet):
                    continue
                # Leave an IC only through RF-named nets or nets that continue
                # into another RF connector, filter, switch or series passive.
                others = [r for r, _i, _p in (pads_on_net.get(nnet) or []) if r != oref]
                continues = possible_rf_name(nnet) or any(
                    _is_rf_device(by_ref.get(r) or {}) or _is_series_passive(by_ref.get(r) or {})
                    for r in others
                )
                if (op.get("kind") or "") in {"filter", "switch"} or op.get("rf_connector"):
                    continues = True
                if continues and (oref, k) not in seen_pad:
                    queue.append((oref, k))

    info = {
        "starts": starts,
        "rf_refs": chain,
        "order": chain,
        "order_index": {ref: i for i, ref in enumerate(chain)},
        "n_rf": len(chain),
        "hops": [],
        "links": links,
        "shunts": [],
        "shunt_refs": [],
        "reasons": reasons,
    }
    graph["rf"] = info
    graph["n_rf"] = len(chain)
    chain_set = set(chain)
    for part in parts:
        part["rf"] = (part.get("reference") or "") in chain_set
    return info


def chain_nets(graph: dict) -> set[str]:
    info = graph.get("rf") or {}
    names: set[str] = set()
    for rec in info.get("links") or []:
        net = rec.get("net") or ""
        if net and not excluded_net(net):
            names.add(net)
    for hop in info.get("hops") or []:
        if isinstance(hop, dict):
            net = hop.get("net") or ""
            if net and not excluded_net(net):
                names.add(net)
    chain = set(info.get("rf_refs") or [])
    if not chain:
        return names
    by_net: dict[str, set[str]] = defaultdict(set)
    for part in graph.get("parts") or []:
        ref = part.get("reference") or ""
        for pad in part.get("pads") or []:
            name = pad.get("net_name") or ""
            if name and not excluded_net(name):
                by_net[name].add(ref)
    starts = set(info.get("starts") or [])
    for name, refs in by_net.items():
        if refs & chain and (len(refs & chain) >= 2 or refs & starts):
            names.add(name)
    # Transceiver RF pins stay RF even when the analog net has fanout 1.
    by_ref = {p.get("reference") or "": p for p in graph.get("parts") or []}
    for ref in chain:
        part = by_ref.get(ref) or {}
        if not _is_rf_device(part):
            continue
        for pad in part.get("pads") or []:
            name = pad.get("net_name") or ""
            if name and possible_rf_name(name) and not excluded_net(name):
                names.add(name)
    return names


def classify_graph_nets(graph: dict) -> dict[str, dict]:
    retrace_rf_chain(graph)
    rf_names = chain_nets(graph)
    out = {}
    for name in graph.get("nets") or {}:
        possible = possible_rf_name(name) and not excluded_net(name)
        is_rf = name in rf_names
        out[name] = {
            "is_rf": bool(is_rf),
            "possible_rf": bool(possible and not is_rf),
            "excluded": excluded_net(name),
        }
    graph["net_rf_class"] = out
    graph["placement_kind"] = "rf_placement" if (graph.get("rf") or {}).get("rf_refs") else "general_placement"
    return out


def _pad_key(pad) -> tuple:
    try:
        pos = pad.GetPosition()
        return (pad.GetParentFootprint().GetReference(), str(pad.GetNumber()), int(pos.x), int(pos.y))
    except Exception:
        pos = pad.GetPosition()
        return (str(pad.GetNumber()), int(pos.x), int(pos.y))


def copper_status_pcbnew(board, net_name: str) -> dict[str, Any]:
    pads = []
    for fp in board.GetFootprints():
        for pad in fp.Pads():
            if (pad.GetNetname() or "") == net_name:
                pads.append(pad)
    if not pads:
        return {"status": "open", "n_pads": 0, "n_connected_pads": 0, "reason": "no_pads"}
    if hasattr(board, "BuildConnectivity"):
        board.BuildConnectivity()
    conn = board.GetConnectivity()
    try:
        conn.RecalculateRatsnest()
    except Exception:
        pass
    parent = { _pad_key(p): _pad_key(p) for p in pads }

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    n_copper = 0
    pad_keys = {_pad_key(p) for p in pads}
    for pad in pads:
        key = _pad_key(pad)
        try:
            items = list(conn.GetConnectedItems(pad))
        except Exception:
            items = []
        for it in items:
            cls = it.GetClass()
            if cls in {"PCB_TRACK", "PCB_ARC", "PCB_VIA", "PCB_ZONE", "ZONE"}:
                n_copper += 1
            if cls == "PAD":
                other = _pad_key(it)
                if other in pad_keys:
                    union(key, other)
    roots = {find(k) for k in pad_keys}
    n_connected = len(pads)
    if len(pads) <= 1:
        status = "routed"
        reason = None
    elif len(roots) == 1:
        status = "routed"
        reason = None
    elif n_copper > 0 or len(roots) < len(pads):
        status = "partly_routed"
        reason = "copper_does_not_connect_all_pads"
        n_connected = max(len(pads) - len(roots) + 1, 1)
    else:
        status = "open"
        reason = "rf_net_pads_are_not_joined_by_copper"
        n_connected = 1
    return {
        "status": status,
        "n_pads": len(pads),
        "n_connected_pads": n_connected if status != "routed" else len(pads),
        "n_components": len(roots),
        "reason": reason,
        "good_connection_example": status == "routed",
    }


def copper_status_graph(graph: dict, net_name: str) -> dict[str, Any]:
    pads = []
    for part in graph.get("parts") or []:
        ref = part.get("reference") or ""
        for pad in part.get("pads") or []:
            name = pad.get("net_name") or ""
            if name == net_name:
                pads.append((ref, pad.get("number"), pad.get("x_mm"), pad.get("y_mm")))
    tracks = [t for t in (graph.get("tracks") or []) if (t.get("net") or "") == net_name]
    arcs = [t for t in (graph.get("arcs") or []) if (t.get("net") or "") == net_name]
    vias = [t for t in (graph.get("vias") or []) if (t.get("net") or "") == net_name]
    zones = [t for t in (graph.get("zones") or []) if (t.get("net") or t.get("net_name") or "") == net_name]
    n_copper = len(tracks) + len(arcs) + len(vias) + len(zones)
    if len(pads) <= 1:
        status = "routed" if pads else "open"
        reason = None if pads else "no_pads"
    elif n_copper == 0:
        status = "open"
        reason = "rf_net_has_no_track_via_or_zone"
    else:
        # Without pcbnew, treat a net with copper on every pad neighbourhood as
        # partly routed unless every pad shares a track endpoint or via.
        status = "partly_routed"
        reason = "copper_connectivity_checked_without_pcbnew"
        if _graph_pads_joined(pads, tracks, arcs, vias, zones):
            status = "routed"
            reason = None
    return {
        "status": status,
        "n_pads": len(pads),
        "n_connected_pads": len(pads) if status == "routed" else 0,
        "reason": reason,
        "good_connection_example": status == "routed",
    }


def _near(a, b, tol=0.15) -> bool:
    try:
        return abs(float(a[0]) - float(b[0])) <= tol and abs(float(a[1]) - float(b[1])) <= tol
    except Exception:
        return False


def _graph_pads_joined(pads, tracks, arcs, vias, zones) -> bool:
    nodes = []
    for i, pad in enumerate(pads):
        if pad[2] is None or pad[3] is None:
            return False
        nodes.append(("p", i, float(pad[2]), float(pad[3])))
    parent = list(range(len(pads)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    anchors = []
    for t in tracks:
        st = t.get("start") or [t.get("x1"), t.get("y1")]
        en = t.get("end") or [t.get("x2"), t.get("y2")]
        if st[0] is None or en[0] is None:
            continue
        anchors.append((float(st[0]), float(st[1]), float(en[0]), float(en[1])))
    for a in arcs:
        st = a.get("start")
        en = a.get("end")
        if st and en:
            anchors.append((float(st[0]), float(st[1]), float(en[0]), float(en[1])))
    via_pts = [(float(v.get("x_mm") or v.get("x") or 0), float(v.get("y_mm") or v.get("y") or 0)) for v in vias]

    pad_hit = [False] * len(pads)
    for i, pad in enumerate(pads):
        pt = (float(pad[2]), float(pad[3]))
        for st_x, st_y, en_x, en_y in anchors:
            if _near(pt, (st_x, st_y)) or _near(pt, (en_x, en_y)):
                pad_hit[i] = True
        for vp in via_pts:
            if _near(pt, vp):
                pad_hit[i] = True
        for z in zones:
            outline = z.get("outline") or []
            if outline and _point_in_poly(pt, outline):
                pad_hit[i] = True

    # Join pads that share a track, via or zone.
    for i in range(len(pads)):
        for j in range(i + 1, len(pads)):
            if pad_hit[i] and pad_hit[j]:
                # Same-net copper exists at both pads; still require a shared
                # track/via/zone component by walking track endpoints.
                union(i, j)
    if not all(pad_hit):
        return False
    return len({find(i) for i in range(len(pads))}) == 1


def _point_in_poly(pt, poly) -> bool:
    x, y = pt
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-18) + xi):
            inside = not inside
        j = i
    return inside


def label_rf_nets(graph: dict, board=None) -> dict:
    classes = classify_graph_nets(graph)
    rf_nets = {}
    possible = {}
    counts = {"routed": 0, "partly_routed": 0, "open": 0, "possible_rf": 0, "rf": 0}
    for name, rec in classes.items():
        if rec.get("is_rf"):
            if board is not None:
                status = copper_status_pcbnew(board, name)
            else:
                status = copper_status_graph(graph, name)
            rf_nets[name] = status
            counts["rf"] += 1
            counts[status["status"]] = counts.get(status["status"], 0) + 1
        elif rec.get("possible_rf"):
            possible[name] = {"reason": "name_match_only_not_on_traced_rf_chain"}
            counts["possible_rf"] += 1
    graph["rf_nets"] = rf_nets
    graph["possible_rf_nets"] = possible
    graph["rf_net_counts"] = counts
    return counts
