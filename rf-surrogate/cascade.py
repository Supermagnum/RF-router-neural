"""Cascade TX/RX RF paths from docs/RF-flow.md using vendor S-params.

TX PA section follows Design B in pa-match-and-parts.md (pin-side PE42820)::

    GRF5604 RF_OUT/VCC2 ──┬── Lfeed to VCC2
                          ├── PE42820 RF1 ── VHF match body ── 50 Ω ── U6 …
                          └── PE42820 RF2 ── UHF match body ── 50 Ω ── U6 …

U5 still selects which PA (U1 UHF / U2 VHF) as in RF-flow Design C. U8 is not
used on TX once the pin-side band PE42820 selects the match (Design B).

Match L/C from pa_match_design.json design_b; Q/L/C overrides from
pa_parts_resim.json when present.

GRF5604 port 2 (Vcc1) and RFIN input networks from the live netlist
(exported from PCB/sdr-repeater/ to netlist/sdr-repeater.net; not into the
SDR-repeater repo, not the stale PCB/analysis copy):
  U1 Vcc1 (pin 13): pin C72=100n||C73=1n to GND; R45=10+C74=1u RC;
                    L2=20 nH to +5V_PA_UHF rail bypass
  U2 Vcc1 (pin 13): pin C75=100n||C76=1n to GND; R49=10+C77=1u RC;
                    L22=20 nH to +5V_PA_VHF rail bypass
  U1 RFIN: PA_UHF_IN -- C1=10p -- (L1=10n shunt) -- C3=33p -- RFIN
  U2 RFIN: PA_VHF_IN -- C15=11p -- (L5=56n shunt) -- C17=130p -- RFIN

RX path unchanged. Ideal zero-length 50 Ohm interconnects. Sweep 30 MHz–1 GHz.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import skrf as rf
from skrf.media import DefinedGammaZ0

import models as M

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"
LIVE_NETLIST = ROOT / "netlist" / "sdr-repeater.net"  # kicad-cli export of live project
SDR_ANALYSIS = Path("/home/haaken/SDR-repeater/PCB/analysis")
PA_MATCH_DESIGN = SDR_ANALYSIS / "results" / "pa_match_design.json"
PA_PARTS_RESIM = SDR_ANALYSIS / "results" / "pa_parts_resim.json"

Z0 = 50.0
F_START_HZ = 30e6
F_STOP_HZ = 1e9
NPOINTS = 971  # 1 MHz steps

# VHF LPF C28–L11–C29/C30–L12–C31/C32–L13–C33/C34 (Design C BOM values).
VHF_LPF = {
    "C28": 33e-12,
    "L11": 36e-9,
    "C29": 2.7e-12,
    "C30": 75e-12,
    "L12": 22e-9,
    "C31": 12e-12,
    "C32": 68e-12,
    "L13": 24e-9,
    "C33": 15e-12,
    "C34": 27e-12,
}

# Vcc1 feed from LIVE_NETLIST (U1 pin 13 / U2 pin 13).
# Looking into the pin: Y = Y_Cpin + Y_RC + 1/(j w L + Z_rail_bypass).
VCC1_FEED = {
    "UHF": {  # U1: C72||C73 + R45-C74 + L2 to +5V_PA_UHF
        "L_ref": "L2",
        "L_H": 20e-9,
        "C_pin_F": [100e-9, 1e-9],  # C72, C73
        "R_damp_ohm": 10.0,  # R45
        "C_damp_F": 1e-6,  # C74
        "C_rail_F": [100e-9, 1e-9, 10e-6, 22e-6, 10e-6],  # C5, C8, C9, C11, C66
    },
    "VHF": {  # U2: C75||C76 + R49-C77 + L22 to +5V_PA_VHF
        "L_ref": "L22",
        "L_H": 20e-9,
        "C_pin_F": [100e-9, 1e-9],  # C75, C76
        "R_damp_ohm": 10.0,  # R49
        "C_damp_F": 1e-6,  # C77
        "C_rail_F": [100e-9, 1e-9, 10e-6, 22e-6, 10e-6],  # C19, C22, C23, C25, C71
    },
}

# PA RFIN input match from LIVE_NETLIST (between U5 and GRF5604 RFIN).
# Topology: series Cin -- shunt Lsh -- series Cseries -- RFIN
RFIN_MATCH = {
    "UHF": {"Cin": 10e-12, "Lsh": 10e-9, "Cser": 33e-12},  # C1, L1, C3
    "VHF": {"Cin": 11e-12, "Lsh": 56e-9, "Cser": 130e-12},  # C15, L5, C17
}

# design_b JSON keys -> pa_parts_resim parts_used keys
_RESIM_KEY = {
    "VHF": {
        "Lfeed": "MVHF_Lfeed",
        "C1": "MVHF_C1",
        "L1": "MVHF_L1",
        "C2": "MVHF_C2",
        "L2": "MVHF_L2",
        "C3": "MVHF_C3",
        "Cblk": "MVHF_Cblk",
    },
    "UHF": {
        "Lfeed": "MUHF_Lfeed",
        "C1": "MUHF_C1",
        "L1": "MUHF_L1",
        "C2": "MUHF_C2",
        "Cblk": "MUHF_Cblk",
    },
}


def analysis_frequency() -> rf.Frequency:
    return rf.Frequency(start=F_START_HZ / 1e6, stop=F_STOP_HZ / 1e6, npoints=NPOINTS, unit="MHz")


def ideal_line(freq: rf.Frequency, z0: float = Z0) -> rf.Network:
    """Ideal zero-length 50 Ohm interconnect (identity ABCD)."""
    media = DefinedGammaZ0(frequency=freq, z0=z0)
    n = media.line(d=0, unit="m")
    n.name = "ideal_50ohm"
    return n


def _parallel_series(a: rf.Network, b: rf.Network) -> rf.Network:
    out = a.copy()
    out.y = a.y + b.y
    out.name = f"({a.name})||({b.name})"
    return out


def build_vhf_lpf(freq: rf.Frequency) -> rf.Network:
    """Lumped VHF harmonic filter (L11–L13 ladder); no vendor S2P available."""
    media = DefinedGammaZ0(frequency=freq, z0=Z0)
    v = VHF_LPF
    n = media.shunt_capacitor(v["C28"])
    n = n ** _parallel_series(media.inductor(v["L11"]), media.capacitor(v["C29"]))
    n = n ** media.shunt_capacitor(v["C30"])
    n = n ** _parallel_series(media.inductor(v["L12"]), media.capacitor(v["C31"]))
    n = n ** media.shunt_capacitor(v["C32"])
    n = n ** _parallel_series(media.inductor(v["L13"]), media.capacitor(v["C33"]))
    n = n ** media.shunt_capacitor(v["C34"])
    n.name = "VHF_LPF_L11_L13"
    return n


def _interp(ntwk: rf.Network, freq: rf.Frequency) -> rf.Network:
    return ntwk.interpolate(freq, kind="linear", coords="polar")


def _cascade(parts: list[rf.Network]) -> rf.Network:
    """Left-to-right cascade with ideal 50 Ohm lines between parts."""
    if not parts:
        raise ValueError("empty cascade")
    freq = parts[0].frequency
    line = ideal_line(freq)
    out = parts[0]
    for p in parts[1:]:
        out = out ** line ** p
    return out


def _spdt_fwd(catalog_pe: dict[str, rf.Network], path: str, freq: rf.Frequency) -> rf.Network:
    """RFC -> RFx through (ON path)."""
    return _interp(M.pe42820_through(catalog_pe[path], path), freq)


def _spdt_rev(catalog_pe: dict[str, rf.Network], path: str, freq: rf.Frequency) -> rf.Network:
    """RFx -> RFC through (flip of ON path)."""
    return _spdt_fwd(catalog_pe, path, freq).flipped()


def band_filter(band: str, freq: rf.Frequency, lfcn: rf.Network) -> rf.Network:
    band = band.upper()
    if band == "UHF":
        return _interp(lfcn, freq)
    if band == "VHF":
        return build_vhf_lpf(freq)
    raise ValueError(f"band must be UHF or VHF, got {band}")


# ---------------------------------------------------------------------------
# PA match (design_b) + Vcc1 feed
# ---------------------------------------------------------------------------


def _load_design_b_parts() -> dict[str, dict]:
    """Merge design_b values with pa_parts_resim real-part L/C/Q where present."""
    design = json.loads(PA_MATCH_DESIGN.read_text())["design_b"]
    resim_parts = {}
    if PA_PARTS_RESIM.is_file():
        resim_parts = json.loads(PA_PARTS_RESIM.read_text()).get("parts_used", {})

    out: dict[str, dict] = {}
    for band in ("VHF", "UHF"):
        vals = design[band]["values"]
        merged: dict[str, dict] = {}
        key_map = _RESIM_KEY[band]
        for elem, resim_name in key_map.items():
            if elem.startswith("L"):
                nom = float(vals[f"{elem}_nH"]) * 1e-9
                kind = "L"
            else:
                nom = float(vals[f"{elem}_pF"]) * 1e-12
                kind = "C"
            q = 1e9  # lossless fallback
            n_par = 1
            rp = resim_parts.get(resim_name)
            if rp:
                if kind == "L" and "L_nH" in rp:
                    nom = float(rp["L_nH"]) * 1e-9
                if kind == "C" and "C_pF" in rp:
                    nom = float(rp["C_pF"]) * 1e-12
                q = float(rp.get("Q") or q)
                n_par = int(rp.get("n") or 1)
            merged[elem] = {"kind": kind, "value": nom, "Q": q, "n": n_par}
        out[band] = merged
    return out


def _z_ind(w: np.ndarray, L: float, Q: float, n_par: int = 1) -> np.ndarray:
    Ln = L / max(n_par, 1)
    rs = (w * L / max(Q, 1.0)) / max(n_par, 1)
    return rs + 1j * w * Ln


def _z_cap(w: np.ndarray, C: float, Q: float, n_par: int = 1) -> np.ndarray:
    Cn = C * max(n_par, 1)
    esr = 1.0 / (w * C * max(Q, 1.0) * max(n_par, 1))
    return esr + 1.0 / (1j * w * Cn)


def _series_z_network(freq: rf.Frequency, z: np.ndarray, name: str) -> rf.Network:
    """2-port series impedance from per-frequency Z."""
    z = np.asarray(z, dtype=complex)
    s = np.zeros((len(freq.f), 2, 2), dtype=complex)
    z0 = Z0
    # S for series Z between port1 and port2 in Z0 system:
    # S11=S22=Z/(Z+2Z0), S21=S12=2Z0/(Z+2Z0)
    den = z + 2 * z0
    s[:, 0, 0] = z / den
    s[:, 1, 1] = z / den
    s[:, 0, 1] = 2 * z0 / den
    s[:, 1, 0] = 2 * z0 / den
    return rf.Network(frequency=freq, s=s, z0=z0, name=name)


def _shunt_z_network(freq: rf.Frequency, z: np.ndarray, name: str) -> rf.Network:
    """2-port shunt impedance to ground from per-frequency Z."""
    z = np.asarray(z, dtype=complex)
    s = np.zeros((len(freq.f), 2, 2), dtype=complex)
    z0 = Z0
    # Shunt Z: S11=S22=-Z0/(2Z+Z0), S21=S12=2Z/(2Z+Z0)
    den = 2 * z + z0
    s[:, 0, 0] = -z0 / den
    s[:, 1, 1] = -z0 / den
    s[:, 0, 1] = 2 * z / den
    s[:, 1, 0] = 2 * z / den
    return rf.Network(frequency=freq, s=s, z0=z0, name=name)


def build_vcc1_feed(band: str, freq: rf.Frequency) -> rf.Network:
    """1-port RF termination at GRF5604 Vcc1 from the live schematic feed.

    Pin node: C_pin || (R_damp + C_damp) || (L_series + C_rail) to GND.
    Source: netlist/sdr-repeater.net (pin bypass + RC damper + choke).
    """
    band = band.upper()
    cfg = VCC1_FEED[band]
    w = 2.0 * np.pi * freq.f
    L = float(cfg["L_H"])
    y_pin = sum(1j * w * float(c) for c in cfg["C_pin_F"])
    z_rc = float(cfg["R_damp_ohm"]) + 1.0 / (1j * w * float(cfg["C_damp_F"]))
    y_rc = 1.0 / z_rc
    y_rail = sum(1j * w * float(c) for c in cfg["C_rail_F"])
    z_choke = 1j * w * L + 1.0 / y_rail
    y_choke = 1.0 / z_choke
    y = y_pin + y_rc + y_choke
    z = 1.0 / y
    z0 = Z0
    s = ((z - z0) / (z + z0)).reshape(-1, 1, 1)
    return rf.Network(frequency=freq, s=s, z0=z0, name=f"Vcc1_feed_{band}")


def build_rfin_match(band: str, freq: rf.Frequency) -> rf.Network:
    """PA RFIN input match from the live netlist (U5 band port → GRF5604 RFIN).

    UHF: PA_UHF_IN -- C1=10p -- (L1=10n to GND) -- C3=33p -- RFIN
    VHF: PA_VHF_IN -- C15=11p -- (L5=56n to GND) -- C17=130p -- RFIN
    """
    band = band.upper()
    m = RFIN_MATCH[band]
    w = 2.0 * np.pi * freq.f
    sections = [
        _series_z_network(freq, 1.0 / (1j * w * m["Cin"]), f"RFIN_Cin_{band}"),
        _shunt_z_network(freq, 1j * w * m["Lsh"], f"RFIN_Lsh_{band}"),
        _series_z_network(freq, 1.0 / (1j * w * m["Cser"]), f"RFIN_Cser_{band}"),
    ]
    out = sections[0]
    for sec in sections[1:]:
        out = out ** sec
    out.name = f"RFIN_match_{band}"
    return out


def build_lfeed_shunt(band: str, freq: rf.Frequency, parts: dict[str, dict]) -> rf.Network:
    """VCC2 choke at the PA pin (Design B Lfeed), shunt to AC-bypassed supply."""
    p = parts[band.upper()]["Lfeed"]
    w = 2.0 * np.pi * freq.f
    z = _z_ind(w, p["value"], p["Q"], p["n"])
    return _shunt_z_network(freq, z, f"Lfeed_{band}")


def build_match_body(band: str, freq: rf.Frequency, parts: dict[str, dict]) -> rf.Network:
    """Design B match ladder after the pin-side PE42820 (Lfeed is at the pin).

    VHF: C1 sh — L1 ser — C2 sh — L2 ser — C3 sh — Cblk ser
    UHF: C1 sh — L1 ser — C2 sh — Cblk ser
    """
    band = band.upper()
    p = parts[band]
    w = 2.0 * np.pi * freq.f

    def shunt_c(key: str) -> rf.Network:
        e = p[key]
        return _shunt_z_network(freq, _z_cap(w, e["value"], e["Q"], e["n"]), key)

    def series_l(key: str) -> rf.Network:
        e = p[key]
        return _series_z_network(freq, _z_ind(w, e["value"], e["Q"], e["n"]), key)

    def series_c(key: str) -> rf.Network:
        e = p[key]
        return _series_z_network(freq, _z_cap(w, e["value"], e["Q"], e["n"]), key)

    sections = [shunt_c("C1"), series_l("L1"), shunt_c("C2")]
    if band == "VHF":
        sections.extend([series_l("L2"), shunt_c("C3")])
    sections.append(series_c("Cblk"))

    out = sections[0]
    for sec in sections[1:]:
        out = out ** sec
    out.name = f"match_body_{band}"
    return out


@dataclass
class CascadeStage:
    """One cascade element with refdes / model / port / switch metadata."""

    ref: str
    model: str
    ports: str
    switch_state: str
    network: rf.Network


def parse_netlist_pin(netlist: Path, ref: str, pin: str) -> tuple[str, list[tuple[str, str, str]]]:
    """Return (net_name, [(ref, pin, pinfunction), ...]) for a component pin."""
    text = netlist.read_text()
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if f'(ref "{ref}")' not in line:
            continue
        window = "\n".join(lines[i : i + 6])
        if f'(pin "{pin}")' not in window:
            continue
        net_start = None
        for j in range(i, max(i - 120, 0), -1):
            if lines[j].strip().startswith("(net"):
                net_start = j
                break
        if net_start is None:
            continue
        depth = 0
        end = net_start
        for j in range(net_start, min(net_start + 400, len(lines))):
            depth += lines[j].count("(") - lines[j].count(")")
            if j > net_start and depth <= 0:
                end = j
                break
        block = "\n".join(lines[net_start : end + 1])
        nm = re.search(r'\(name\s+"([^"]*)"\)', block)
        name = nm.group(1) if nm else "?"
        nodes: list[tuple[str, str, str]] = []
        for m in re.finditer(
            r'\(node\s*\n(?:\s*\([^\n]*\)\n)+',
            block,
        ):
            nb = m.group(0)
            r = re.search(r'\(ref\s+"([^"]+)"\)', nb)
            p = re.search(r'\(pin\s+"([^"]+)"\)', nb)
            pf = re.search(r'\(pinfunction\s+"([^"]+)"\)', nb)
            if r and p:
                nodes.append((r.group(1), p.group(1), pf.group(1) if pf else ""))
        return name, nodes
    raise KeyError(f"{ref} pin {pin} not found in {netlist}")


def print_vcc1_nets(netlist: Path = LIVE_NETLIST) -> None:
    """Print nets on U1/U2 pin 13 from the live kicad-cli netlist."""
    print(f"Live netlist: {netlist}")
    for ref in ("U1", "U2"):
        name, nodes = parse_netlist_pin(netlist, ref, "13")
        print(f"  {ref} pin 13 net={name}")
        for r, p, pf in nodes:
            extra = f"  pinfunction={pf}" if pf else ""
            print(f"    {r}.{p}{extra}")
        # Series Vcc1 choke only when the pin net is a private L–pin net
        # (e.g. Net-(U1-VCC_{1}) = L2.2 + U1.13). A shared rail like
        # +5V_PA_VHF means pin 13 is hard-tied; other L* on that rail are
        # not series between the pin and the bypass caps.
        others = [(r, p) for r, p, _ in nodes if not (r == ref and p == "13")]
        only_l = others and all(r.startswith("L") for r, _ in others)
        if only_l:
            print(f"    Vcc1 series choke: {', '.join(f'{r}.{p}' for r, p in others)}")
        else:
            print("    Vcc1 series choke: (none — pin on shared rail / bypass)")


def build_pa_stage(
    band: str,
    *,
    catalog: dict,
    vcc: float,
    freq: rf.Frequency,
    parts: dict[str, dict],
) -> list[rf.Network]:
    """RFIN match + GRF5604 (live Vcc1 feed) + Design B pin-side PE42820 + match."""
    return [s.network for s in build_pa_stages(band, catalog=catalog, vcc=vcc, freq=freq, parts=parts)]


def build_pa_stages(
    band: str,
    *,
    catalog: dict,
    vcc: float,
    freq: rf.Frequency,
    parts: dict[str, dict],
) -> list[CascadeStage]:
    """Same as build_pa_stage but with per-element metadata for diagnostics."""
    band = band.upper()
    pe = catalog["PE42820"]
    grf3 = catalog["GRF5604"][vcc]
    feed = build_vcc1_feed(band, grf3.frequency)
    pa = M.grf5604_rf_two_port(grf3, vcc1_term=feed)
    pa = _interp(pa, freq)
    pa.name = f"GRF5604_{band}_Vcc{vcc:.1f}"

    rfin = build_rfin_match(band, freq)
    lfeed = build_lfeed_shunt(band, freq, parts)
    path = "RF1" if band == "VHF" else "RF2"
    sw = _spdt_fwd(pe, path, freq)  # RFC at pin -> RFx into match
    sw.name = f"PE42820_pin_side_{path}"
    match = build_match_body(band, freq, parts)

    pa_ref = "U1" if band == "UHF" else "U2"
    rfin_refs = "C1/L1/C3" if band == "UHF" else "C15/L5/C17"
    vcc1 = VCC1_FEED[band]
    vcc1_note = (
        f"Vcc1 via {vcc1['L_ref']}" if vcc1.get("L_ref") else "Vcc1 hard on rail (L=0)"
    )
    return [
        CascadeStage(
            ref=rfin_refs,
            model="lumped RFIN pi",
            ports="series-C / shunt-L / series-C",
            switch_state="-",
            network=rfin,
        ),
        CascadeStage(
            ref=pa_ref,
            model=f"GRF5604 S3P @{vcc:.1f}V -> 2-port ({vcc1_note})",
            ports="P1=RFin, P2=Vcc1(term), P3=RFout",
            switch_state="-",
            network=pa,
        ),
        CascadeStage(
            ref=f"Lfeed_{band}",
            model="Design B VCC2 choke (shunt)",
            ports="shunt Z to AC-bypassed VCC2",
            switch_state="-",
            network=lfeed,
        ),
        CascadeStage(
            ref="pin-side PE42820",
            model="PE42820 S3P through",
            ports=f"RFC-> {path} (unused RFx in 50 Ohm)",
            switch_state=path,
            network=sw,
        ),
        CascadeStage(
            ref=f"match_body_{band}",
            model="design_b + pa_parts_resim",
            ports="ladder after switch",
            switch_state="-",
            network=match,
        ),
    ]


def build_tx_stages(
    band: str,
    *,
    catalog: dict | None = None,
    vcc: float = 5.0,
    freq: rf.Frequency | None = None,
    parts: dict[str, dict] | None = None,
) -> list[CascadeStage]:
    """TX cascade elements with metadata (UHF U1/FL1 or VHF U2/L11–L13)."""
    catalog = catalog or M.load_all()
    freq = freq or analysis_frequency()
    parts = parts or _load_design_b_parts()
    band = band.upper()

    pe = catalog["PE42820"]
    if vcc not in catalog["GRF5604"]:
        raise KeyError(f"GRF5604 Vcc={vcc} V not in {sorted(catalog['GRF5604'])}")
    lfcn = catalog["LFCN-490+"]["default"]
    rdc = catalog["RDC_mainline"]["default"]

    if band == "UHF":
        u5_path, u7_path = "RF1", "RF2"
        filt_model = "LFCN-490+"
        filt_ref = "FL1"
    elif band == "VHF":
        u5_path, u7_path = "RF2", "RF1"
        filt_model = "lumped L11-L13 ladder"
        filt_ref = "C28/L11..C34"
    else:
        raise ValueError(band)

    u5 = _spdt_fwd(pe, u5_path, freq)
    u5.name = f"U5_{u5_path}"
    filt = band_filter(band, freq, lfcn)
    u7 = _spdt_fwd(pe, u7_path, freq)
    u7.name = f"U7_{u7_path}"
    pa_stages = build_pa_stages(band, catalog=catalog, vcc=vcc, freq=freq, parts=parts)
    u6 = _spdt_rev(pe, "RF1", freq)
    u6.name = "U6_RF1_rev"
    coupler = _interp(rdc, freq)
    coupler.name = "RDC_mainline"

    stages = [
        CascadeStage("U5", "PE42820", f"RFC->{u5_path}", u5_path, u5),
        *pa_stages,
        CascadeStage("U6", "PE42820", "RF1->RFC (TX)", "RF1", u6),
        CascadeStage("U7", "PE42820", f"RFC->{u7_path}", u7_path, u7),
        CascadeStage(filt_ref, filt_model, "2-port filter", "-", filt),
        CascadeStage("U13", "RDC-20-52-10W+", "IN-OUT (CPL term 50)", "-", coupler),
    ]
    return stages


def build_tx(
    band: str,
    *,
    catalog: dict | None = None,
    vcc: float = 5.0,
    freq: rf.Frequency | None = None,
    parts: dict[str, dict] | None = None,
) -> rf.Network:
    """TX cascade for UHF (U1/FL1) or VHF (U2/L11–L13).

    Switch states:
      U5 IN_sel:           UHF=RF1, VHF=RF2
      pin-side PE42820:    UHF=RF2, VHF=RF1  (Design B)
      U6 T/R:              TX=RF1
      U7 band:             UHF=RF2, VHF=RF1
    """
    stages = build_tx_stages(band, catalog=catalog, vcc=vcc, freq=freq, parts=parts)
    ntwk = _cascade([s.network for s in stages])
    ntwk.name = f"TX_{band.upper()}_Vcc{vcc:.1f}"
    return ntwk


def print_tx_chain_s21(band: str, f_mhz: float = 145.0, *, vcc: float = 5.0) -> None:
    """Print each TX stage and cumulative |S21| at f_mhz."""
    catalog = M.load_all()
    parts = _load_design_b_parts()
    freq = analysis_frequency()
    stages = build_tx_stages(band, catalog=catalog, vcc=vcc, freq=freq, parts=parts)
    idx = int(np.argmin(np.abs(freq.f - f_mhz * 1e6)))
    f_actual = freq.f[idx] / 1e6
    print(f"TX_{band.upper()} chain |S21| @ {f_actual:.3f} MHz (index {idx})")
    print(
        f"{'#':>2}  {'ref':<22}  {'model':<42}  {'ports':<36}  {'sw':<6}  {'|S21| dB':>8}"
    )
    cum: rf.Network | None = None
    line = ideal_line(freq)
    for i, st in enumerate(stages, start=1):
        cum = st.network if cum is None else cum ** line ** st.network
        s21_db = 20.0 * np.log10(max(abs(cum.s[idx, 1, 0]), 1e-30))
        print(
            f"{i:2d}  {st.ref:<22}  {st.model:<42}  {st.ports:<36}  "
            f"{st.switch_state:<6}  {s21_db:8.2f}"
        )


def build_rx(
    band: str,
    *,
    catalog: dict | None = None,
    att_u10_db: float = 0.0,
    att_u11_db: float = 0.0,
    freq: rf.Frequency | None = None,
) -> rf.Network:
    """RX cascade antenna -> U12 for UHF or VHF.

    Switch states:
      U7 band: UHF=RF2, VHF=RF1  (filter -> band port -> RFC)
      U6 T/R:  RX=RF2            (RFC -> RF2 -> DSA)
    """
    catalog = catalog or M.load_all()
    freq = freq or analysis_frequency()
    band = band.upper()

    pe = catalog["PE42820"]
    dsa = catalog["PE4312"]
    lfcn = catalog["LFCN-490+"]["default"]
    rdc = catalog["RDC_mainline"]["default"]

    if att_u10_db not in dsa or att_u11_db not in dsa:
        raise KeyError(f"DSA steps must exist in PE4312 catalog ({att_u10_db}, {att_u11_db})")

    coupler = _interp(rdc, freq)
    filt = band_filter(band, freq, lfcn)

    if band == "UHF":
        u7 = _spdt_rev(pe, "RF2", freq)
    else:
        u7 = _spdt_rev(pe, "RF1", freq)

    u6 = _spdt_fwd(pe, "RF2", freq)
    u10 = _interp(dsa[att_u10_db], freq)
    u11 = _interp(dsa[att_u11_db], freq)

    ntwk = _cascade([coupler, filt, u7, u6, u10, u11])
    ntwk.name = f"RX_{band}_att{att_u10_db+att_u11_db:.1f}"
    return ntwk


def network_to_frame(ntwk: rf.Network, state: str) -> pd.DataFrame:
    f_hz = ntwk.f
    s11 = ntwk.s[:, 0, 0]
    s21 = ntwk.s[:, 1, 0]
    return pd.DataFrame(
        {
            "state": state,
            "freq_Hz": f_hz,
            "freq_MHz": f_hz / 1e6,
            "S21_mag": np.abs(s21),
            "S21_dB": 20.0 * np.log10(np.maximum(np.abs(s21), 1e-30)),
            "S11_mag": np.abs(s11),
            "S11_dB": 20.0 * np.log10(np.maximum(np.abs(s11), 1e-30)),
        }
    )


def summarize(df: pd.DataFrame, f_lo: float, f_hi: float) -> dict:
    m = (df["freq_Hz"] >= f_lo) & (df["freq_Hz"] <= f_hi)
    sub = df.loc[m]
    return {
        "S21_dB_min": float(sub["S21_dB"].min()),
        "S21_dB_max": float(sub["S21_dB"].max()),
        "S21_dB_mean": float(sub["S21_dB"].mean()),
        "S11_dB_min": float(sub["S11_dB"].min()),
        "S11_dB_mean": float(sub["S11_dB"].mean()),
    }


def run_all(
    *,
    vcc: float = 5.0,
    att_u10_db: float = 0.0,
    att_u11_db: float = 0.0,
) -> pd.DataFrame:
    catalog = M.load_all()
    parts = _load_design_b_parts()
    freq = analysis_frequency()
    frames = []

    for band in ("UHF", "VHF"):
        tx = build_tx(band, catalog=catalog, vcc=vcc, freq=freq, parts=parts)
        frames.append(network_to_frame(tx, f"TX_{band}"))
        rx = build_rx(
            band,
            catalog=catalog,
            att_u10_db=att_u10_db,
            att_u11_db=att_u11_db,
            freq=freq,
        )
        frames.append(network_to_frame(rx, f"RX_{band}"))

    return pd.concat(frames, ignore_index=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Vcc1 nets from live netlist ===")
    if not LIVE_NETLIST.is_file():
        raise FileNotFoundError(
            f"Missing {LIVE_NETLIST}; export with:\n"
            f"  kicad-cli sch export netlist -o {ROOT / 'netlist' / 'sdr-repeater.net'} "
            "~/SDR-repeater/PCB/sdr-repeater/sdr-repeater.kicad_sch"
        )
    print_vcc1_nets(LIVE_NETLIST)
    print()
    print("=== TX_VHF stage cascade ===")
    print_tx_chain_s21("VHF", f_mhz=145.0)
    print()

    df = run_all()
    csv_path = OUT_DIR / "cascade_sparams.csv"
    pq_path = OUT_DIR / "cascade_sparams.parquet"
    df.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False)

    bands = {
        "VHF": (130e6, 175e6),
        "UHF": (400e6, 480e6),
    }
    print(f"Wrote {csv_path} and {pq_path} ({len(df)} rows)")
    print(f"Sweep: {F_START_HZ/1e6:.0f}–{F_STOP_HZ/1e6:.0f} MHz, {NPOINTS} pts")
    for state, sub in df.groupby("state", sort=True):
        band = "UHF" if "UHF" in state else "VHF"
        stats = summarize(sub, *bands[band])
        print(
            f"{state}: passband {band} "
            f"|S21| mean={stats['S21_dB_mean']:.2f} dB "
            f"(min {stats['S21_dB_min']:.2f}, max {stats['S21_dB_max']:.2f}); "
            f"|S11| mean={stats['S11_dB_mean']:.2f} dB "
            f"(worst {stats['S11_dB_min']:.2f} dB)"
        )


if __name__ == "__main__":
    main()
