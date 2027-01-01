#!/usr/bin/env python3
"""RF net labels for v26_2_clean.

A chain starts only from physical evidence: a coax or antenna connector, an
antenna footprint, or a known RF chip or module with an identified RF pin.
Net names such as LO, PA, IF, TX, RX or ATT never start a chain.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from board_graph_v24 import is_rf_connector, net_class
from v26_1_rf_nets import (
    copper_status_graph,
    copper_status_pcbnew,
    excluded_net,
    possible_rf_name,
)

PLANAR_MARKERS = ("jonahsaunders/planar-studio", "jonahsaunders__planar-studio", "planar-studio")

COAX_RE = re.compile(
    r"(?i)("
    r"(?:^|[^A-Za-z0-9])(?:sma|mcx|mmcx|u\.?fl|ufl|ipex|ipx|bnc|n-type|n_type|n-50|n_50|smb(?!us)|smp)(?:[^A-Za-z0-9]|$)|"
    r"coaxial|coax|coaxfeed|sasf54|tmp-?j\d"
    r")"
)
SMBUS_RE = re.compile(r"(?i)(smbus|i2c)")
ANTENNA_FP_RE = re.compile(
    r"(?i)(chip.?ant|pcb.?ant|antenna|inverted.?f|\bifa\b|wifi.?ant|bt.?ant|ble.?ant|"
    r"dipole|moxon|monopole|patch.?ant|nettie_rf|t[_-]?match)"
)
DIODE_PKG_RE = re.compile(r"(?i)(?:^|[:\\/_-])D_SM[A-C](?:$|[^A-Za-z0-9])")
SKIP_CONN_RE = re.compile(r"(?i)(logo|silk|fiducial|mounting|testpoint|oshw|artwork|graphic)")

RF_PIN_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"rfi|rfo|rfin|rfout|rfio|rf_in|rf_out|rf_p|rf_n|rfp|rfn|rf\d+|"
    r"pa_in|pa_out|"
    r"ant|ant1|ant2|antenna|ant_p|ant_n|"
    r"rx[0-9]*[a-c]_[pn]|tx[0-9]*[a-c]_[pn]|"
    r"rx_rfin|tx_rfout|rfin_[pn]|rfout_[pn]"
    r")(?:[^A-Za-z0-9]|$)"
)
SUPPLY_PIN_RE = re.compile(
    r"(?i)(vdd|vss|vdda|vddd|vssa|vssd|ldo|vr_pa|vbat|vcc|vdda|rbias|vco_)"
)
DIGITAL_PIN_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"mosi|miso|sck|sclk|nss|csn|cs|sda|scl|gpio|dio\d*|irq|reset|rst|"
    r"busy|txen|rxen|enable|en|clk|clock|uart|usb|spi|i2c|swd|"
    r"lpf_s\d*|lo_s\d*|oeb|cal_en|"
    r"bypass|ctrl|vctl|vctrl|vc\d+|sel"
    r")(?:[^A-Za-z0-9]|$)"
)
DIGITAL_NET_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"busy|dio\d*|mosi|miso|sck|nss|csn|reset|irq"
    r")(?:[^A-Za-z0-9]|$)"
)

# Chip names are matched at the start of a word in the part value.
# Package names such as PGA120 are not RF chips.
RF_CHIP_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"sx125|sx126|sx127|sx128|cc110|cc1200|cc1201|rfm9|rfm6|"
    r"si4432|si446|si4455|si4431|tnt-?71|tnt71|dcf77|ad831|"
    r"nrf24|nrf52|nrf54|at86rf|sa818|lr1121|e22-|core1262|"
    r"ad936|adf4|trf3|pe425|pe431|sky13|bga28|bga61|pga-\d|mpga-?\d|"
    r"grf55|grf56|spf5|lfcn|lg77|max26|adl55|hma|mga-|spf|"
    r"rfpa|rfsw|wififem"
    r")"
)
RF_MODULE_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])(rfm9|rfm6|e22-|e220|e32-|sx1262|lora.?mod|lora127|nrf24l01.?breakout|"
    r"ra-0|wio-sx1262|rf.?module|e07-m1101|e01-ml01|e73-2g4|ms88sf2|core1262|"
    r"heltec|rak3172|rak11300|wifi.?lora|wifi.?kit|esp32|dcf77|tnt-?71|mdbt)"
)
PACKAGE_NAME_RE = re.compile(
    r"(?i)^(?:pga|bga|qfn|dfn|soic|sop|tssop|lqfp|tqfp|qfp|dip|sot|wlcsp|csp|lga|vqfn)\d"
)
RF_DEVICE_WORD_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9])("
    r"lna|rf.?pa|mixer.?ic|saw|bpf|atten|attenuator|balun|transceiver|m687"
    r")(?:[^A-Za-z0-9]|$)"
)

GATE_DRIVER_RE = re.compile(
    r"(?i)(gate.?driver|half.?bridge.?driver|ir21\d\d|ucc27|irs\d|fan73|"
    r"hip\d|egd|2ed|ucc27|lm510|ncp51|irt\d)"
)
POWER_FET_RE = re.compile(
    r"(?i)(irl[0-9]|irf[0-9]|bsc[0-9]|si[0-9]{2,}|aon|ntd|std\d|"
    r"power.?mos|mosfet|gan.?fet|gs665|epc\d|tia?gan)"
)
RF_FET_RE = re.compile(r"(?i)(bfp|bfr|bfg|mrf|blf|srf|rd\d|mw6|mrfe|pgf)")
TRANSFORMER_RE = re.compile(r"(?i)(transformer|xfmr|planar.?tx|gate.?drive.?xfmr|\bxfm\b)")
RECTIFIER_RE = re.compile(r"(?i)(rectif|bridge.?rect|schottky.?rect)")

# Datasheet RF pin numbers for chips that often have unnamed nets.
RF_PIN_MAP = {
    "sx1262": {"21", "22", "23"},
    "sx1261": {"21", "22", "23"},
    "sx1276": {"1"},
    "sx1278": {"1"},
    "sx1280": {"1", "2"},
    "rfm95": {"9"},
    "rfm96": {"9"},
    "rfm98": {"9"},
    "cc1101": {"12", "13"},
    "pe4259": {"1", "3", "5"},
    "nrf24l01": {"12", "13"},
    "e22-900": {"21"},
}


def is_planar_studio(graph: dict) -> bool:
    blob = " ".join(
        str(graph.get(k) or "")
        for k in ("pcb", "repo", "family_key", "corrected_pcb")
    ).lower()
    return any(m in blob for m in PLANAR_MARKERS)


def _fp_leaf(part: dict) -> str:
    fp = str(part.get("footprint") or "")
    return fp.split(":")[-1]


def _blob(part: dict) -> str:
    return f"{part.get('reference') or ''} {part.get('value') or ''} {_fp_leaf(part)}"


def _value_text(part: dict) -> str:
    return str(part.get("value") or "")


def _chip_match_text(part: dict) -> str:
    """Part value, plus a footprint leaf only when it is not a package name."""
    value = _value_text(part)
    leaf = _fp_leaf(part)
    if PACKAGE_NAME_RE.search(leaf):
        return value
    return f"{value} {leaf}"


def _is_header_connector(part: dict) -> bool:
    fp = f"{_fp_leaf(part)} {part.get('footprint') or ''}"
    return bool(re.search(r"(?i)(jst_|pinheader|pinsocket|pin_header)", fp))


def _kind(part: dict) -> str:
    return str(part.get("kind") or "")


def _short_ident(part: dict) -> str:
    value = str(part.get("value") or "")
    if len(value) > 40:
        value = ""
    return f"{part.get('reference') or ''} {value} {_fp_leaf(part)} {part.get('footprint') or ''}"


def is_coax_or_antenna_connector(part: dict) -> bool:
    ident = _short_ident(part)
    full = f"{part.get('reference') or ''} {part.get('value') or ''} {part.get('footprint') or ''}"
    if SKIP_CONN_RE.search(ident) or DIODE_PKG_RE.search(ident):
        return False
    if re.search(r"(?i)(smbus|i2c)", full) and not re.search(r"(?i)(sma|mcx|mmcx|u\.?fl|bnc|coaxial)", full):
        return False
    if _kind(part) == "diode" or str(part.get("reference") or "").upper().startswith("D"):
        return False
    n_pads = int(part.get("n_pads") or len(part.get("pads") or []))
    if n_pads <= 0:
        return False
    if SMBUS_RE.search(ident) or re.search(r"(?i)(usb|jst_|pinheader|pinsocket)", ident):
        # USB and pin-header pigtails are not coax connectors.
        if not COAX_RE.search(f"{_fp_leaf(part)} {part.get('reference') or ''}"):
            return False
    fp_blob = f"{_fp_leaf(part)} {part.get('footprint') or ''}"
    coax_fp = bool(
        re.search(
            r"(?i)(?:^|[^A-Za-z0-9])(?:sma|mcx|mmcx|u\.?fl|ufl|bnc|coax|connector_coaxial|pigtail|sasf54|tmp-?j\d)(?:[^A-Za-z]|$)",
            fp_blob,
        )
    )
    if n_pads > 28 and not coax_fp:
        return False
    if part.get("rf_connector") or is_rf_connector(part):
        return True
    if COAX_RE.search(ident) or coax_fp:
        kind = _kind(part)
        ref = str(part.get("reference") or "")
        if kind in {"connector", "other"} or ref.upper().startswith(("J", "P", "AE")):
            return True
        if n_pads <= 6:
            return True
    return False


def is_antenna_footprint(part: dict) -> bool:
    fp = f"{_fp_leaf(part)} {part.get('footprint') or ''}"
    value = str(part.get("value") or "")
    ref = str(part.get("reference") or "")
    n_pads = int(part.get("n_pads") or len(part.get("pads") or []))
    if n_pads <= 0 or n_pads > 8:
        return False
    if SKIP_CONN_RE.search(f"{value} {fp}"):
        return False
    if _kind(part) in {"resistor", "capacitor", "inductor", "ferrite"}:
        return False
    if ANTENNA_FP_RE.search(fp):
        return True
    if ref.upper().startswith(("AE", "ANT")) and n_pads <= 4:
        return True
    if len(value) <= 40 and ANTENNA_FP_RE.search(value) and _kind(part) in {"connector", "other", ""}:
        return True
    return False


def _chip_key(part: dict) -> str | None:
    blob = _chip_match_text(part).lower()
    module = bool(RF_MODULE_RE.search(_chip_match_text(part)) or re.search(r"(?i)(ra-0|rf.?module|lora.?mod)", blob))
    for key in RF_PIN_MAP:
        if key not in blob:
            continue
        # Bare-IC datasheet numbers do not apply to modules with their own pinout.
        if module and key.startswith(("sx125", "sx126", "sx127", "sx128", "cc110", "nrf24")):
            continue
        return key
    return None


def is_rf_block(part: dict) -> bool:
    value = str(part.get("value") or "")
    fp = _fp_leaf(part)
    if len(value) > 32:
        value = ""
    blob = f"{value} {fp}"
    if _kind(part) not in {"ic", "other", "filter", "switch", ""}:
        return False
    if re.search(r"(?i)(sw_push|sw_spdt|switch_spdt|spdt_x|button|tactile|tact|push|encoder|spdt)", blob):
        return False
    if re.search(r"(?i)(sky13|pe425|masw|rfsw|as179|spf50|coupler|0900cf|0910cf)", blob):
        return True
    return bool(re.search(r"(?i)(?:^|[^A-Za-z0-9])(lna|saw|switch|mixer)(?:[^A-Za-z0-9]|$)", blob))


def _inductor_uh(part: dict) -> float | None:
    if _kind(part) not in {"inductor", "ferrite"}:
        return None
    text = str(part.get("value") or "").strip().lower().replace(" ", "")
    match = re.match(r"^([0-9]*\.?[0-9]+)(uh|u|nh|n|mh|m)?h?$", text)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2) or "uh"
    if unit in {"nh", "n"}:
        return value / 1000.0
    if unit in {"mh", "m"}:
        return value * 1000.0
    return value


def is_bias_choke(part: dict) -> bool:
    uh = _inductor_uh(part)
    if uh is None or uh < 1.0:
        return False
    nets = [pad.get("net_name") or "" for pad in part.get("pads") or []]
    return any(net_is_supply_name(n) or n.upper() in {"VAA", "VCC", "VDD", "+3V3", "+5V"} or n.startswith("+") for n in nets)


def is_known_rf_chip(part: dict) -> bool:
    kind = _kind(part)
    ref = str(part.get("reference") or "")
    fp = f"{_fp_leaf(part)} {part.get('footprint') or ''}"
    chip_text = _chip_match_text(part)
    if kind in {"resistor", "capacitor", "inductor", "ferrite", "mechanical", "diode"}:
        return False
    # A JST or pin header is not RF evidence just because its value mentions DCF77.
    if _is_header_connector(part):
        header_text = re.sub(r"(?i)dcf77", " ", chip_text)
        if not (
            RF_MODULE_RE.search(header_text)
            or RF_CHIP_RE.search(header_text)
            or re.search(r"(?i)(rf.?module|lora)", fp)
        ):
            return False
    if ref.upper().startswith(("H", "MH")) or re.search(r"(?i)(mountinghole|mounting_hole|logo|tag-?connect|swd)", fp):
        return False
    if kind == "switch" and not re.search(r"(?i)(sky13|pe425|masw|rfsw|as179)", chip_text):
        return False
    if kind == "connector" and not (
        is_coax_or_antenna_connector(part)
        or is_antenna_footprint(part)
        or re.search(r"(?i)(rf.?module|lora.?mod|wio-sx)", fp)
    ):
        return False
    if kind in {"filter"}:
        return True
    if is_rf_block(part):
        return True
    if RF_CHIP_RE.search(chip_text) or RF_MODULE_RE.search(chip_text) or RF_DEVICE_WORD_RE.search(chip_text):
        return True
    return False


def is_gate_driver(part: dict) -> bool:
    return bool(GATE_DRIVER_RE.search(_blob(part)))


def is_power_mosfet(part: dict) -> bool:
    blob = _blob(part)
    if RF_FET_RE.search(blob):
        return False
    if _kind(part) != "transistor" and not str(part.get("reference") or "").upper().startswith("Q"):
        return False
    return bool(POWER_FET_RE.search(blob))


def is_rf_balun(part: dict) -> bool:
    blob = _blob(part)
    return bool(re.search(r"(?i)(?:^|[^A-Za-z0-9])(balun|etc1-|tc1-|wb\d+|hh\d+)", blob))


def is_power_transformer(part: dict) -> bool:
    blob = _blob(part)
    if is_rf_balun(part):
        return False
    ref = str(part.get("reference") or "")
    if TRANSFORMER_RE.search(blob):
        return True
    if ref.upper().startswith("T") and _kind(part) in {"other", "inductor"} and int(part.get("n_pads") or 0) >= 4:
        # Planar power transformers use T refs. RF baluns are excluded above.
        if re.search(r"(?i)(power|gate|flyback|planar|ee\d|etd|pq\d)", blob):
            return True
        return False
    return False


def is_rectifier(part: dict) -> bool:
    if RECTIFIER_RE.search(_blob(part)):
        return True
    if _kind(part) != "diode":
        return False
    nets = [pad.get("net_name") or "" for pad in part.get("pads") or []]
    classes = {net_class(n) for n in nets if n}
    return "power" in classes and not any(possible_rf_name(n) for n in nets)


def is_crystal(part: dict) -> bool:
    blob = _blob(part)
    if re.search(r"(?i)(saw|filter|balun)", blob):
        return False
    return _kind(part) == "crystal" or bool(re.search(r"(?i)(crystal|xtal|resonator)", blob))


CRYSTAL_PIN_RE = re.compile(r"(?i)(?:^|[^A-Za-z0-9])(xta|xtb|xtal|xtalp|xtaln)(?:[^A-Za-z0-9]|$)")


def net_is_bias_or_clock(graph_parts_on_net: list[tuple[dict, dict]]) -> bool:
    """True when the net is a radio supply, crystal, or digital pin and has no RF pin."""
    if any(is_coax_or_antenna_connector(part) or is_antenna_footprint(part) for part, _pad in graph_parts_on_net):
        return False
    saw_block = False
    saw_rf = False
    for part, pad in graph_parts_on_net:
        if identified_rf_pin(part, pad) and not excluded_net(pad.get("net_name") or ""):
            saw_rf = True
        func = _pad_func(pad)
        if (is_crystal(part) or (is_stop_part(part) and not is_analog_mux(part))) and not is_rf_balun(part):
            saw_block = True
        if func and (SUPPLY_PIN_RE.search(func) or CRYSTAL_PIN_RE.search(func) or DIGITAL_PIN_RE.search(func)):
            if not RF_PIN_RE.search(func):
                saw_block = True
        # An unidentified radio pin is not by itself a bias pin. Supply and
        # digital pin functions are handled above.
    return saw_block and not saw_rf


def net_is_supply_name(name: str) -> bool:
    return bool(re.search(
        r"(?i)(?:^|/)(vd|vdd|vcc|vss|vee|avdd|dvdd|vbat|vdda|vddd|vref|vgg|vpa|ntc|buck_fb|lfb|vfb|lna_fb)(?:$|[0-9_])",
        name or "",
    )) or bool(re.search(r"(?i)(vgg|vpa|vref|buck_fb|lna_fb|_lfb|_vfb|vpa_sense)", name or ""))


def is_analog_mux(part: dict) -> bool:
    return bool(re.search(r"(?i)(74cbtlv|74hc405|74lvc1g3157|fsa3157|dg4\d)", _blob(part)))


def is_stop_part(part: dict) -> bool:
    return (
        is_gate_driver(part)
        or is_power_mosfet(part)
        or is_power_transformer(part)
        or is_rectifier(part)
        or is_crystal(part)
    )


def _pad_func(pad: dict) -> str:
    return " ".join(
        str(pad.get(k) or "")
        for k in ("pinfunction", "pin_function", "function", "name", "pin_name")
    )


def identified_rf_pin(part: dict, pad: dict) -> str | None:
    func = _pad_func(pad)
    net = pad.get("net_name") or ""
    number = str(pad.get("number") or "")
    if excluded_net(net):
        return None
    if func and SUPPLY_PIN_RE.search(func):
        return None
    if func and DIGITAL_PIN_RE.search(func) and not RF_PIN_RE.search(func):
        return None
    if func and RF_PIN_RE.search(func):
        return f"pin_function:{func.strip()}"
    blob = _blob(part)
    if (_kind(part) in {"filter"} or re.search(r"(?i)(saw|bpf|lpf|hpf)", blob)) and func:
        if re.search(r"(?i)(?:^|[^A-Za-z0-9])(in|out|rf.?in|rf.?out)(?:[^A-Za-z0-9]|$)", func):
            return f"filter_pin:{func.strip()}"
    key = _chip_key(part)
    if key and number in RF_PIN_MAP.get(key, set()):
        return f"datasheet_pin:{key}:{number}"
    if net and RF_PIN_RE.search(net) and not excluded_net(net) and not SUPPLY_PIN_RE.search(net):
        return f"rf_pin_net:{net}"
    return None


def is_digital_pin(part: dict, pad: dict) -> bool:
    func = _pad_func(pad)
    net = pad.get("net_name") or ""
    if identified_rf_pin(part, pad):
        return False
    if func and DIGITAL_PIN_RE.search(func):
        return True
    if DIGITAL_NET_RE.search(net or ""):
        return True
    if re.search(r"(?i)(bypass|vctl|vctrl|_ctrl|ctrl_|ant_dc|smps|boot0|vbt)", net or ""):
        return True
    if re.search(r"(?i)(?:^|/)ctl", net or ""):
        return True
    if net_is_supply_name(net) or re.search(r"(?i)(?:^|/)(ain\d|p[0-3]|leg_p\d|lpf_s\d*|lo_s\d*|lpf_oe|cal_en|cal_in)$", net or ""):
        return True
    if excluded_net(net):
        return True
    if is_rf_block(part) or _kind(part) in {"filter", "switch"} or re.search(r"(?i)(saw|filter)", _blob(part)):
        if func and (SUPPLY_PIN_RE.search(func) or DIGITAL_PIN_RE.search(func)) and not RF_PIN_RE.search(func):
            return True
        return False
    if is_known_rf_chip(part) and not (
        is_coax_or_antenna_connector(part) or is_antenna_footprint(part)
    ):
        # On a radio chip, only an identified RF pin continues the chain.
        return True
    if (
        _kind(part) not in {"resistor", "capacitor", "inductor", "ferrite", "filter", "switch"}
        and not is_rf_block(part)
        and not re.search(r"(?i)(saw|filter|lna|spf|coupler|0900|0910)", _blob(part))
        and any(identified_rf_pin(part, other) for other in (part.get("pads") or []))
    ):
        return True
    if func and re.search(r"(?i)(?:^|[^A-Za-z0-9])(enbl|vpos|vset|vgg|fltr|v_up|v_dn)(?:[^A-Za-z0-9]|$)", func):
        return True
    return False


def _is_series_passive(part: dict) -> bool:
    # Some boards use a custom copper layer name, so the copper flag can be false
    # even when the pad has a net. Series detection uses numbered pads with nets.
    pads = [p for p in (part.get("pads") or []) if p.get("number") and (p.get("net_name") or "")]
    numbered = {(p.get("number"), p.get("net_name")) for p in pads}
    return _kind(part) in {"resistor", "inductor", "capacitor", "ferrite"} and len(numbered) == 2


def _is_rf_continue_part(part: dict) -> bool:
    if is_stop_part(part):
        return False
    if is_coax_or_antenna_connector(part) or is_antenna_footprint(part) or is_known_rf_chip(part):
        return True
    if is_rf_balun(part) or is_analog_mux(part):
        return True
    if _kind(part) in {"filter", "switch"}:
        blob = _blob(part)
        if re.search(r"(?i)(button|tactile|push|dip.?sw)", blob):
            return False
        return True
    return False


def attach_pin_functions(graph: dict, board) -> None:
    if board is None:
        return
    by_ref: dict[str, list] = defaultdict(list)
    try:
        fps = list(board.GetFootprints())
    except Exception:
        return
    for fp in fps:
        ref = fp.GetReference()
        for pad in fp.Pads():
            rec = {"number": str(pad.GetNumber() or ""), "pinfunction": "", "name": ""}
            try:
                rec["pinfunction"] = pad.GetPinFunction() or ""
            except Exception:
                rec["pinfunction"] = ""
            try:
                rec["name"] = pad.GetName() or ""
            except Exception:
                rec["name"] = ""
            by_ref[ref].append(rec)
    for part in graph.get("parts") or []:
        pads_src = by_ref.get(part.get("reference") or "") or []
        used = set()
        for pad in part.get("pads") or []:
            num = str(pad.get("number") or "")
            match = None
            for i, src in enumerate(pads_src):
                if i in used:
                    continue
                if src["number"] == num:
                    match = src
                    used.add(i)
                    break
            if match:
                if match.get("pinfunction"):
                    pad["pinfunction"] = match["pinfunction"]
                if match.get("name"):
                    pad["pin_name"] = match["name"]


def _coax_has_signal(part: dict) -> bool:
    for pad in part.get("pads") or []:
        net = pad.get("net_name") or ""
        if not net or excluded_net(net) or str(net).startswith("unconnected"):
            continue
        if net_is_supply_name(net) or is_digital_pin(part, pad):
            continue
        if re.search(r"(?i)(?:^|/)(en|enable|ctrl|ctl)(?:$|[0-9_])", net):
            continue
        return True
    return False


def _starts(parts: list[dict]) -> tuple[list[dict], list[dict]]:
    starts = []
    unclear = []
    for part in parts:
        ref = part.get("reference") or ""
        if not ref:
            continue
        if is_coax_or_antenna_connector(part) and _coax_has_signal(part):
            starts.append(
                {
                    "ref": ref,
                    "evidence": "coax_or_antenna_connector",
                    "detail": f"{part.get('value') or ''} {part.get('footprint') or ''}".strip(),
                }
            )
            continue
        if is_antenna_footprint(part):
            starts.append(
                {
                    "ref": ref,
                    "evidence": "antenna_footprint",
                    "detail": f"{part.get('value') or ''} {part.get('footprint') or ''}".strip(),
                }
            )
            continue
        if not is_known_rf_chip(part):
            continue
        pin_hits = []
        for pad in part.get("pads") or []:
            why = identified_rf_pin(part, pad)
            net = pad.get("net_name") or ""
            if why and net and not str(net).startswith("unconnected") and not excluded_net(net):
                pin_hits.append((pad, why))
        if pin_hits:
            pad, why = pin_hits[0]
            starts.append(
                {
                    "ref": ref,
                    "evidence": "known_rf_chip_identified_rf_pin",
                    "detail": why,
                    "pin": pad.get("number"),
                    "net": pad.get("net_name"),
                }
            )
        else:
            unclear.append(
                {
                    "ref": ref,
                    "reason": "known_rf_chip_without_identified_rf_pin",
                    "detail": f"{part.get('value') or ''} {part.get('footprint') or ''}".strip(),
                }
            )
    return starts, unclear


def retrace_rf_chain(graph: dict) -> dict:
    parts = graph.get("parts") or []
    for part in parts:
        part["rf_connector"] = bool(is_coax_or_antenna_connector(part))
    # Panel boards reuse references, so walk by part index rather than ref.
    pads_on_net: dict[str, list[tuple[int, int, dict]]] = defaultdict(list)
    for pi, part in enumerate(parts):
        for i, pad in enumerate(part.get("pads") or []):
            name = pad.get("net_name") or ""
            if name and not str(name).startswith("unconnected"):
                pads_on_net[name].append((pi, i, pad))

    if is_planar_studio(graph):
        info = {
            "starts": [],
            "start_part": None,
            "evidence": "repo_exception_planar_studio_power_or_non_rf",
            "uncertain": False,
            "rf_refs": [],
            "order": [],
            "order_index": {},
            "n_rf": 0,
            "links": [],
            "reasons": {},
            "unclear": [],
        }
        graph["rf"] = info
        graph["n_rf"] = 0
        for part in parts:
            part["rf"] = False
        return info

    starts, unclear = _starts(parts)
    chain: list[str] = []
    chain_idx: list[int] = []
    seen_ref: set[str] = set()
    seen_pi: set[int] = set()
    seen_pad: set[tuple[int, int]] = set()
    links: list[dict[str, str]] = []
    reasons: dict[str, str] = {}
    queue: list[tuple[int, int]] = []

    def add_chain(pi: int, reason: str) -> None:
        part = parts[pi]
        ref = part.get("reference") or ""
        if pi not in seen_pi:
            seen_pi.add(pi)
            chain_idx.append(pi)
        if ref and ref not in seen_ref:
            seen_ref.add(ref)
            chain.append(ref)
            reasons[ref] = reason

    def mates_of(name: str) -> list[tuple[dict, dict]]:
        return [(parts[pj], p) for pj, _i, p in (pads_on_net.get(name) or [])]

    start_refs = []
    start_indices = []
    for rec in starts:
        ref = rec["ref"]
        start_refs.append(ref)
    for pi, part in enumerate(parts):
        ref = part.get("reference") or ""
        rec = next((s for s in starts if s["ref"] == ref and (
            is_coax_or_antenna_connector(part) or is_antenna_footprint(part) or is_known_rf_chip(part)
        )), None)
        if rec is None:
            continue
        start_indices.append(pi)
        add_chain(pi, rec["evidence"])
        for i, pad in enumerate(part.get("pads") or []):
            net = pad.get("net_name") or ""
            if excluded_net(net) or not net:
                continue
            if is_known_rf_chip(part) and not (
                is_coax_or_antenna_connector(part) or is_antenna_footprint(part) or _kind(part) in {"filter", "switch"}
            ):
                if not identified_rf_pin(part, pad):
                    continue
            if is_digital_pin(part, pad) and not identified_rf_pin(part, pad):
                continue
            queue.append((pi, i))

    while queue:
        pi, idx = queue.pop(0)
        if (pi, idx) in seen_pad:
            continue
        seen_pad.add((pi, idx))
        part = parts[pi]
        ref = part.get("reference") or ""
        pads = part.get("pads") or []
        if idx >= len(pads):
            continue
        pad = pads[idx]
        net = pad.get("net_name") or ""
        if excluded_net(net):
            continue
        if is_digital_pin(part, pad) and not identified_rf_pin(part, pad):
            continue
        for opi, oidx, opad in pads_on_net.get(net) or []:
            if opi == pi:
                continue
            op = parts[opi]
            oref = op.get("reference") or ""
            if (_kind(op) == "mechanical") or is_stop_part(op):
                continue
            if is_digital_pin(op, opad) and not identified_rf_pin(op, opad):
                continue
            continue_walk = False
            reason = ""
            if is_bias_choke(op):
                continue
            if _is_series_passive(op):
                opads = op.get("pads") or []
                other_nets = [
                    p.get("net_name") or ""
                    for i, p in enumerate(opads)
                    if i != oidx and (p.get("number") or "") != (opad.get("number") or "")
                ]
                if other_nets and all(excluded_net(n) or not n or net_is_supply_name(n) for n in other_nets):
                    continue
                blocked = False
                for n in other_nets:
                    if net_is_supply_name(n) or net_is_bias_or_clock(mates_of(n)):
                        blocked = True
                        break
                if blocked:
                    continue
                continue_walk = True
                reason = "series part on RF net " + net
            elif identified_rf_pin(op, opad) or _is_rf_continue_part(op):
                if is_known_rf_chip(op) and not (
                    identified_rf_pin(op, opad) or is_coax_or_antenna_connector(op) or _kind(op) in {"filter", "switch"}
                    or is_rf_block(op) or re.search(r"(?i)(saw|filter)", _blob(op))
                ):
                    continue
                continue_walk = True
                reason = "RF part on RF net " + net
            if not continue_walk:
                continue
            add_chain(opi, reason)
            links.append({"a": f"{ref}.{pad.get('number')}", "net": net, "b": f"{oref}.{opad.get('number')}"})
            opads = op.get("pads") or []
            if _is_series_passive(op):
                for k, npad in enumerate(opads):
                    if k == oidx:
                        continue
                    if (npad.get("number") or "") == (opad.get("number") or "") and k != oidx:
                        continue
                    nnet = npad.get("net_name") or ""
                    if excluded_net(nnet) or net_is_supply_name(nnet):
                        continue
                    if (opi, k) not in seen_pad:
                        queue.append((opi, k))
                continue
            for k, npad in enumerate(opads):
                nnet = npad.get("net_name") or ""
                if excluded_net(nnet):
                    continue
                if is_digital_pin(op, npad) and not identified_rf_pin(op, npad):
                    continue
                others = [pj for pj, _i, _p in (pads_on_net.get(nnet) or []) if pj != opi]
                continues = False
                if identified_rf_pin(op, npad):
                    continues = True
                elif (
                    _kind(op) in {"filter", "switch"}
                    or is_coax_or_antenna_connector(op)
                    or is_rf_balun(op)
                    or re.search(r"(?i)(saw|filter)", _blob(op))
                ):
                    continues = True
                elif any(_is_rf_continue_part(parts[pj]) or _is_series_passive(parts[pj]) for pj in others):
                    continues = True
                if continues and (opi, k) not in seen_pad:
                    queue.append((opi, k))

    start_part = None
    evidence = starts[0]["evidence"] if starts else None
    start_has_signal = False
    for pi in start_indices:
        part = parts[pi]
        signal = False
        for pad in part.get("pads") or []:
            net = pad.get("net_name") or ""
            if net and not excluded_net(net):
                signal = True
                break
        if signal:
            start_part = part.get("reference")
            rec = next((s for s in starts if s["ref"] == start_part), None)
            evidence = rec["evidence"] if rec else evidence
            start_has_signal = True
            break
    if start_part is None and start_refs:
        start_part = start_refs[0]
    uncertain = False
    rf_named_port = False
    for part in parts:
        for pad in part.get("pads") or []:
            net = pad.get("net_name") or ""
            if re.search(r"(?i)(?:^|[^A-Za-z0-9])(rf_in|rf_out|rfin|rfout)(?:[^A-Za-z0-9]|$)", net):
                rf_named_port = True
    if not starts and unclear:
        uncertain = True
        evidence = "uncertain"
    elif not starts and rf_named_port:
        uncertain = True
        evidence = "uncertain"
    elif starts and not start_has_signal:
        uncertain = True
        evidence = "uncertain"
    elif not starts:
        evidence = "no_physical_rf_start"
    info = {
        "starts": start_refs,
        "start_records": starts,
        "start_part": start_part,
        "evidence": evidence,
        "uncertain": uncertain,
        "rf_refs": chain,
        "rf_part_indices": chain_idx,
        "order": chain,
        "order_index": {ref: i for i, ref in enumerate(chain)},
        "n_rf": len(chain),
        "links": links,
        "reasons": reasons,
        "unclear": unclear,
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
    parts = graph.get("parts") or []
    pads_on_net: dict[str, list[tuple[int, int, dict]]] = defaultdict(list)
    for pi, part in enumerate(parts):
        for i, pad in enumerate(part.get("pads") or []):
            name = pad.get("net_name") or ""
            if name and not str(name).startswith("unconnected"):
                pads_on_net[name].append((pi, i, pad))

    def mates(name: str) -> list[tuple[dict, dict]]:
        return [(parts[pi], p) for pi, _i, p in (pads_on_net.get(name) or [])]

    for rec in info.get("links") or []:
        net = rec.get("net") or ""
        if net and not excluded_net(net) and not net_is_bias_or_clock(mates(net)):
            names.add(net)
    chain_idx = info.get("rf_part_indices")
    if chain_idx is None:
        refs = set(info.get("rf_refs") or [])
        chain_idx = [i for i, part in enumerate(parts) if (part.get("reference") or "") in refs]
    if not chain_idx:
        return names
    for pi in chain_idx:
        part = parts[pi]
        for pad in part.get("pads") or []:
            name = pad.get("net_name") or ""
            if not name or excluded_net(name) or DIGITAL_NET_RE.search(name):
                continue
            if net_is_bias_or_clock(mates(name)):
                continue
            if identified_rf_pin(part, pad):
                names.add(name)
            elif is_coax_or_antenna_connector(part) or is_antenna_footprint(part) or is_rf_balun(part):
                if not is_digital_pin(part, pad):
                    names.add(name)
    # Series RF passives keep both signal pads. Bias and supply nets stay out.
    changed = True
    while changed:
        changed = False
        for pi in chain_idx:
            part = parts[pi]
            if not _is_series_passive(part):
                continue
            pad_nets = [p.get("net_name") or "" for p in part.get("pads") or []]
            if not any(n in names for n in pad_nets):
                continue
            for name in pad_nets:
                if not name or name in names or excluded_net(name) or DIGITAL_NET_RE.search(name):
                    continue
                if re.search(r"(?i)(bias|vbias|vcc|vdd|vss)", name) or net_is_supply_name(name):
                    continue
                if net_is_bias_or_clock(mates(name)):
                    continue
                names.add(name)
                changed = True
    def blocked_name(name: str) -> bool:
        if DIGITAL_NET_RE.search(name):
            return True
        if re.search(r"(?i)(bypass|vctl|vctrl|_ctrl|ctrl_|ant_dc|smps|boot0|vbt|vgg|vpa|vref|buck_fb|lna_fb)", name):
            return True
        if net_is_supply_name(name):
            return True
        if re.search(r"(?i)(?:^|/)(ain\d|p[0-3]|leg_p\d)$", name):
            return True
        if re.search(r"(?i)(?:^|/)ctl", name):
            return True
        return False

    return {n for n in names if n and not excluded_net(n) and not blocked_name(n)}


def classify_graph_nets(graph: dict) -> dict[str, dict]:
    retrace_rf_chain(graph)
    rf_names = chain_nets(graph)
    if is_planar_studio(graph) or (graph.get("rf") or {}).get("uncertain"):
        rf_names = set()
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
    info = graph.get("rf") or {}
    if is_planar_studio(graph):
        graph["placement_kind"] = "general_placement"
        graph["rf_label_evidence"] = "repo_exception_planar_studio_power_or_non_rf"
    elif info.get("uncertain"):
        graph["placement_kind"] = "general_placement"
        graph["rf_label_evidence"] = "uncertain"
    elif info.get("rf_refs"):
        graph["placement_kind"] = "rf_placement"
        graph["rf_label_evidence"] = info.get("evidence")
    else:
        graph["placement_kind"] = "general_placement"
        graph["rf_label_evidence"] = info.get("evidence") or "no_physical_rf_start"
    graph["rf_start_part"] = info.get("start_part")
    graph["rf_uncertain"] = bool(info.get("uncertain"))
    return out


def label_rf_nets(graph: dict, board=None) -> dict:
    if board is not None:
        attach_pin_functions(graph, board)
    classes = classify_graph_nets(graph)
    rf_nets = {}
    possible = {}
    counts = {"routed": 0, "partly_routed": 0, "open": 0, "possible_rf": 0, "rf": 0}
    if is_planar_studio(graph) or graph.get("rf_uncertain"):
        for name, rec in classes.items():
            if rec.get("possible_rf"):
                possible[name] = {"reason": "name_match_only_not_on_traced_rf_chain"}
                counts["possible_rf"] += 1
        graph["rf_nets"] = {}
        graph["possible_rf_nets"] = possible
        graph["rf_net_counts"] = counts
        graph["n_rf"] = 0
        return counts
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


def synthetic_half_bridge() -> dict:
    def part(ref, kind, value, fp, pads):
        return {
            "reference": ref,
            "kind": kind,
            "value": value,
            "footprint": fp,
            "n_pads": len(pads),
            "pads": [{"number": str(i + 1), "net_name": n} for i, n in enumerate(pads)],
        }

    parts = [
        part("U1", "ic", "IR2104", "Package_SO:SOIC-8", ["LO_A", "HO_A", "GND", "+12V"]),
        part("Q1", "transistor", "IRF540N", "Package_TO_SOT_SMD:TO-252", ["HO_A", "SW_A", "+48V"]),
        part("Q2", "transistor", "IRF540N", "Package_TO_SOT_SMD:TO-252", ["LO_A", "GND", "SW_A"]),
        part("R1", "resistor", "10", "R_0603", ["GH_A", "HO_A"]),
    ]
    nets = {}
    for p in parts:
        for pad in p["pads"]:
            nets.setdefault(pad["net_name"], {"pads": []})
    return {"pcb": "synthetic/half_bridge.kicad_pcb", "parts": parts, "nets": nets, "repo": "synthetic"}


def synthetic_unnamed_radio() -> dict:
    def part(ref, kind, value, fp, pads):
        return {
            "reference": ref,
            "kind": kind,
            "value": value,
            "footprint": fp,
            "n_pads": len(pads),
            "pads": [{"number": str(i + 1), "net_name": n} for i, n in enumerate(pads)],
        }

    parts = [
        part("J1", "connector", "SMA", "Connector_Coaxial:SMA_Amphenol_132134_Vertical", ["Net-(C1-Pad1)", "GND"]),
        part("C1", "capacitor", "10p", "C_0402", ["Net-(C1-Pad1)", "Net-(L1-Pad1)"]),
        part("L1", "inductor", "8n2", "L_0402", ["Net-(L1-Pad1)", "Net-(U1-Pad21)"]),
        {
            "reference": "U1",
            "kind": "ic",
            "value": "SX1262",
            "footprint": "Package_DFN_QFN:QFN-24",
            "n_pads": 4,
            "pads": [
                {"number": "21", "net_name": "Net-(U1-Pad21)", "pinfunction": "RFI_P"},
                {"number": "1", "net_name": "+3V3"},
                {"number": "16", "net_name": "MOSI", "pinfunction": "MOSI"},
                {"number": "2", "net_name": "GND"},
            ],
        },
    ]
    nets = {}
    for p in parts:
        for pad in p["pads"]:
            nets.setdefault(pad["net_name"], {"pads": []})
    return {"pcb": "synthetic/radio.kicad_pcb", "parts": parts, "nets": nets, "repo": "synthetic"}
