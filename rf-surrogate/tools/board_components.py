"""Recover board component records from local KiCad and chain files.

Ideal cascade parts stay in components.json. This module only reads source
boards, sample boards, schematics, and chain JSON already on disk.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from kicad_pcb_parse import load_board_from_text

ROOT = Path(__file__).resolve().parents[1]
CHAIN_DIRS = (ROOT / "reference" / "chains", ROOT / "data" / "chains_v2")
ZACH_SCH = (
    ROOT
    / "refs"
    / "Zachnad0__KICAD_VHF-FM-2m-TxRx-STM32"
    / "VHF-FM-2m-TxRx-STM32.kicad_sch"
)

KIND_RULES = (
    (re.compile(r"^FB\d+", re.I), "ferrite"),
    (re.compile(r"^FL\d+", re.I), "filter"),
    (re.compile(r"^C\d+", re.I), "capacitor"),
    (re.compile(r"^L\d+", re.I), "inductor"),
    (re.compile(r"^R\d+", re.I), "resistor"),
    (re.compile(r"^U\d+", re.I), "ic"),
    (re.compile(r"^Q\d+", re.I), "transistor"),
    (re.compile(r"^D\d+", re.I), "diode"),
    (re.compile(r"^(J|P)\d+", re.I), "connector"),
    (re.compile(r"^(Y|X)\d+", re.I), "crystal"),
    (re.compile(r"^(SW|S)\d+", re.I), "switch"),
    (re.compile(r"^(H|MH|MK)\d+", re.I), "mechanical"),
    (re.compile(r"^(TP|FID)\d*", re.I), "mechanical"),
)

UNIT = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "meg": 1e6,
    "g": 1e9,
}


def load_chain_index() -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for folder in CHAIN_DIRS:
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            rec = json.loads(path.read_text())
            repo = str(rec.get("repo") or "")
            chain = str(rec.get("chain_id") or "")
            if repo and chain:
                out[(repo, chain)] = rec
    return out


def side_of(layer: str) -> str:
    blob = (layer or "").lower()
    if blob.startswith("b") or "bottom" in blob:
        return "bottom"
    return "top"


def kind_of(reference: str, footprint: str, value: str, lib_id: str = "") -> str | None:
    ref = (reference or "").strip()
    for rule, kind in KIND_RULES:
        if rule.match(ref):
            return kind
    blob = f"{footprint} {value} {lib_id}".lower()
    if "capacitor" in blob or blob.startswith("device:c"):
        return "capacitor"
    if "inductor" in blob or "ferrite" in blob:
        return "inductor"
    if "resistor" in blob or "device:r" in blob:
        return "resistor"
    if "connector" in blob or "sma" in blob or "usb" in blob:
        return "connector"
    if "crystal" in blob or "oscillator" in blob:
        return "crystal"
    if "filter" in blob or "saw" in blob:
        return "filter"
    if "mounting" in blob or "hole" in blob or "via" in blob:
        return "mechanical"
    if ref:
        return "other"
    return None


def parse_si_value(value: str | None, kind: str | None) -> float | None:
    if kind not in {"capacitor", "inductor", "ferrite", "resistor"}:
        return None
    if not value:
        return None
    text = str(value).strip()
    if not text or text.upper() in {"VAL**", "C", "R", "L"}:
        return None
    text = text.replace(",", ".")
    m = re.search(
        r"(?i)(?<![A-Z])(\d+(?:\.\d+)?)\s*([pnuµmkKMg]|meg)?\s*([fh]|ohm|r)?",
        text,
    )
    if not m:
        m2 = re.search(r"(?i)(\d+)([pnuµmkKMg])(\d+)", text)
        if not m2:
            return None
        whole, prefix, frac = m2.group(1), m2.group(2), m2.group(3)
        num = float(f"{whole}.{frac}")
        scale = UNIT.get(prefix, UNIT.get(prefix.lower(), 1.0) if prefix != "M" else 1e6)
        return num * scale
    num = float(m.group(1))
    prefix = m.group(2)
    scale = 1.0
    if prefix:
        if prefix == "M":
            scale = 1e6
        elif prefix == "m" and kind == "resistor":
            scale = 1e-3
        else:
            scale = UNIT.get(prefix, UNIT.get(prefix.lower(), 1.0))
    # 4k7 style already handled. Bare numbers for capacitors are usually pF/nF
    # only when a unit letter is present; otherwise keep the raw SI guess only
    # for resistors.
    if prefix is None and kind == "capacitor" and num >= 1:
        return None
    if prefix is None and kind == "inductor" and num >= 1:
        return None
    return num * scale


def _empty_reason(field: str, reason: str) -> dict:
    return {field: None, f"{field}_missing_reason": reason}


def record_from_footprint(fp, *, rf_path: bool, source: str) -> dict:
    raw_value = (fp.value or "").strip()
    value = None if raw_value in {"", "~"} else raw_value
    footprint = fp.path or None
    kind = kind_of(fp.ref, footprint or "", value or "")
    rec = {
        "reference": fp.ref or None,
        "footprint": footprint,
        "x_mm": float(fp.x),
        "y_mm": float(fp.y),
        "rotation_deg": float(fp.rot),
        "side": side_of(fp.layer),
        "kind": kind,
        "type": footprint,
        "value": value,
        "value_si": parse_si_value(value, kind),
        "rf_path": bool(rf_path),
        "source": source,
    }
    reasons = {}
    if rec["reference"] is None:
        reasons["reference"] = "footprint has no Reference field"
    if rec["value"] is None:
        reasons["value"] = "Value field empty on board"
    if rec["kind"] is None:
        reasons["kind"] = "kind could not be read from reference or footprint"
    if rec["type"] is None:
        reasons["type"] = "footprint name missing on board"
    if reasons:
        rec["missing_reasons"] = reasons
    return rec


def apply_moves(parts: list[dict], moves: dict) -> list[dict]:
    out = []
    for part in parts:
        rec = dict(part)
        mv = (moves or {}).get(rec.get("reference") or "")
        if mv and rec.get("x_mm") is not None:
            rec["x_mm"] = float(rec["x_mm"]) + float(mv.get("dx") or 0.0)
            rec["y_mm"] = float(rec["y_mm"]) + float(mv.get("dy") or 0.0)
            rec["rotation_deg"] = float(rec.get("rotation_deg") or 0.0) + float(mv.get("drot") or 0.0)
        out.append(rec)
    return out


def parse_board_parts(path: Path, cache: dict | None = None) -> tuple[list, str | None]:
    key = str(path)
    if cache is not None and key in cache:
        return cache[key]
    if not path.exists():
        result = ([], f"source file missing: {path}")
        if cache is not None:
            cache[key] = result
        return result
    text = path.read_text(encoding="utf-8", errors="replace")
    if "(footprint " not in text and "(module " in text:
        text = text.replace("(module ", "(footprint ")
    try:
        board = load_board_from_text(text, str(path))
        result = (board.footprints, None)
    except Exception as exc:
        result = ([], f"board parse failed: {type(exc).__name__}: {exc}")
    if cache is not None:
        cache[key] = result
    return result


def parse_zachnad0_schematic() -> list[dict]:
    if not ZACH_SCH.exists():
        return []
    text = ZACH_SCH.read_text(encoding="utf-8", errors="replace")
    # Instance symbols sit at the top level after lib_symbols. A cheap split is
    # enough because nested lib symbols use the same (symbol token.
    chunks = text.split("\n\t(symbol\n")
    parts = []
    seen = set()
    for chunk in chunks[1:]:
        lib_m = re.search(r'\(lib_id "([^"]+)"\)', chunk)
        ref_m = re.search(r'\(property "Reference" "([^"]+)"', chunk)
        val_m = re.search(r'\(property "Value" "([^"]*)"', chunk)
        fp_m = re.search(r'\(property "Footprint" "([^"]*)"', chunk)
        if not ref_m:
            continue
        ref = ref_m.group(1)
        if ref in seen or re.fullmatch(r"[A-Z]+", ref or ""):
            continue
        seen.add(ref)
        value = (val_m.group(1) if val_m else "") or None
        footprint = (fp_m.group(1) if fp_m else "") or None
        lib_id = lib_m.group(1) if lib_m else ""
        kind = kind_of(ref, footprint or "", value or "", lib_id)
        rec = {
            "reference": ref,
            "footprint": footprint,
            "x_mm": None,
            "y_mm": None,
            "rotation_deg": None,
            "side": None,
            "kind": kind,
            "type": footprint or lib_id or None,
            "value": value,
            "value_si": parse_si_value(value, kind),
            "rf_path": False,
            "source": "zachnad0_schematic",
            "missing_reasons": {
                "x_mm": "source PCB has no footprints; schematic has no board placement",
                "y_mm": "source PCB has no footprints; schematic has no board placement",
                "rotation_deg": "source PCB has no footprints; schematic has no board orientation",
            },
        }
        if value is None:
            rec["missing_reasons"]["value"] = "Value field empty on schematic"
        if kind is None:
            rec["missing_reasons"]["kind"] = "kind could not be read from schematic symbol"
        parts.append(rec)
    return parts


def rf_refs_for(place: dict, chain_index: dict) -> list[str]:
    fam = place.get("family") or {}
    repo = str(fam.get("repo") or "")
    chain = str(fam.get("chain") or "")
    rec = chain_index.get((repo, chain))
    if not rec:
        return []
    refs = [str(r) for r in (rec.get("ordered_refs") or []) if r]
    if refs:
        return refs
    return [str(p.get("ref")) for p in (rec.get("parts") or []) if p.get("ref")]


def recover_sample(sdir: Path, chain_index: dict, board_cache: dict) -> dict:
    place = json.loads((sdir / "placement.json").read_text())
    fam = place.get("family") or {}
    repo = str(fam.get("repo") or "")
    sample_pcb = sdir / "board.kicad_pcb"
    source_pcb = Path(place["source_pcb"]) if place.get("source_pcb") else None
    moves = place.get("moves_mm_deg") or {}
    rf_refs = rf_refs_for(place, chain_index)
    rf_set = set(rf_refs)
    board_parts: list[dict] = []
    source_used = None
    note = None

    sample_fps, sample_err = parse_board_parts(sample_pcb) if sample_pcb.exists() else ([], "sample board missing")
    if sample_fps:
        source_used = "sample_board.kicad_pcb"
        for fp in sample_fps:
            board_parts.append(
                record_from_footprint(
                    fp,
                    rf_path=(fp.ref in rf_set) if rf_set else True,
                    source=source_used,
                )
            )
    elif source_pcb is not None:
        src_fps, src_err = parse_board_parts(source_pcb, board_cache)
        if src_fps:
            source_used = "source_pcb_plus_moves_mm_deg"
            raw = [
                record_from_footprint(
                    fp,
                    rf_path=(fp.ref in rf_set) if rf_set else True,
                    source=source_used,
                )
                for fp in src_fps
            ]
            board_parts = apply_moves(raw, moves)
        else:
            note = src_err or sample_err
    else:
        note = sample_err

    if not board_parts and "Zachnad0" in sdir.name:
        board_parts = parse_zachnad0_schematic()
        source_used = "zachnad0_schematic"
        note = "source PCB has no footprints; values and kinds recovered from schematic; board place and orientation unavailable"
        if rf_set:
            for rec in board_parts:
                rec["rf_path"] = rec.get("reference") in rf_set

    if not board_parts and (repo == "gen-v2.2" or sdir.name.startswith("genv22_")):
        source_used = None
        note = "gen-v2.2 samples contain synthetic copper only; no placed components exist"

    rf_parts = [p for p in board_parts if p.get("rf_path")]
    if rf_set and board_parts:
        by_ref = {}
        for p in board_parts:
            by_ref.setdefault(p.get("reference"), p)
        ordered = []
        for ref in rf_refs:
            if ref in by_ref:
                ordered.append(by_ref[ref])
        if ordered:
            rf_parts = ordered

    return {
        "board_components": board_parts,
        "rf_components": rf_parts,
        "board_component_source": source_used,
        "board_component_note": note,
        "rf_refs": rf_refs,
    }


def enrich_existing(components: list[dict], recovered: list[dict]) -> list[dict]:
    unused: dict[str, list[dict]] = {}
    for rec in recovered:
        unused.setdefault(str(rec.get("reference") or ""), []).append(rec)

    def take(ref: str, x, y) -> dict | None:
        cands = unused.get(ref) or []
        if not cands:
            return None
        if x is None or y is None:
            return cands.pop(0)
        best_i = 0
        best_d = math.inf
        for i, cand in enumerate(cands):
            if cand.get("x_mm") is None:
                continue
            d = math.hypot(float(cand["x_mm"]) - float(x), float(cand["y_mm"]) - float(y))
            if d < best_d:
                best_d = d
                best_i = i
        return cands.pop(best_i)

    out = []
    for raw in components:
        rec = dict(raw)
        hit = take(str(rec.get("reference") or ""), rec.get("x_mm"), rec.get("y_mm"))
        reasons = dict(rec.get("missing_reasons") or {})
        if hit is None:
            rec.setdefault("kind", None)
            rec.setdefault("type", rec.get("footprint"))
            rec.setdefault("value", None)
            rec.setdefault("value_si", None)
            reasons.setdefault("value", "matching board footprint was not recovered")
            reasons.setdefault("kind", "matching board footprint was not recovered")
        else:
            rec["value"] = hit.get("value")
            rec["value_si"] = hit.get("value_si")
            rec["kind"] = hit.get("kind")
            rec["type"] = hit.get("type") or rec.get("footprint")
            rec["rf_path"] = True
            if hit.get("missing_reasons"):
                reasons.update(hit["missing_reasons"])
            if rec.get("value") is None:
                reasons.setdefault("value", "Value field empty on board")
            if rec.get("kind") is None:
                reasons.setdefault("kind", "kind could not be read from reference or footprint")
        if reasons:
            rec["missing_reasons"] = reasons
        elif "missing_reasons" in rec:
            rec.pop("missing_reasons")
        out.append(rec)
    return out


def compact_board_record(rec: dict) -> dict:
    keep = (
        "reference",
        "footprint",
        "x_mm",
        "y_mm",
        "rotation_deg",
        "side",
        "kind",
        "type",
        "value",
        "value_si",
        "rf_path",
        "source",
        "missing_reasons",
    )
    return {k: rec.get(k) for k in keep if k in rec or k in ("x_mm", "y_mm", "rotation_deg", "value", "kind", "type")}
