#!/usr/bin/env python3
"""Verify parser pad positions against KiCad and a round-trip board copy."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pcbnew

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from kicad_pcb_parse import load_place_board  # noqa: E402

OUT = ROOT / "out" / "v24_netplace"
LINHT = ROOT / "refs" / "M17-Project__LinHT-hw" / "linht-hw.kicad_pcb"


def kicad_pads(pcb: Path) -> dict[tuple[str, str, float, float], dict]:
    board = pcbnew.LoadBoard(str(pcb))
    out = {}
    rows = []
    for fp in board.GetFootprints():
        ref = fp.GetReference()
        for pad in fp.Pads():
            pos = pad.GetPosition()
            rec = {
                "reference": ref,
                "number": pad.GetNumber(),
                "x_mm": pos.x / 1e6,
                "y_mm": pos.y / 1e6,
                "layer": fp.GetLayerName(),
                "rot": fp.GetOrientationDegrees(),
                "flipped": bool(fp.IsFlipped()),
            }
            rows.append(rec)
    return rows


def match_pads(parsed_parts, kicad_rows, tol=0.02):
    unused = list(kicad_rows)
    misses = []
    checked = 0
    rotated = 0
    bottom = 0
    for part in parsed_parts:
        for pad in part["pads"]:
            checked += 1
            if abs(float(part.get("rotation_deg") or 0.0)) > 0.1:
                rotated += 1
            if part.get("side") == "bottom":
                bottom += 1
            best_i = None
            best_d = 1e9
            for i, row in enumerate(unused):
                if row["reference"] != part["reference"]:
                    continue
                if str(row["number"]) != str(pad["number"]):
                    continue
                d = ((row["x_mm"] - pad["x_mm"]) ** 2 + (row["y_mm"] - pad["y_mm"]) ** 2) ** 0.5
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i is None or best_d > tol:
                misses.append(
                    {
                        "reference": part["reference"],
                        "pad": pad["number"],
                        "parsed": [pad["x_mm"], pad["y_mm"]],
                        "delta_mm": None if best_i is None else best_d,
                        "rot": part.get("rotation_deg"),
                        "side": part.get("side"),
                    }
                )
            else:
                unused.pop(best_i)
    return {
        "n_checked": checked,
        "n_rotated_pads": rotated,
        "n_bottom_pads": bottom,
        "n_miss": len(misses),
        "misses": misses[:20],
        "pass": len(misses) == 0,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    parsed = load_place_board(LINHT)
    krows = kicad_pads(LINHT)
    direct = match_pads(parsed["parts"], krows)

    copy_path = OUT / "verify" / "linht-hw.roundtrip.kicad_pcb"
    copy_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LINHT, copy_path)
    for suf in (".kicad_pro", ".kicad_dru"):
        src = LINHT.with_suffix(suf)
        if src.exists():
            shutil.copy2(src, copy_path.with_suffix(suf))
    parsed_copy = load_place_board(copy_path)
    krows_copy = kicad_pads(copy_path)
    roundtrip = match_pads(parsed_copy["parts"], krows_copy)

    # Source unchanged: compare a few known pads.
    src_u11 = next(p for p in parsed["parts"] if p["reference"] == "U11")
    report = {
        "source": str(LINHT),
        "copy": str(copy_path),
        "parser_vs_kicad": direct,
        "roundtrip_copy_vs_kicad": roundtrip,
        "outline_cutouts": len((parsed.get("outline") or {}).get("cutouts") or []),
        "outline_area_mm2": (parsed.get("outline") or {}).get("area_mm2"),
        "outline_source": (parsed.get("outline") or {}).get("source"),
        "outline_bbox": (parsed.get("outline") or {}).get("bbox"),
        "u11_rot": src_u11.get("rotation_deg"),
        "u11_side": src_u11.get("side"),
        "pass": bool(direct["pass"] and roundtrip["pass"]),
    }
    out = OUT / "verify" / "pad_verify.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
