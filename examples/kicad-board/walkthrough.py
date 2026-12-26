#!/usr/bin/env python3
"""Walk through one real KiCad board from source layout to trained predictions.

Reads the do1xx SAW filter chain, the before-routing PCB, the finished source
PCB, and two completed samples already in rf-surrogate/samples. Runs layout
inference from tools/infer_layout_v22.py. Does not generate samples, run
openEMS, or write files.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SURR = REPO / "rf-surrogate"
sys.path.insert(0, str(SURR / "tools"))

from infer_layout_v22 import infer_from_pcb  # noqa: E402
from v22_comp_features import expanded_feat_vec, median_impute_apply  # noqa: E402
from v22_features import ideal_s11_table  # noqa: E402

CHAIN = SURR / "reference" / "chains" / "do1xx__sawfilter-mini-open_saw.json"
BEFORE_ROUTING_PCB = (
    SURR
    / "refs"
    / "do1xx__sawfilter-mini-open"
    / "hardware"
    / "3030"
    / "sawfilter-mini-3030-open.before-routing.kicad_pcb"
)
FINISHED_PCB = (
    SURR
    / "refs"
    / "do1xx__sawfilter-mini-open"
    / "hardware"
    / "3030"
    / "sawfilter-mini-3030-open.kicad_pcb"
)
ANCHOR_ID = "do1xx_sawfilter-mini-open__saw__v21_anchor_0__0bd09463"
WIDE_ID = "do1xx_sawfilter-mini-open__saw__v21_wide_0__001875d4"
MODEL_DIR = SURR / "models" / "v22_comp_fixed"
TARGETS = ("dS21_435", "dS11_435", "dS21_870", "dS11_870")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def sample_dir(sample_id: str) -> Path:
    return SURR / "samples" / sample_id


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return "null"
    return f"{float(value):.{digits}f}"


def board_counts(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return {
        "footprints": len(re.findall(r'\(footprint[\s"]', text)),
        "segments": len(re.findall(r"\(segment[\s)]", text)),
        "vias": len(re.findall(r"\(via[\s)]", text)),
        "zones": len(re.findall(r"\n\t\(zone[\s)]", text)),
        "pads": len(re.findall(r'\(pad[\s"]', text)),
    }


def print_board(label: str, path: Path) -> None:
    counts = board_counts(path)
    print(f"  {label}")
    print(f"    pcb        {path.relative_to(REPO)}  exists={path.exists()}")
    print(
        "    counts     "
        f"footprints={counts['footprints']}  "
        f"segments={counts['segments']}  "
        f"vias={counts['vias']}  "
        f"zones={counts['zones']}  "
        f"pads={counts['pads']}"
    )


def print_parts(title: str, parts: list[dict], keys: tuple[str, ...]) -> None:
    print(title)
    for part in parts:
        bits = [str(part.get(k)) for k in keys]
        print("  " + "  ".join(bits))


def local_label(lab: dict, f_hz: float) -> dict:
    for row in ((lab.get("local") or {}).get("freq_stages") or []):
        if row.get("stage") in (None, "full_path") and float(row.get("f_Hz") or 0) == f_hz:
            return row
    return {}


def predict(sample_id: str) -> dict[str, float]:
    import lightgbm as lgb

    man = load_json(MODEL_DIR / "manifest.json")
    ideal = man.get("ideal_s11") or ideal_s11_table()
    sdir = sample_dir(sample_id)
    feat = load_json(sdir / "features.json")
    place = load_json(sdir / "placement.json")
    band = place.get("band") or feat.get("band") or "UHF"
    x = np.asarray([expanded_feat_vec(feat, band, ideal, place)], dtype=float)
    out = {}
    for target in TARGETS:
        info = man["targets"][target]
        med = np.asarray(info["impute_median"], dtype=float)
        xx = median_impute_apply(x, med)
        booster = lgb.Booster(model_file=str(MODEL_DIR / info["model"]))
        out[target] = float(booster.predict(xx)[0])
    return out


def main() -> None:
    chain = load_json(CHAIN)
    pcb = SURR / chain["board_path"]
    print("1. Test KiCad boards")
    print(f"  repo     {chain['repo']}")
    print(f"  chain    {CHAIN.relative_to(REPO)}")
    print_board("before routing: placed, rotated, copper pour, no RF traces or vias", BEFORE_ROUTING_PCB)
    print_board("finished test board: copper pour, RF traces, placement, rotation", FINISHED_PCB)
    print(f"  chain pcb {pcb.relative_to(REPO)}  exists={pcb.exists()}")
    print(f"  band     {chain['band']}  parts={chain['n_rf_parts']}  routed={chain['routed']}")
    print_parts(
        "  original placing and rotation",
        chain["parts"],
        ("ref", "value", "x", "y", "rotation", "layer"),
    )
    routes = chain.get("routes") or {}
    print(
        f"  original RF copper  segments={routes.get('n_segments')}  "
        f"vias={routes.get('n_vias')}  length_mm={fmt(routes.get('total_length_mm'))}"
    )

    print("\n2. Generated samples vary placing, rotation, and RF copper")
    for sample_id in (ANCHOR_ID, WIDE_ID):
        sdir = sample_dir(sample_id)
        place = load_json(sdir / "placement.json")
        routes = load_json(sdir / "routes.json")
        print(f"\n  sample {sample_id}")
        print_board("routed sample board", sdir / "board.kicad_pcb")
        print(f"  tag    {(place.get('family') or {}).get('tag')}")
        moves = place.get("moves_mm_deg") or {}
        if not moves:
            print("  moves  none (anchor keeps the source placing and rotation)")
        else:
            print("  moves  dx_mm  dy_mm  drot_deg")
            for ref, mv in moves.items():
                print(
                    f"    {ref:4s}  {fmt(mv.get('dx')):>8s}  {fmt(mv.get('dy')):>8s}  {fmt(mv.get('drot'), 1):>8s}"
                )
        print("  placed parts after the move")
        for part in place.get("board_components") or []:
            print(
                f"    {part.get('reference')}  x={fmt(part.get('x_mm'))}  "
                f"y={fmt(part.get('y_mm'))}  rot={fmt(part.get('rotation_deg'), 1)}  "
                f"kind={part.get('kind')}"
            )
        segs = routes.get("segments") or []
        print(f"  RF copper segments={len(segs)}  vias={len(routes.get('vias') or [])}")
        for seg in segs:
            length = (
                (float(seg["x2"]) - float(seg["x1"])) ** 2
                + (float(seg["y2"]) - float(seg["y1"])) ** 2
            ) ** 0.5
            print(
                f"    ({fmt(seg['x1'])},{fmt(seg['y1'])}) -> "
                f"({fmt(seg['x2'])},{fmt(seg['y2'])})  "
                f"width={fmt(seg.get('width'))}  length_mm={fmt(length)}"
            )

    print("\n3. Electromagnetic labels and family-anchor deltas")
    labs = {sid: load_json(sample_dir(sid) / "labels_openems_embed_v22.json") for sid in (ANCHOR_ID, WIDE_ID)}
    for f_hz, name in ((435e6, "435"), (870e6, "870")):
        a = local_label(labs[ANCHOR_ID], f_hz)
        w = local_label(labs[WIDE_ID], f_hz)
        print(
            f"  {name} MHz  anchor S21={fmt(a.get('S21_dB'))}  wide S21={fmt(w.get('S21_dB'))}  "
            f"dS21={fmt(float(w['S21_dB']) - float(a['S21_dB']), 4)}  "
            f"dS11={fmt(float(w['S11_dB']) - float(a['S11_dB']), 4)}"
        )

    print("\n4. Neural layout inference on the before-routing board")
    print("  file      rf-surrogate/tools/infer_layout_v22.py")
    print("  function  infer_layout")
    print("  model     models/v22_layout")
    layout = infer_from_pcb(BEFORE_ROUTING_PCB, band="UHF")
    print(f"  outputs   copper_pour n_pours={layout['copper_pour']['n_pours']}")
    print(f"            rf_copper_paths n_segments={layout['rf_copper_paths']['n_segments']} n_vias={layout['rf_copper_paths']['n_vias']}")
    for part in layout["component_placement"]:
        print(
            f"            placement {part.get('reference')}  "
            f"x={fmt(part.get('x_mm'))}  y={fmt(part.get('y_mm'))}  "
            f"rot={fmt(part.get('rotation_deg'), 1)}"
        )
    for part in layout["component_rotation"]:
        print(f"            rotation  {part.get('reference')}  rot={fmt(part.get('rotation_deg'), 1)}")

    print("\n5. Trained S-parameter prediction for the wide sample")
    print("  models/v22_comp_fixed uses RF-copper geometry plus placing-move summaries")
    pred = predict(WIDE_ID)
    a435 = local_label(labs[ANCHOR_ID], 435e6)
    w435 = local_label(labs[WIDE_ID], 435e6)
    a870 = local_label(labs[ANCHOR_ID], 870e6)
    w870 = local_label(labs[WIDE_ID], 870e6)
    truth = {
        "dS21_435": float(w435["S21_dB"]) - float(a435["S21_dB"]),
        "dS11_435": float(w435["S11_dB"]) - float(a435["S11_dB"]),
        "dS21_870": float(w870["S21_dB"]) - float(a870["S21_dB"]),
        "dS11_870": float(w870["S11_dB"]) - float(a870["S11_dB"]),
    }
    for target in TARGETS:
        print(f"  {target:8s}  label={fmt(truth[target], 4)}  pred={fmt(pred[target], 4)}")


if __name__ == "__main__":
    main()
