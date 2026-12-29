#!/usr/bin/env python3
"""Run measure_rf_chain.py on every labeled sample and write a training table.

Start and end pads are chosen from the board copper only. The measuring
tool itself never sees sample metadata. Does not modify samples.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from measure_rf_chain import (  # noqa: E402
    INPUT_KEYS,
    dist,
    find_pad,
    is_power_net,
    load_copper,
    load_stackup,
    longest_track_polyline,
    measure_from_copper,
    tracks_touch_pad,
)

SAMPLES = ROOT / "samples"
LABEL = "labels_openems_embed_v22.json"
OUT_DIR = Path("/home/haaken/rf-neural-1357-work/v23_measured")
CONNECTOR_PREFIXES = ("J", "P", "CON", "X")


def source_info(sdir: Path) -> dict:
    place = json.loads((sdir / "placement.json").read_text()) if (sdir / "placement.json").exists() else {}
    fam = place.get("family") or {}
    repo = fam.get("repo") or "unknown"
    chain = fam.get("chain") or "unknown"
    tag = fam.get("tag") or ""
    if repo == "gen-v2.2" or sdir.name.startswith("genv22_"):
        kind = "gen_v22"
        topology = sdir.name.split("__", 1)[0].replace("genv22_", "")
        group = f"gen-v2.2/{topology}"
        repo = "gen-v2.2"
        chain = topology
    else:
        kind = "real_board"
        parts = sdir.name.split("__")
        topology = parts[1] if len(parts) > 1 else chain
        group = repo
    return {
        "repo": repo,
        "chain": chain,
        "tag": tag,
        "topology": topology,
        "kind": kind,
        "group": group,
        "band": place.get("band") or "",
    }


def _signal_pads(copper: dict) -> list[dict]:
    out = []
    seen = set()
    for pad in copper["pads"]:
        if not pad["num"] or is_power_net(pad["net"]):
            continue
        key = pad["id"]
        if key in seen:
            continue
        seen.add(key)
        out.append(pad)
    return out


def _farthest_pair(pool: list[dict]) -> tuple[str, str] | None:
    best = None
    best_d = -1.0
    for i, a in enumerate(pool):
        for b in pool[i + 1 :]:
            if a["id"] == b["id"]:
                continue
            d = dist((a["x"], a["y"]), (b["x"], b["y"]))
            if d > best_d:
                best_d = d
                best = (a["id"], b["id"])
    return best


def _nearest_pad(point: tuple[float, float], pool: list[dict], exclude: str | None = None) -> dict | None:
    best = None
    best_d = 1e99
    for pad in pool:
        if exclude and pad["id"] == exclude:
            continue
        d = dist(point, (pad["x"], pad["y"]))
        if d < best_d:
            best_d = d
            best = pad
    return best


def choose_chain_pads(copper: dict) -> tuple[tuple[str, str] | None, str]:
    """Pick start and end pads from board copper only.

    Prefer pads that contact the remaining signal tracks, then pads on those
    track nets nearest the copper endpoints. The measuring tool still receives
    only pad names.
    """
    pads = _signal_pads(copper)
    if len(pads) < 2:
        return None, "no_signal_pad_pair"
    signal_tracks = [t for t in copper["tracks"] if t.get("net") and not is_power_net(t["net"])]
    track_nets = {t["net"] for t in signal_tracks}
    on_tracks = [p for p in pads if p["net"] in track_nets]
    contacting = []
    seen = set()
    for pad in on_tracks or pads:
        if any(tracks_touch_pad(track, pad) for track in signal_tracks):
            if pad["id"] not in seen:
                seen.add(pad["id"])
                contacting.append(pad)
    poly = longest_track_polyline(signal_tracks) if signal_tracks else []
    ends = (poly[0], poly[-1]) if len(poly) >= 2 else None

    if len(contacting) >= 2 and ends is not None:
        start = _nearest_pad(ends[0], contacting)
        end = _nearest_pad(ends[1], contacting, exclude=start["id"] if start else None)
        if start and end and start["id"] != end["id"]:
            return (start["id"], end["id"]), "contacting_track_ends"
        pair = _farthest_pair(contacting)
        if pair:
            return pair, "contacting_farthest"

    pool = on_tracks if len(on_tracks) >= 2 else pads
    if ends is not None and len(pool) >= 2:
        start = _nearest_pad(ends[0], pool)
        end = _nearest_pad(ends[1], pool, exclude=start["id"] if start else None)
        if start and end and start["id"] != end["id"]:
            return (start["id"], end["id"]), "nearest_track_ends"
    pair = _farthest_pair(pool[:80] if len(pool) > 80 else pool)
    if pair:
        return pair, "farthest_signal_pair"
    connectors = [p for p in pads if p["ref"].upper().startswith(CONNECTOR_PREFIXES)]
    pair = _farthest_pair(connectors if len(connectors) >= 2 else pads)
    if pair:
        return pair, "farthest_connector_pair"
    return None, "no_signal_pad_pair"


def measure_sample(sdir: Path) -> dict:
    info = source_info(sdir)
    board = sdir / "board.kicad_pcb"
    rec = {
        "id": sdir.name,
        "info": info,
        "ok": False,
        "reason": None,
        "start_pad": None,
        "end_pad": None,
        "pad_choice": None,
        "inputs": {k: None for k in INPUT_KEYS},
    }
    if not board.exists():
        rec["reason"] = "missing_board"
        return rec
    try:
        copper = load_copper(board)
    except Exception as exc:
        rec["reason"] = f"board_load_error:{type(exc).__name__}"
        return rec
    if not copper["pads"]:
        rec["reason"] = "board_has_no_pads"
        rec["stackup"] = load_stackup(board)
        return rec
    track_nets = {t["net"] for t in copper["tracks"] if t.get("net")}
    if copper["tracks"] and all(is_power_net(n) or not n for n in track_nets):
        rec["reason"] = "tracks_only_on_power_or_ground_nets"
        rec["stackup"] = load_stackup(board)
        return rec
    pair, how = choose_chain_pads(copper)
    rec["pad_choice"] = how
    if pair is None:
        track_nets = {t["net"] for t in copper["tracks"] if t.get("net")}
        if track_nets and all(is_power_net(n) or not n for n in track_nets):
            rec["reason"] = "tracks_only_on_power_or_ground_nets"
        else:
            rec["reason"] = how or "no_signal_pad_pair"
        rec["stackup"] = load_stackup(board)
        return rec
    start_id, end_id = pair
    rec["start_pad"] = start_id
    rec["end_pad"] = end_id
    if find_pad(copper, start_id) is None or find_pad(copper, end_id) is None:
        rec["reason"] = "chosen_pad_missing"
        return rec
    stackup = load_stackup(board)
    measured = measure_from_copper(copper, start_id, end_id, stackup)
    rec["ok"] = bool(measured.get("ok"))
    rec["reason"] = measured.get("reason")
    rec["inputs"] = measured.get("inputs") or rec["inputs"]
    rec["stackup"] = measured.get("stackup")
    rec["nets"] = measured.get("nets")
    rec["n_chain_tracks"] = measured.get("n_chain_tracks")
    if rec["ok"] and rec["inputs"].get("chain_copper_length_mm") is None and rec["inputs"].get("path_length_mm") is None:
        rec["ok"] = False
        rec["reason"] = "no_chain_copper"
    return rec


def main() -> None:
    labeled = []
    for sdir in sorted(SAMPLES.iterdir()):
        if not sdir.is_dir():
            continue
        lab_p = sdir / LABEL
        if not lab_p.exists():
            continue
        lab = json.loads(lab_p.read_text())
        if (lab.get("label_version") or lab.get("label_source")) != "openems-embed-v2.2":
            continue
        labeled.append(sdir)

    rows = []
    reasons = Counter()
    n_ok = 0
    for i, sdir in enumerate(labeled):
        rec = measure_sample(sdir)
        rows.append(rec)
        if rec["ok"]:
            n_ok += 1
        else:
            reasons[rec["reason"] or "unknown"] += 1
        if (i + 1) % 100 == 0:
            print(f"measured {i+1}/{len(labeled)} ok={n_ok} fail={i+1-n_ok}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table_path = OUT_DIR / "measured_table.json"
    table_path.write_text(json.dumps(rows) + "\n")
    summary = {
        "n_labeled": len(labeled),
        "n_ok": n_ok,
        "n_fail": len(labeled) - n_ok,
        "fail_reasons": dict(reasons),
        "input_keys": INPUT_KEYS,
    }
    (OUT_DIR / "measure_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("wrote", table_path)


if __name__ == "__main__":
    main()
