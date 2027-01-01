#!/usr/bin/env python3
"""Verify the v26_1 corrected training data. Does not train or publish."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from v26_1_clean_load import load_existing_place_graphs, load_existing_training_rows, load_v26_1_graphs, load_v26_1_rf  # noqa: E402
from v26_1_rf_nets import rf_filter_self_test  # noqa: E402
from v26_clean_common import sha256_file, write_json  # noqa: E402

DATA = ROOT / "data" / "v26_1_clean"
SRC = ROOT / "data" / "v26_clean"
OUT = ROOT / "out" / "v26_1_clean"
SAMPLES = ROOT / "samples"
SEED = 20270101
N_SAMPLES = 30
N_CIRRADIO = 10


def log(msg: str) -> None:
    print(msg, flush=True)


def tree_sha(path: Path) -> dict:
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    h = hashlib.sha256()
    n = 0
    size = 0
    for p in files:
        digest = sha256_file(p)
        rel = str(p.relative_to(path if path.is_dir() else p.parent))
        h.update(rel.encode())
        h.update(b"\0")
        h.update(digest.encode())
        h.update(b"\n")
        n += 1
        size += p.stat().st_size
    return {"n_files": n, "bytes": size, "sha256": h.hexdigest()}


def pad_has_net(name: str | None) -> bool:
    return bool(name)


def verify_pad_counts() -> dict:
    import pcbnew
    from kicad_pcb_parse import load_place_board

    manifest = json.loads((DATA / "manifest_boards.json").read_text())
    fails = []
    n_pcbnew = 0
    n_raw = 0
    for rec in manifest.get("boards") or []:
        gid = rec["id"][:180]
        graph = json.loads((DATA / "graphs" / f"{gid}.json").read_text())
        gpads = gnamed = 0
        for part in graph.get("parts") or []:
            for pad in part.get("pads") or []:
                gpads += 1
                if pad_has_net(pad.get("net_name")):
                    gnamed += 1
        pcb = ROOT / (rec.get("corrected_pcb") or rec.get("pcb"))
        board = None
        try:
            board = pcbnew.LoadBoard(str(pcb))
        except Exception:
            board = None
        if board is not None:
            n_pcbnew += 1
            spads = snamed = 0
            for fp in board.GetFootprints():
                for pad in fp.Pads():
                    spads += 1
                    if pad.GetNetname():
                        snamed += 1
            how = "pcbnew"
        else:
            n_raw += 1
            parsed = load_place_board(pcb)
            spads = snamed = 0
            for part in parsed.get("parts") or []:
                for pad in part.get("pads") or []:
                    spads += 1
                    if pad.get("net_name"):
                        snamed += 1
            how = "raw"
        if gpads != spads or gnamed != snamed:
            fails.append(
                {
                    "pcb": rec.get("pcb"),
                    "how": how,
                    "graph_pads": gpads,
                    "graph_named": gnamed,
                    "source_pads": spads,
                    "source_named": snamed,
                }
            )
    return {
        "pass": not fails,
        "n_pcbnew": n_pcbnew,
        "n_raw": n_raw,
        "n_fails": len(fails),
        "fails": fails[:30],
    }


def _canon_net(name) -> str | None:
    if name in (None, ""):
        return None
    return str(name)


def _source_net_for_sample_pad(place: dict, part: dict, pad: dict, pinmap: dict, pcb_index: dict) -> str | None:
    ref = part.get("reference") or ""
    number = str(pad.get("number") or "")
    groups = pcb_index.get(ref) or []
    candidates = []
    for grp in groups:
        for src in grp.get("pads") or []:
            if str(src.get("number") or "") != number:
                continue
            candidates.append(src)
    pcb_name = ""
    if candidates:
        chosen = candidates[0]
        if pad.get("x_mm") is not None and pad.get("y_mm") is not None and len(candidates) > 1:
            best = None
            for src in candidates:
                try:
                    dist = (float(src.get("x_mm") or 0) - float(pad.get("x_mm"))) ** 2 + (
                        float(src.get("y_mm") or 0) - float(pad.get("y_mm"))
                    ) ** 2
                except Exception:
                    dist = 0.0
                if best is None or dist < best[0]:
                    best = (dist, src)
            if best:
                chosen = best[1]
        pcb_name = chosen.get("net_name") or ""
    if pcb_name:
        return pcb_name
    family = str(place.get("family_key") or "")
    if "cirradio" in family or "cirradio" in str(place.get("source_pcb") or ""):
        # Local cirradio PCB omitted pad nets. The schematic is the electrical source.
        name = pinmap.get((ref, number), "")
        if name and not str(name).startswith("unconnected"):
            return name
        return None
    return None


def verify_sample_nets() -> dict:
    from v26_clean_build import source_pad_index

    rng = random.Random(SEED)
    sample_dirs = [p for p in sorted(SAMPLES.iterdir()) if p.is_dir() and (DATA / "samples" / p.name / "placement.json").exists()]
    with_parts = []
    cirradio = []
    for sdir in sample_dirs:
        place = json.loads((DATA / "samples" / sdir.name / "placement.json").read_text())
        if not (place.get("components") or []):
            continue
        with_parts.append(sdir.name)
        if sdir.name.startswith("mangobanaani_cirradio"):
            cirradio.append(sdir.name)
    rng.shuffle(with_parts)
    rng.shuffle(cirradio)
    pick = with_parts[:N_SAMPLES]
    cir_pick = cirradio[:N_CIRRADIO]
    pinmap = {}
    xml_path = OUT / "cirradio_local_netlist.xml"
    if xml_path.exists():
        import xml.etree.ElementTree as ET

        root = ET.parse(xml_path).getroot()
        nets = root.find("nets")
        if nets is not None:
            for net in nets.findall("net"):
                name = net.get("name") or ""
                for node in net.findall("node"):
                    pinmap[(node.get("ref") or "", str(node.get("pin") or ""))] = name
    fails = []
    cache = {}
    compared = 0
    for sid in pick + cir_pick:
        place = json.loads((DATA / "samples" / sid / "placement.json").read_text())
        src_rel = place.get("source_pcb") or ""
        src = ROOT / src_rel if src_rel else None
        if src and src.exists():
            key = str(src)
            if key not in cache:
                cache[key] = source_pad_index(src)[0] or {}
            index = cache[key]
        else:
            index = {}
        for part in place.get("components") or []:
            for pad in part.get("pads") or []:
                compared += 1
                expected = _canon_net(_source_net_for_sample_pad(place, part, pad, pinmap, index))
                got = _canon_net(pad.get("net"))
                if got != expected:
                    fails.append({"sample": sid, "ref": part.get("reference"), "pad": pad.get("number"), "expected": expected, "got": got})
                if len(fails) > 40:
                    break
            if len(fails) > 40:
                break
    return {
        "pass": not fails,
        "seed": SEED,
        "sample_paths": [f"data/v26_1_clean/samples/{sid}/placement.json" for sid in pick],
        "cirradio_paths": [f"data/v26_1_clean/samples/{sid}/placement.json" for sid in cir_pick],
        "n_compared_pads": compared,
        "n_fails": len(fails),
        "fails": fails[:30],
    }


def verify_checksums() -> dict:
    before = json.loads((OUT / "checksums_before.json").read_text())
    after = {
        "data/v26_clean": tree_sha(SRC),
        "data/v26_clean/split.json": tree_sha(SRC / "split.json"),
        "samples": tree_sha(SAMPLES),
        "out/v24_netplace/graphs": tree_sha(ROOT / "out" / "v24_netplace" / "graphs"),
        "out/v24_netplace/board_manifest.json": tree_sha(ROOT / "out" / "v24_netplace" / "board_manifest.json"),
        "models": tree_sha(ROOT / "models"),
    }
    label_h = hashlib.sha256()
    label_n = 0
    for p in sorted(SAMPLES.rglob("labels_openems_embed_v22.json")):
        digest = sha256_file(p)
        rel = str(p.relative_to(ROOT))
        label_h.update(rel.encode())
        label_h.update(b"\0")
        label_h.update(digest.encode())
        label_h.update(b"\n")
        label_n += 1
    after["sparam_labels"] = {"n_files": label_n, "sha256": label_h.hexdigest()}
    write_json(OUT / "checksums_after.json", after)
    mismatches = []
    for key in ("data/v26_clean", "data/v26_clean/split.json", "samples", "out/v24_netplace/graphs", "out/v24_netplace/board_manifest.json", "models", "sparam_labels"):
        if before.get(key) != after.get(key) and not (
            isinstance(before.get(key), dict)
            and isinstance(after.get(key), dict)
            and before[key].get("sha256") == after[key].get("sha256")
            and before[key].get("n_files") == after[key].get("n_files")
        ):
            mismatches.append({"key": key, "before": before.get(key), "after": after.get(key)})
    split_same = (SRC / "split.json").read_bytes() == (DATA / "split.json").read_bytes()
    rf_s_mismatch = []
    n_rf = 0
    for path in sorted((DATA / "rf").glob("*.json")):
        rec = json.loads(path.read_text())
        src = json.loads((SRC / "rf" / path.name).read_text())
        n_rf += 1
        if rec.get("bands") != src.get("bands") or rec.get("s_parameters_unchanged") != src.get("s_parameters_unchanged"):
            rf_s_mismatch.append(path.name)
            if len(rf_s_mismatch) > 10:
                break
        for band, brec in (rec.get("bands") or {}).items():
            sb = (src.get("bands") or {}).get(band) or {}
            if brec.get("swr") != sb.get("swr") or brec.get("mask") != sb.get("mask"):
                rf_s_mismatch.append(path.name)
                break
    return {
        "pass": not mismatches and split_same and not rf_s_mismatch,
        "mismatches": mismatches,
        "split_identical": split_same,
        "split_sha256": sha256_file(DATA / "split.json"),
        "rf_records_checked": n_rf,
        "rf_s_mismatch": rf_s_mismatch,
        "before": {k: before.get(k) for k in before},
        "after": after,
    }


def verify_loader() -> dict:
    fails = []
    try:
        loaded = load_existing_training_rows()
        rows = loaded[0] if isinstance(loaded, tuple) else loaded
        n_rows = len(rows)
        rf_ok = n_rows >= 1
    except Exception as exc:
        n_rows = 0
        rf_ok = False
        fails.append(f"existing_rf_loader:{exc}")
    try:
        graphs = load_existing_place_graphs()
        n_place = len(graphs)
        place_ok = n_place >= 1
    except Exception as exc:
        n_place = 0
        place_ok = False
        fails.append(f"existing_place_loader:{exc}")
    try:
        v_graphs, v_failed = load_v26_1_graphs()
        v_rf = load_v26_1_rf()
        v_ok = len(v_graphs) >= 1 and len(v_rf) >= 1
        if not v_ok:
            fails.append("v26_1_loader_empty")
    except Exception as exc:
        v_graphs, v_failed, v_rf = [], [], []
        v_ok = False
        fails.append(f"v26_1_loader:{exc}")
    n_samples = len(list((DATA / "samples").glob("*/placement.json")))
    sample_ok = n_samples >= 1
    if not sample_ok:
        fails.append("no_sample_placements")
    return {
        "pass": rf_ok and place_ok and v_ok and sample_ok and not fails,
        "existing_rf_rows": n_rows,
        "existing_place_graphs": n_place,
        "v26_1_graphs_loaded": len(v_graphs),
        "v26_1_graphs_failed": v_failed,
        "v26_1_rf_records": len(v_rf),
        "v26_1_sample_placements": n_samples,
        "fails": fails,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    log("VERIFY 1 pad counts")
    results["verify_1_pad_counts"] = verify_pad_counts()
    log(json.dumps({"pass": results["verify_1_pad_counts"]["pass"], "n_fails": results["verify_1_pad_counts"]["n_fails"]}))
    log("VERIFY 2 sample pad nets")
    results["verify_2_sample_nets"] = verify_sample_nets()
    log(json.dumps({"pass": results["verify_2_sample_nets"]["pass"], "n_fails": results["verify_2_sample_nets"]["n_fails"]}))
    log("VERIFY 3 RF filter")
    results["verify_3_rf_filter"] = rf_filter_self_test()
    log(json.dumps({"pass": results["verify_3_rf_filter"]["pass"]}))
    log("VERIFY 4 checksums and split")
    results["verify_4_checksums"] = verify_checksums()
    log(json.dumps({"pass": results["verify_4_checksums"]["pass"], "split_identical": results["verify_4_checksums"]["split_identical"]}))
    log("VERIFY 5 loaders")
    results["verify_5_loader"] = verify_loader()
    log(json.dumps({"pass": results["verify_5_loader"]["pass"], "fails": results["verify_5_loader"]["fails"]}))
    results["all_pass"] = all(results[k]["pass"] for k in results if k.startswith("verify_"))
    write_json(OUT / "verify.json", results)
    log(f"all_pass={results['all_pass']}")
    if not results["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
