#!/usr/bin/env python3
"""Build corrected v26_1 training data. Does not train, route, or run openEMS.

Reads data/v26_clean/ and writes a new tree under data/v26_1_clean/.
Original samples, labels, manifests, graphs, models and v26_clean stay unchanged.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_graph_v24 import build_graph  # noqa: E402
from v26_clean_build import (  # noqa: E402
    copper_from_parser,
    copper_from_pcbnew,
    routing_status,
    source_pad_index,
)
from v26_clean_common import rel_to_root, sha256_file, write_json  # noqa: E402
from v26_clean_load import graph_loader_status, repair_graph  # noqa: E402
from v26_1_rf_nets import label_rf_nets  # noqa: E402

SRC = ROOT / "data" / "v26_clean"
DATA = ROOT / "data" / "v26_1_clean"
OUT = ROOT / "out" / "v26_1_clean"
SAMPLES = ROOT / "samples"
UPSTREAM = OUT / "upstream"
CIRRADIO_GITHUB_PCB = UPSTREAM / "cirradio-devboard.kicad_pcb"
CIRRADIO_LOCAL_PCB = ROOT / "refs" / "mangobanaani__cirradio" / "hardware" / "cirradio-devboard" / "cirradio-devboard.kicad_pcb"
CIRRADIO_LOCAL_SCH = ROOT / "refs" / "mangobanaani__cirradio" / "hardware" / "cirradio-devboard" / "cirradio-devboard.kicad_sch"
GITHUB_PCB_URL = (
    "https://raw.githubusercontent.com/mangobanaani/cirradio/"
    "284c5dc03a4e6b2ab3f1596ccabdc6d3860af40c/"
    "hardware/cirradio-devboard/cirradio-devboard.kicad_pcb"
)


def log(msg: str) -> None:
    print(msg, flush=True)


def copy_clean_tree() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("split.json", "split.sha256", "licences.json", "manifest_rf.json", "manifest_boards.json"):
        shutil.copy2(SRC / name, DATA / name)
    for folder in ("graphs", "rf", "samples"):
        dest = DATA / folder
        if dest.exists():
            shutil.rmtree(dest)
        log(f"copy {folder}")
        shutil.copytree(SRC / folder, dest)


def fetch_github_cirradio() -> dict:
    UPSTREAM.mkdir(parents=True, exist_ok=True)
    cloned = Path("/tmp/cirradio-github/hardware/cirradio-devboard/cirradio-devboard.kicad_pcb")
    if cloned.exists():
        shutil.copy2(cloned, CIRRADIO_GITHUB_PCB)
    elif not CIRRADIO_GITHUB_PCB.exists():
        subprocess.check_call(["curl", "-fsSL", "-o", str(CIRRADIO_GITHUB_PCB), GITHUB_PCB_URL])
    local_sha = sha256_file(CIRRADIO_LOCAL_PCB)
    github_sha = sha256_file(CIRRADIO_GITHUB_PCB)
    text = CIRRADIO_GITHUB_PCB.read_text(encoding="utf-8", errors="replace")
    version = ""
    for line in text.splitlines()[:4]:
        if "version" in line:
            version = line.strip()
            break
    local_text = CIRRADIO_LOCAL_PCB.read_text(encoding="utf-8", errors="replace")
    local_version = ""
    for line in local_text.splitlines()[:4]:
        if "version" in line:
            local_version = line.strip()
            break
    return {
        "local_pcb": rel_to_root(CIRRADIO_LOCAL_PCB),
        "local_sha256": local_sha,
        "local_bytes": CIRRADIO_LOCAL_PCB.stat().st_size,
        "local_version_line": local_version,
        "github_commit": "284c5dc03a4e6b2ab3f1596ccabdc6d3860af40c",
        "github_sha256": github_sha,
        "github_bytes": CIRRADIO_GITHUB_PCB.stat().st_size,
        "github_version_line": version,
        "differs": local_sha != github_sha,
        "refs_clone_commit": "882a65ad151ae9bcb79fcb4cab4bb1878043884b",
    }


def schematic_pinmap(sch: Path, dest: Path) -> dict[tuple[str, str], str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        ["kicad-cli", "sch", "export", "netlist", "--format", "kicadxml", "-o", str(dest), str(sch)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    root = ET.parse(dest).getroot()
    pinmap = {}
    nets = root.find("nets")
    if nets is None:
        return pinmap
    for net in nets.findall("net"):
        name = net.get("name") or ""
        for node in net.findall("node"):
            pinmap[(node.get("ref") or "", str(node.get("pin") or ""))] = name
    return pinmap


def pcb_pad_index(pcb: Path) -> tuple[dict, str]:
    index, how = source_pad_index(pcb)
    return index or {}, how


def lookup_pad_net(index: dict, ref: str, number: str, x_mm, y_mm) -> dict | None:
    groups = list(index.get(ref) or [])
    candidates = []
    for grp in groups:
        pads = grp.get("pads") if isinstance(grp, dict) and "pads" in grp else None
        if pads is None:
            continue
        for pad in pads:
            if str(pad.get("number") or "") != str(number or ""):
                continue
            candidates.append(pad)
    if not candidates:
        return None
    if x_mm is None or y_mm is None or len(candidates) == 1:
        return candidates[0]
    best = None
    for pad in candidates:
        try:
            dist = (float(pad.get("x_mm") or 0) - float(x_mm)) ** 2 + (float(pad.get("y_mm") or 0) - float(y_mm)) ** 2
        except Exception:
            dist = 0.0
        if best is None or dist < best[0]:
            best = (dist, pad)
    return best[1] if best else candidates[0]


def restore_samples(cirradio_pinmap: dict) -> dict:
    totals = Counter()
    examples = {"restored": [], "no_connect": [], "mechanical": [], "unmatched": []}
    n_written = 0
    source_cache = {}
    t0 = time.time()
    for sdir in sorted((DATA / "samples").iterdir()):
        if not sdir.is_dir():
            continue
        place_p = sdir / "placement.json"
        if not place_p.exists():
            continue
        place = json.loads(place_p.read_text())
        src_rel = place.get("source_pcb") or ""
        src = ROOT / src_rel if src_rel and not Path(src_rel).is_absolute() else Path(src_rel) if src_rel else None
        family = place.get("family_key") or ((place.get("family") or {}).get("repo") or "")
        is_cirradio = "cirradio" in str(family).lower() or "cirradio" in sdir.name or "cirradio" in str(src_rel)
        index = {}
        how = "none"
        if src and src.exists():
            key = str(src)
            if key not in source_cache:
                source_cache[key] = pcb_pad_index(src)
            index, how = source_cache[key]
        for part in place.get("components") or []:
            ref = part.get("reference") or ""
            mechanical_part = part.get("kind") == "mechanical"
            for pad in part.get("pads") or []:
                original = pad.get("net")
                number = str(pad.get("number") or "")
                src_pad = lookup_pad_net(index, ref, number, pad.get("x_mm"), pad.get("y_mm")) if index else None
                src_net = ""
                mechanical = mechanical_part
                if src_pad:
                    src_net = src_pad.get("net_name") or ""
                    mechanical = mechanical or bool(src_pad.get("mechanical"))
                recovered = ""
                reason = ""
                if src_net and not str(src_net).startswith("unconnected"):
                    recovered = src_net
                    reason = "source_pcb_pad_net"
                elif is_cirradio:
                    sch_net = cirradio_pinmap.get((ref, number), "")
                    if sch_net and not str(sch_net).startswith("unconnected"):
                        recovered = sch_net
                        reason = "cirradio_schematic_pin_net_pcb_omitted_pad_nets"
                if original is not None:
                    totals["kept_net"] += 1
                    if recovered and str(original) != recovered:
                        pad["net"] = recovered
                        pad["net_status"] = "restored"
                        pad["net_reason"] = reason or "source_pcb_pad_net"
                        totals["corrected_existing"] += 1
                    continue
                totals["null_before"] += 1
                if recovered:
                    pad["net"] = recovered
                    pad["net_status"] = "restored"
                    pad["net_reason"] = reason
                    pad.pop("no_connect", None)
                    totals["restored"] += 1
                    if len(examples["restored"]) < 20:
                        examples["restored"].append({"sample_id": sdir.name, "ref": ref, "pad": number, "net": recovered})
                else:
                    pad["net"] = None
                    pad["no_connect"] = True
                    if mechanical:
                        pad["net_status"] = "mechanical"
                        pad["net_reason"] = "mechanical_pad_no_connect"
                        totals["mechanical"] += 1
                        bucket = "mechanical"
                    elif src_pad is None and not is_cirradio and index:
                        pad["net_status"] = "unmatched"
                        pad["net_reason"] = "no_matching_source_pad"
                        totals["unmatched"] += 1
                        bucket = "unmatched"
                    else:
                        pad["net_status"] = "no_connect"
                        pad["net_reason"] = (
                            "raw_source_file_shows_no_connected_net"
                            if not is_cirradio
                            else "cirradio_pcb_and_schematic_show_no_connected_net"
                        )
                        totals["unconnected"] += 1
                        bucket = "no_connect"
                    if len(examples[bucket]) < 12:
                        examples[bucket].append({"sample_id": sdir.name, "ref": ref, "pad": number})
        write_json(place_p, place, indent=None)
        n_written += 1
        if n_written % 500 == 0:
            log(f"samples {n_written} elapsed_s={time.time()-t0:.1f}")
        if time.time() - t0 > 7000:
            raise SystemExit("sample restore exceeded time budget")
    report = {
        "n_written": n_written,
        "totals": dict(totals),
        "examples": examples,
        "source_load": {k: v[1] for k, v in source_cache.items()},
    }
    write_json(OUT / "pad_net_report.json", report)
    return report


def rebuild_cirradio_graph(manifest: dict) -> dict:
    rec = None
    for board in manifest.get("boards") or []:
        if "cirradio-devboard.kicad_pcb" in (board.get("pcb") or ""):
            rec = board
            break
    if rec is None:
        raise RuntimeError("cirradio board missing from manifest")
    pcb = CIRRADIO_GITHUB_PCB
    graph = build_graph(pcb)
    copper = copper_from_pcbnew(pcb)
    graph["pcb"] = rec["pcb"]
    graph["corrected_pcb"] = rel_to_root(pcb)
    graph["tracks"] = copper.get("tracks") or []
    graph["arcs"] = copper.get("arcs") or []
    graph["vias"] = copper.get("vias") or []
    graph["zones"] = copper.get("zones") or []
    graph["copper_source"] = copper.get("source")
    graph["unconnected"] = copper.get("unconnected")
    graph["routing"] = routing_status(copper)
    import pcbnew

    board = pcbnew.LoadBoard(str(pcb))
    counts = label_rf_nets(graph, board)
    graph = repair_graph(graph, pcb)
    ok, reason = graph_loader_status(graph)
    named = 0
    pads = 0
    for part in graph.get("parts") or []:
        for pad in part.get("pads") or []:
            pads += 1
            if pad.get("net_name"):
                named += 1
    rec["corrected_pcb"] = rel_to_root(pcb)
    rec["corrected_sha256"] = sha256_file(pcb)
    rec["loader_ok"] = ok
    rec["routing"] = graph["routing"]
    rec["n_tracks"] = len(graph["tracks"])
    rec["n_arcs"] = len(graph["arcs"])
    rec["n_vias"] = len(graph["vias"])
    rec["n_zones"] = len(graph["zones"])
    rec["n_rf_nets_routed"] = counts.get("routed", 0)
    rec["n_rf_nets_partly_routed"] = counts.get("partly_routed", 0)
    rec["n_rf_nets_open"] = counts.get("open", 0)
    rec["placement_kind"] = graph.get("placement_kind")
    flags = [f for f in (graph.get("flags") or rec.get("flags") or []) if f not in {"loader_fail", "unfinished", "pcbnew_copper_fallback_parser"}]
    reasons = [r for r in (rec.get("flag_reasons") or []) if r not in {"nets_0", "unfinished_board", "pcbnew_copper_failed:pcbnew_load_failed"}]
    if not ok:
        flags.append("loader_fail")
        reasons.append(reason or "loader_fail")
    rec["flags"] = sorted(set(flags))
    rec["flag_reasons"] = reasons
    graph["flags"] = rec["flags"]
    graph["flag_reasons"] = rec["flag_reasons"]
    graph["family_key"] = rec.get("family_key")
    graph["split"] = rec.get("split")
    graph["design_id"] = rec.get("design_id")
    graph["group_id"] = rec.get("group_id")
    graph["license"] = rec.get("license")
    graph["repo"] = rec.get("repo")
    gid = rec["id"][:180]
    write_json(DATA / "graphs" / f"{gid}.json", graph, indent=None)
    return {
        "pcb": rec["pcb"],
        "corrected_pcb": rec["corrected_pcb"],
        "loader_ok": ok,
        "reason": reason,
        "n_nets": len(graph.get("nets") or {}),
        "n_pads": pads,
        "n_pads_with_net": named,
        "n_parts": len(graph.get("parts") or []),
        "rf_counts": counts,
        "placement_kind": graph.get("placement_kind"),
    }


def relabel_graphs(manifest: dict) -> dict:
    import pcbnew

    counts = Counter()
    boards = []
    t0 = time.time()
    loader_fail = []
    loader_ok = []
    for i, rec in enumerate(manifest.get("boards") or []):
        gid = rec["id"][:180]
        path = DATA / "graphs" / f"{gid}.json"
        graph = json.loads(path.read_text())
        pcb_rel = rec.get("corrected_pcb") or rec.get("pcb")
        pcb = ROOT / pcb_rel
        board = None
        if pcb.exists():
            try:
                board = pcbnew.LoadBoard(str(pcb))
            except Exception:
                board = None
        rf_counts = label_rf_nets(graph, board)
        graph = repair_graph(graph, pcb if pcb.exists() else None)
        ok, reason = graph_loader_status(graph)
        rec["loader_ok"] = ok
        rec["placement_kind"] = graph.get("placement_kind")
        rec["n_rf_nets_routed"] = rf_counts.get("routed", 0)
        rec["n_rf_nets_partly_routed"] = rf_counts.get("partly_routed", 0)
        rec["n_rf_nets_open"] = rf_counts.get("open", 0)
        rec["n_possible_rf_nets"] = rf_counts.get("possible_rf", 0)
        rec["n_rf_nets"] = rf_counts.get("rf", 0)
        flags = list(graph.get("flags") or rec.get("flags") or [])
        reasons = list(graph.get("flag_reasons") or rec.get("flag_reasons") or [])
        if ok:
            flags = [f for f in flags if f != "loader_fail"]
            reasons = [r for r in reasons if not str(r).startswith("nets_")]
            loader_ok.append(rec.get("pcb"))
        else:
            if "loader_fail" not in flags:
                flags.append("loader_fail")
            loader_fail.append({"pcb": rec.get("pcb"), "reason": reason})
        graph["flags"] = sorted(set(flags))
        graph["flag_reasons"] = reasons
        rec["flags"] = graph["flags"]
        rec["flag_reasons"] = reasons
        write_json(path, graph, indent=None)
        counts["boards"] += 1
        counts[graph.get("placement_kind") or "unknown"] += 1
        counts["rf_routed"] += rf_counts.get("routed", 0)
        counts["rf_partly_routed"] += rf_counts.get("partly_routed", 0)
        counts["rf_open"] += rf_counts.get("open", 0)
        counts["possible_rf"] += rf_counts.get("possible_rf", 0)
        counts["rf"] += rf_counts.get("rf", 0)
        split = rec.get("split") or "train"
        kind = graph.get("placement_kind") or "general_placement"
        counts[f"{kind}_{split}_boards"] += 1
        boards.append(
            {
                "pcb": rec.get("pcb"),
                "split": split,
                "design_id": rec.get("design_id"),
                "placement_kind": kind,
                "loader_ok": ok,
            }
        )
        if (i + 1) % 20 == 0:
            log(f"rf labels {i+1}/360 elapsed_s={time.time()-t0:.1f}")
        if time.time() - t0 > 7000:
            raise SystemExit("rf relabel exceeded time budget")
    designs = defaultdict(set)
    for rec in boards:
        designs[(rec["placement_kind"], rec["split"])].add(rec["design_id"])
    design_counts = {f"{kind}_{split}_designs": len(ids) for (kind, split), ids in designs.items()}
    write_json(DATA / "manifest_boards.json", manifest)
    return {
        "counts": dict(counts),
        "design_counts": design_counts,
        "loader_fail": loader_fail,
        "n_loader_ok": len(loader_ok),
        "n_loader_fail": len(loader_fail),
    }


def raw_net_count(pcb: Path) -> dict:
    pads = named = 0
    nets = set()
    try:
        import pcbnew

        board = pcbnew.LoadBoard(str(pcb))
    except Exception:
        board = None
    if board is not None:
        for fp in board.GetFootprints():
            for pad in fp.Pads():
                pads += 1
                name = pad.GetNetname() or ""
                if name:
                    named += 1
                    if not name.startswith("unconnected"):
                        nets.add(name)
        return {"how": "pcbnew", "pads": pads, "pads_with_net": named, "n_connected_nets": len(nets)}
    from kicad_pcb_parse import load_place_board

    rec = load_place_board(pcb)
    for part in rec.get("parts") or []:
        for pad in part.get("pads") or []:
            pads += 1
            name = pad.get("net_name") or ""
            if name:
                named += 1
                if not str(name).startswith("unconnected"):
                    nets.add(name)
    return {"how": "parser", "pads": pads, "pads_with_net": named, "n_connected_nets": len(nets)}


def scan_mismatches(manifest: dict) -> dict:
    mismatches = []
    rows = []
    for rec in manifest.get("boards") or []:
        gid = rec["id"][:180]
        graph = json.loads((DATA / "graphs" / f"{gid}.json").read_text())
        gpads = gnamed = 0
        for part in graph.get("parts") or []:
            for pad in part.get("pads") or []:
                gpads += 1
                if pad.get("net_name"):
                    gnamed += 1
        pcb = ROOT / (rec.get("corrected_pcb") or rec.get("pcb"))
        src = raw_net_count(pcb)
        row = {
            "pcb": rec.get("pcb"),
            "corrected_pcb": rec.get("corrected_pcb"),
            "graph_pads": gpads,
            "graph_pads_with_net": gnamed,
            "source": src,
        }
        rows.append(row)
        if gnamed != src["pads_with_net"] or gpads != src["pads"]:
            mismatches.append(row)
    write_json(OUT / "pad_graph_compare.json", {"n": len(rows), "n_mismatch": len(mismatches), "mismatches": mismatches})
    return {"n": len(rows), "n_mismatch": len(mismatches), "mismatches": mismatches}


def raw_file_net_table_count(pcb: Path) -> int:
    from kicad_pcb_parse import collect_nets, parse_pcb

    try:
        tree = parse_pcb(pcb)
    except Exception:
        return 0
    nets, _ = collect_nets(tree)
    names = {n for n in nets.values() if n and not str(n).startswith("unconnected")}
    # Also count pad nets when the numbered table is empty or incomplete.
    from kicad_pcb_parse import load_place_board

    rec = load_place_board(pcb)
    for part in rec.get("parts") or []:
        for pad in part.get("pads") or []:
            name = pad.get("net_name") or ""
            if name and not str(name).startswith("unconnected"):
                names.add(name)
    return len(names)


def retry_loader_fails(before_fail: list[dict], manifest: dict) -> dict:
    kept = []
    restored = []
    by_pcb = {b.get("pcb"): b for b in manifest.get("boards") or []}
    for item in before_fail:
        rec = by_pcb.get(item.get("pcb"))
        if rec is None:
            kept.append({**item, "retry": "missing_manifest"})
            continue
        pcb = ROOT / (rec.get("corrected_pcb") or rec.get("pcb"))
        n_raw = raw_file_net_table_count(pcb) if pcb.exists() else 0
        gid = rec["id"][:180]
        graph = json.loads((DATA / "graphs" / f"{gid}.json").read_text())
        graph = repair_graph(graph, pcb if pcb.exists() else None)
        ok, reason = graph_loader_status(graph)
        info = {
            "pcb": rec.get("pcb"),
            "raw_connected_nets": n_raw,
            "graph_nets": len(graph.get("nets") or {}),
            "loader_ok": ok,
            "reason": reason,
        }
        if ok:
            restored.append(info)
        elif n_raw < 3:
            kept.append({**info, "kept_out": True, "keep_reason": "raw_file_has_fewer_than_3_nets"})
        else:
            kept.append({**info, "kept_out": True, "keep_reason": "loader_still_fails"})
    return {"restored": restored, "kept_out": kept, "n_restored": len(restored), "n_kept_out": len(kept)}


def refresh_rf_sample(seed: int = 20270101, n: int = 15) -> dict:
    import random

    manifest = json.loads((DATA / "manifest_boards.json").read_text())
    boards = list(manifest.get("boards") or [])
    rng = random.Random(seed)
    chosen = rng.sample(boards, min(n, len(boards)))
    rows = []
    for rec in chosen:
        gid = rec["id"][:180]
        graph = json.loads((DATA / "graphs" / f"{gid}.json").read_text())
        rows.append(
            {
                "pcb": rec.get("pcb"),
                "graph": f"data/v26_1_clean/graphs/{gid}.json",
                "placement_kind": graph.get("placement_kind"),
                "rf_nets": graph.get("rf_nets") or {},
                "possible_rf_nets": sorted((graph.get("possible_rf_nets") or {}).keys()),
            }
        )
    payload = {"seed": seed, "n": len(rows), "boards": rows}
    write_json(OUT / "rf_nets_sample.json", payload)
    return payload


def relabel_only() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    manifest = json.loads((DATA / "manifest_boards.json").read_text())
    log("relabel RF nets on existing v26_1 graphs")
    rf = relabel_graphs(manifest)
    sample = refresh_rf_sample()
    cir_path = DATA / "graphs" / "refs__mangobanaani__cirradio__hardware__cirradio-devboard__cirradio-devboard.kicad_pcb.json"
    if cir_path.exists():
        graph = json.loads(cir_path.read_text())
        rebuild = json.loads((OUT / "cirradio_rebuild.json").read_text()) if (OUT / "cirradio_rebuild.json").exists() else {}
        rebuild["rf_counts"] = graph.get("rf_net_counts")
        rebuild["placement_kind"] = graph.get("placement_kind")
        write_json(OUT / "cirradio_rebuild.json", rebuild)
    summary_path = OUT / "build_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary["rf"] = rf
    summary["relabel_elapsed_s"] = time.time() - t0
    summary["rf_sample_seed"] = sample["seed"]
    write_json(summary_path, summary)
    log(json.dumps({"elapsed_s": summary["relabel_elapsed_s"], "rf": rf.get("counts"), "loader_fail": rf.get("n_loader_fail")}))


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--relabel-only":
        relabel_only()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log("copy v26_clean into v26_1_clean")
    copy_clean_tree()
    split_src = sha256_file(SRC / "split.json")
    split_dst = sha256_file(DATA / "split.json")
    if split_src != split_dst or (SRC / "split.json").read_bytes() != (DATA / "split.json").read_bytes():
        raise SystemExit("split copy is not identical")
    log("fetch github cirradio board for comparison and graph rebuild")
    compare = fetch_github_cirradio()
    write_json(OUT / "cirradio_compare.json", compare)
    log("export local cirradio schematic netlist")
    pinmap = schematic_pinmap(CIRRADIO_LOCAL_SCH, OUT / "cirradio_local_netlist.xml")
    before_fail = json.loads((ROOT / "out" / "v26_clean" / "loader_repair.json").read_text()).get("fail_after") or []
    before_graph = json.loads(
        (SRC / "graphs" / "refs__mangobanaani__cirradio__hardware__cirradio-devboard__cirradio-devboard.kicad_pcb.json").read_text()
    )
    before = {
        "cirradio_graph_nets": len(before_graph.get("nets") or {}),
        "cirradio_graph_pads_with_net": sum(
            1 for p in before_graph.get("parts") or [] for pad in p.get("pads") or [] if pad.get("net_name")
        ),
        "loader_fail": len(before_fail),
        "rf_nets_routed": 8805,
        "rf_nets_open": 881,
    }
    manifest = json.loads((DATA / "manifest_boards.json").read_text())
    log("rebuild cirradio graph from the GitHub 20260206 board")
    cirradio = rebuild_cirradio_graph(manifest)
    write_json(OUT / "cirradio_rebuild.json", cirradio)
    log("restore sample pad nets")
    pads = restore_samples(pinmap)
    log("relabel RF nets on all graphs")
    rf = relabel_graphs(manifest)
    log("scan pad/graph mismatches")
    mismatches = scan_mismatches(manifest)
    retry = retry_loader_fails(before_fail, json.loads((DATA / "manifest_boards.json").read_text()))
    write_json(OUT / "loader_retry.json", retry)
    summary = {
        "elapsed_s": time.time() - t0,
        "split_sha256_v26_clean": split_src,
        "split_sha256_v26_1_clean": split_dst,
        "split_identical": split_src == split_dst,
        "cirradio_compare": compare,
        "cirradio_rebuild": cirradio,
        "pads": pads.get("totals"),
        "rf": rf,
        "mismatches": {"n": mismatches["n"], "n_mismatch": mismatches["n_mismatch"]},
        "loader_retry": {"n_restored": retry["n_restored"], "n_kept_out": retry["n_kept_out"]},
        "before": before,
    }
    write_json(OUT / "build_summary.json", summary)
    log(json.dumps({"elapsed_s": summary["elapsed_s"], "cirradio_nets": cirradio.get("n_nets"), "loader_fail": rf.get("n_loader_fail")}))


if __name__ == "__main__":
    main()
