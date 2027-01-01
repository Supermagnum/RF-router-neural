#!/usr/bin/env python3
"""Build v26_2_clean from v26_1_clean. Does not train, route, or run openEMS.

Reads data/v26_1_clean/ and writes a new tree under data/v26_2_clean/.
Original samples, labels, manifests, graphs, models and earlier clean trees
stay unchanged.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from v26_2_masks import apply_part_masks  # noqa: E402
from v26_2_rf_nets import label_rf_nets  # noqa: E402
from v26_clean_common import sha256_file, write_json  # noqa: E402
from v26_clean_load import graph_loader_status, repair_graph  # noqa: E402

SRC = ROOT / "data" / "v26_1_clean"
DATA = ROOT / "data" / "v26_2_clean"
OUT = ROOT / "out" / "v26_2"
CIRRADIO_GITHUB_PCB = ROOT / "out" / "v26_1_clean" / "upstream" / "cirradio-devboard.kicad_pcb"


def log(msg: str) -> None:
    print(msg, flush=True)


def copy_clean_tree() -> None:
    if not SRC.exists():
        raise SystemExit("data/v26_1_clean is missing")
    DATA.mkdir(parents=True, exist_ok=True)
    for name in ("split.json", "split.sha256", "licences.json", "manifest_rf.json", "manifest_boards.json"):
        shutil.copy2(SRC / name, DATA / name)
    graphs = DATA / "graphs"
    if graphs.exists():
        log("refresh graphs from v26_1_clean")
        shutil.rmtree(graphs)
    shutil.copytree(SRC / "graphs", graphs)
    for folder in ("rf", "samples"):
        dest = DATA / folder
        if dest.exists():
            log(f"keep existing {folder}")
            continue
        log(f"copy {folder}")
        shutil.copytree(SRC / folder, dest)


def board_pcb(rec: dict) -> Path:
    rel = rec.get("corrected_pcb") or rec.get("pcb")
    if rec.get("pcb") and "cirradio-devboard.kicad_pcb" in rec.get("pcb"):
        if CIRRADIO_GITHUB_PCB.exists():
            return CIRRADIO_GITHUB_PCB
    return ROOT / rel


def counts_from_manifest(manifest: dict) -> dict:
    boards = manifest.get("boards") or []
    out = Counter()
    designs = defaultdict(set)
    rf_nets = 0
    for rec in boards:
        kind = rec.get("placement_kind") or "general_placement"
        split = rec.get("split") or "train"
        out["boards"] += 1
        out[kind] += 1
        out[f"{kind}_{split}_boards"] += 1
        designs[(kind, split)].add(rec.get("design_id"))
        rf_nets += int(rec.get("n_rf_nets") or 0)
        if rec.get("usable_for_placing"):
            out[f"usable_{kind}_{split}_boards"] += 1
            designs[(f"usable_{kind}", split)].add(rec.get("design_id"))
        if rec.get("usable_for_rf_placing"):
            out[f"usable_rf_place_{split}_boards"] += 1
            designs[("usable_rf_place", split)].add(rec.get("design_id"))
        if rec.get("rf_uncertain"):
            out["uncertain_boards"] += 1
    out["rf_nets"] = rf_nets
    design_counts = {f"{kind}_{split}_designs": len(ids) for (kind, split), ids in designs.items()}
    return {"counts": dict(out), "design_counts": design_counts}


def relabel_and_mask(manifest: dict) -> dict:
    import pcbnew

    t0 = time.time()
    drc_dir = OUT / "drc"
    drc_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    phase1 = Counter()
    for i, rec in enumerate(manifest.get("boards") or []):
        gid = rec["id"][:180]
        path = DATA / "graphs" / f"{gid}.json"
        graph = json.loads(path.read_text())
        graph["pcb"] = rec.get("pcb")
        graph["repo"] = rec.get("repo")
        graph["family_key"] = rec.get("family_key")
        graph["corrected_pcb"] = rec.get("corrected_pcb")
        pcb = board_pcb(rec)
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
        rec["rf_start_part"] = graph.get("rf_start_part")
        rec["rf_label_evidence"] = graph.get("rf_label_evidence")
        rec["rf_uncertain"] = bool(graph.get("rf_uncertain"))
        rec["rf_start_records"] = (graph.get("rf") or {}).get("start_records") or []
        phase1[graph.get("placement_kind") or "unknown"] += 1
        phase1["rf_nets"] += rf_counts.get("rf", 0)
        summary = apply_part_masks(
            graph,
            pcb if pcb.exists() else None,
            drc_dir,
            gid,
            previous_flags=rec.get("flags") or [],
        )
        graph["flags"] = rec.get("flags") or graph.get("flags") or []
        rec["usable_for_placing"] = bool(graph.get("usable_for_placing") and ok)
        rec["usable_for_rotation"] = bool(graph.get("usable_for_rotation") and ok)
        rec["usable_for_rf_placing"] = bool(graph.get("usable_for_rf_placing") and ok)
        rec["n_masked_parts"] = summary.get("n_masked")
        rec["n_ignored_parts"] = summary.get("n_ignored")
        rec["n_rf_targets"] = summary.get("n_rf_targets")
        rec["mask_fraction"] = summary.get("mask_fraction")
        rec["keep_out_reasons"] = summary.get("keep_out_reasons") or []
        rec["masked_refs"] = graph.get("masked_refs") or []
        rec["part_mask_summary"] = {
            k: summary.get(k)
            for k in (
                "n_parts",
                "n_masked",
                "n_ignored",
                "n_fixed",
                "mask_fraction",
                "n_rf_targets",
                "keep_out_reasons",
                "drc_courtyard_n",
                "panel",
            )
        }
        rec["outline_check"] = (summary.get("outline_check") or {})
        graph["split"] = rec.get("split")
        graph["design_id"] = rec.get("design_id")
        graph["group_id"] = rec.get("group_id")
        graph["license"] = rec.get("license")
        write_json(path, graph, indent=None)
        rows.append(
            {
                "pcb": rec.get("pcb"),
                "repo": rec.get("repo"),
                "design_id": rec.get("design_id"),
                "split": rec.get("split"),
                "placement_kind": rec.get("placement_kind"),
                "n_rf_nets": rec.get("n_rf_nets"),
                "start_part": rec.get("rf_start_part"),
                "evidence": rec.get("rf_label_evidence"),
                "uncertain": rec.get("rf_uncertain"),
                "usable_for_placing": rec.get("usable_for_placing"),
                "usable_for_rf_placing": rec.get("usable_for_rf_placing"),
                "n_masked": rec.get("n_masked_parts"),
                "keep_out_reasons": rec.get("keep_out_reasons"),
                "loader_ok": ok,
                "loader_reason": reason,
            }
        )
        if (i + 1) % 10 == 0:
            log(f"relabel+mask {i+1}/360 elapsed_s={time.time()-t0:.1f}")
        if time.time() - t0 > 7000:
            raise SystemExit("v26_2 rebuild exceeded time budget")
    write_json(DATA / "manifest_boards.json", manifest)
    return {"elapsed_s": time.time() - t0, "phase1_kind_counts": dict(phase1), "boards": rows}


def before_counts() -> dict:
    manifest = json.loads((SRC / "manifest_boards.json").read_text())
    return counts_from_manifest(manifest)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    before = before_counts()
    write_json(OUT / "counts_before.json", before)
    log("copy v26_1_clean into v26_2_clean")
    copy_clean_tree()
    split_src = sha256_file(SRC / "split.json")
    split_dst = sha256_file(DATA / "split.json")
    if split_src != split_dst or (SRC / "split.json").read_bytes() != (DATA / "split.json").read_bytes():
        raise SystemExit("split copy is not identical")
    rf_src = sha256_file(SRC / "manifest_rf.json")
    rf_dst = sha256_file(DATA / "manifest_rf.json")
    if rf_src != rf_dst:
        raise SystemExit("RF manifest copy is not identical")
    manifest = json.loads((DATA / "manifest_boards.json").read_text())
    log("relabel RF nets and apply part masks")
    built = relabel_and_mask(manifest)
    after_man = json.loads((DATA / "manifest_boards.json").read_text())
    after = counts_from_manifest(after_man)
    write_json(OUT / "counts_after.json", after)
    summary = {
        "elapsed_s": time.time() - t0,
        "split_sha256_v26_1_clean": split_src,
        "split_sha256_v26_2_clean": split_dst,
        "split_identical": split_src == split_dst,
        "before": before,
        "after": after,
        "build": {"elapsed_s": built["elapsed_s"], "phase1_kind_counts": built["phase1_kind_counts"]},
    }
    write_json(OUT / "build_summary.json", summary)
    write_json(OUT / "board_rows.json", built["boards"])
    log(json.dumps({"elapsed_s": summary["elapsed_s"], "after": after.get("counts")}))


if __name__ == "__main__":
    main()
