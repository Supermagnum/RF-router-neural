#!/usr/bin/env python3
"""Load the v26_1 cleaned graphs and RF records without training."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from v26_clean_load import graph_loader_status, repair_graph  # noqa: E402

DATA = ROOT / "data" / "v26_1_clean"
GRAPH_DIR = DATA / "graphs"
RF_DIR = DATA / "rf"
SAMPLE_DIR = DATA / "samples"


def board_path(rec: dict) -> Path | None:
    rel = rec.get("corrected_pcb") or rec.get("pcb")
    if not rel:
        return None
    path = ROOT / rel
    return path if path.exists() else None


def load_v26_1_graphs(limit: int | None = None) -> tuple[list[dict], list[dict]]:
    manifest = json.loads((DATA / "manifest_boards.json").read_text())
    boards = manifest.get("boards") or []
    if limit:
        boards = boards[:limit]
    loaded = []
    failed = []
    for rec in boards:
        gid = rec["id"][:180]
        path = GRAPH_DIR / f"{gid}.json"
        if not path.exists():
            failed.append({"id": rec["id"], "pcb": rec.get("pcb"), "reason": "missing_graph"})
            continue
        graph = json.loads(path.read_text())
        pcb = board_path(rec)
        graph = repair_graph(graph, pcb)
        ok, reason = graph_loader_status(graph)
        graph["_id"] = rec["id"]
        graph["_pcb"] = rec.get("corrected_pcb") or rec.get("pcb")
        graph["_design"] = rec.get("design_id")
        graph["_group"] = rec.get("group_id")
        graph["_split"] = rec.get("split")
        graph["_weight"] = float(rec.get("train_weight") or 1.0)
        if not ok:
            failed.append(
                {
                    "id": rec["id"],
                    "pcb": rec.get("pcb"),
                    "reason": reason,
                    "repairs": graph.get("loader_repair"),
                }
            )
            continue
        loaded.append(graph)
    return loaded, failed


def load_v26_1_rf() -> list[dict]:
    rows = []
    if not RF_DIR.exists():
        return rows
    for path in sorted(RF_DIR.glob("*.json")):
        rows.append(json.loads(path.read_text()))
    return rows


def load_existing_training_rows():
    from v26_clean_load import load_existing_training_rows as _load

    return _load()


def load_existing_place_graphs():
    from v26_clean_load import load_existing_place_graphs as _load

    return _load()
