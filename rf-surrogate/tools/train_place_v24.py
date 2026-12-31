#!/usr/bin/env python3
"""Train the v24 netlist-aware placer on distinct finished boards."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_graph_v24 import build_graph  # noqa: E402
from gnn_place_v24 import (  # noqa: E402
    ROT_CLASSES_45,
    ROT_CLASSES_90,
    NumpyGNN,
    save_model,
    train_epoch,
)

OUT = ROOT / "out" / "v24_netplace"
MODEL_DIR = ROOT / "models" / "v24_netplace"
CACHE = OUT / "graphs"
PROTECTED_MODEL = MODEL_DIR / "gnn_place.json"
LINHT_NAME_MARKERS = ("linht-hw", "linht_hw", "side-pcb", "side_pcb")
TARGET_MARKERS = ("sdr-repeater", "sdr_repeater", "openht")


def family_of(rec: dict) -> str:
    repo = str(rec.get("repo") or rec.get("pcb") or "")
    repo = repo.replace("https://github.com/", "").replace(".git", "")
    if "/" in repo:
        return repo.split("/")[0]
    return repo.split("__")[0]


def compact_graph(g: dict) -> dict:
    for part in g["parts"]:
        cy = part.get("courtyard") or {}
        part["courtyard"] = {
            "w_mm": cy.get("w_mm"),
            "h_mm": cy.get("h_mm"),
            "bbox": cy.get("bbox"),
            "pts": [],
        }
        # Placement training does not use tracks or vias. Drop bulky pad
        # world coordinates after local offsets and nets are stored.
        for pad in part.get("pads") or []:
            pad.pop("x_mm", None)
            pad.pop("y_mm", None)
    g.pop("keepouts", None)
    return g


def load_graphs(manifest: dict, limit: int | None = None) -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    graphs = []
    boards = manifest.get("boards") or []
    if limit:
        boards = boards[:limit]
    for rec in boards:
        pcb = ROOT / rec["pcb"]
        if not pcb.exists():
            continue
        cache_p = CACHE / (rec["id"][:180] + ".json")
        if cache_p.exists():
            g = json.loads(cache_p.read_text())
        else:
            try:
                g = build_graph(pcb)
            except Exception as exc:
                print("skip", rec["pcb"], exc)
                continue
            g = compact_graph(g)
            cache_p.write_text(json.dumps(g) + "\n")
        outline = g.get("outline") or {}
        if float(outline.get("area_mm2") or 0) < 20:
            continue
        if len(g.get("nets") or {}) < 3:
            continue
        g["_family"] = family_of(rec)
        g["_id"] = rec["id"]
        g["_pcb"] = rec["pcb"]
        g["_group"] = rec.get("group_id")
        g["_design"] = rec.get("design_id")
        g["_weight"] = float(rec.get("train_weight") or 1.0)
        g["_sha256"] = rec.get("sha256")
        graphs.append(g)
    return graphs


def rotation_support(graphs: list[dict]) -> tuple[list[float], dict]:
    n = 0
    n45 = 0
    for g in graphs:
        for p in g["parts"]:
            n += 1
            d = float(p.get("rotation_deg") or 0.0) % 360.0
            nearest90 = min(abs(d - c) for c in (0.0, 90.0, 180.0, 270.0, 360.0))
            nearest45 = min(abs(d - c) for c in ROT_CLASSES_45)
            if nearest90 > 8.0 and nearest45 <= 8.0:
                n45 += 1
    frac = (n45 / n) if n else 0.0
    use45 = frac >= 0.03 and n45 >= 20
    return (ROT_CLASSES_45 if use45 else ROT_CLASSES_90), {
        "n_parts": n,
        "n_near_45": n45,
        "frac_45": frac,
        "use_45": use45,
    }


def eval_graphs(model, graphs, seed, rot_classes) -> dict:
    rng = random.Random(seed)
    return train_epoch(model, graphs, rng, lr=0.0, rot_classes=rot_classes, augment=False)


def board_blob(rec: dict) -> str:
    return f"{rec.get('id','')} {rec.get('pcb','')} {rec.get('repo','')}".lower()


def is_linht_board(rec: dict) -> bool:
    blob = board_blob(rec)
    return any(m in blob for m in LINHT_NAME_MARKERS) or "linht" in blob


def is_target_name(rec: dict) -> bool:
    blob = board_blob(rec)
    return any(m in blob for m in TARGET_MARKERS)


def content_excluded_ids(manifest: dict) -> set[str]:
    hits = ((manifest.get("excluded_content_check") or {}).get("hits") or {})
    ids = set()
    for rows in hits.values():
        for rec in rows:
            if rec.get("id"):
                ids.add(rec["id"])
    return ids


def linh_excluded_records(manifest: dict) -> list[dict]:
    boards = manifest.get("boards") or []
    seed = [b for b in boards if is_linht_board(b)]
    groups = {b.get("group_id") for b in seed if b.get("group_id")}
    out = []
    seen = set()
    for rec in boards:
        if rec["id"] in seen:
            continue
        if is_linht_board(rec) or (rec.get("group_id") and rec.get("group_id") in groups):
            out.append(rec)
            seen.add(rec["id"])
    return out


def assert_group_split(train: list[dict], held: list[dict]) -> dict:
    train_g = {g.get("_group") for g in train}
    held_g = {g.get("_group") for g in held}
    leak = sorted(x for x in (train_g & held_g) if x)
    result = {
        "ok": not leak,
        "n_train_groups": len({g.get("_group") for g in train}),
        "n_held_groups": len({g.get("_group") for g in held}),
        "leaked_groups": leak,
    }
    if leak:
        raise SystemExit(f"group split leak: {leak}")
    if None in train_g or None in held_g:
        raise SystemExit("missing group_id on a training or validation graph")
    return result


def split_by_group(graphs: list[dict], seed: int = 24, hold_frac: float = 0.2):
    groups = sorted({g["_group"] for g in graphs})
    sizes = {}
    for g in graphs:
        sizes[g["_group"]] = sizes.get(g["_group"], 0) + 1
    rng = random.Random(seed)
    rng.shuffle(groups)
    n_hold_groups = max(1, int(round(hold_frac * len(groups)))) if groups else 0
    target_files = hold_frac * len(graphs)
    max_held_files = 0.30 * len(graphs)
    hold = []
    held_files = 0
    for gid in groups:
        if len(hold) >= n_hold_groups and held_files >= target_files:
            break
        n = sizes[gid]
        # Keep a single large copy group from taking over validation.
        if hold and held_files + n > max_held_files:
            continue
        hold.append(gid)
        held_files += n
    if not hold and groups:
        hold = [min(groups, key=lambda gid: sizes[gid])]
    hold_set = set(hold)
    train = [g for g in graphs if g["_group"] not in hold_set]
    held = [g for g in graphs if g["_group"] in hold_set]
    if not train:
        raise SystemExit("empty training split")
    if not held:
        raise SystemExit("empty validation split")
    check = assert_group_split(train, held)
    check["n_train_files"] = len(train)
    check["n_held_files"] = len(held)
    return train, held, sorted(hold_set), check


def clone_model(model: NumpyGNN) -> NumpyGNN:
    other = NumpyGNN(hidden=model.hidden, steps=model.steps, n_rot=model.n_rot, seed=0)
    other.load_state({k: v.copy() for k, v in model.state_dict().items()})
    return other


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=("legacy", "test_no_linht", "final_all"),
        default="legacy",
    )
    ap.add_argument("--model-dir", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--budget-s", type=float, default=90 * 60)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    man_p = OUT / "board_manifest.json"
    if not man_p.exists():
        raise SystemExit("missing board_manifest.json")
    manifest = json.loads(man_p.read_text())
    boards = manifest.get("boards") or []
    if len(boards) != 360:
        raise SystemExit(f"manifest must keep 360 boards, found {len(boards)}")

    model_dir = args.model_dir
    if args.mode == "legacy":
        model_dir = model_dir or MODEL_DIR
    elif args.mode == "test_no_linht":
        model_dir = model_dir or (MODEL_DIR / "test_no_linht")
    else:
        model_dir = model_dir or (MODEL_DIR / "final_all")
    model_dir = Path(model_dir)
    model_path = model_dir / "gnn_place.json"
    if model_path.resolve() == PROTECTED_MODEL.resolve():
        raise SystemExit("refusing to overwrite models/v24_netplace/gnn_place.json")
    if model_path.exists():
        raise SystemExit(f"refusing to overwrite existing model {model_path}")

    graphs = load_graphs(manifest)
    excluded_ids = content_excluded_ids(manifest)
    target_named = [rec for rec in boards if is_target_name(rec)]
    if target_named:
        raise SystemExit(
            "SDR-repeater or OpenHT-hw name found in manifest: "
            + ", ".join(r["pcb"] for r in target_named)
        )
    if excluded_ids:
        graphs = [g for g in graphs if g["_id"] not in excluded_ids]
        print("excluded content copies of SDR-repeater or OpenHT-hw:", sorted(excluded_ids))

    linh_recs = linh_excluded_records(manifest)
    linh_ids = {r["id"] for r in linh_recs}
    excluded_print = []

    if args.mode == "legacy":
        families = sorted({g["_family"] for g in graphs})
        rng = random.Random(24)
        rng.shuffle(families)
        n_hold = max(1, int(round(0.2 * len(families)))) if families else 0
        hold_f = set(families[:n_hold])
        train = [g for g in graphs if g["_family"] not in hold_f]
        held = [g for g in graphs if g["_family"] in hold_f]
        if not train:
            train = graphs
            held = graphs[: max(1, len(graphs) // 5)]
        split_check = {"ok": True, "mode": "legacy_family"}
        hold_groups = sorted(hold_f)
    elif args.mode == "test_no_linht":
        if not all(b.get("group_id") and b.get("design_id") for b in boards):
            raise SystemExit("manifest is missing group_id or design_id")
        print("TEST MODEL excluded LinHT files:")
        for rec in linh_recs:
            print(rec["pcb"])
            excluded_print.append(rec["pcb"])
        graphs = [g for g in graphs if g["_id"] not in linh_ids]
        train, held, hold_groups, split_check = split_by_group(graphs)
        # LinHT must not appear in train or validation.
        for g in train + held:
            if g["_id"] in linh_ids or any(m in (g.get("_pcb") or "").lower() for m in LINHT_NAME_MARKERS):
                raise SystemExit(f"LinHT leaked into test split: {g['_id']}")
    else:
        if not all(b.get("group_id") and b.get("design_id") for b in boards):
            raise SystemExit("manifest is missing group_id or design_id")
        train = list(graphs)
        held = []
        hold_groups = []
        split_check = {
            "ok": True,
            "mode": "final_all",
            "note": "final model trains on all remaining graphs; no validation split",
        }

    rot_classes, rot_info = rotation_support(train)
    model = NumpyGNN(hidden=48, steps=4, n_rot=len(rot_classes), seed=24)
    opt: dict = {}
    history = []
    epochs = int(args.epochs)
    best_model = None
    best_val = None
    best_epoch = None
    for ep in range(epochs):
        if time.time() - t0 > float(args.budget_s):
            print("stopping training at time budget")
            break
        tr = train_epoch(
            model,
            train,
            random.Random(100 + ep),
            lr=0.002,
            rot_classes=rot_classes,
            opt=opt,
            augment=True,
            repeats=3,
        )
        row = {"epoch": ep, "train": tr}
        if held:
            val = eval_graphs(model, held, seed=7, rot_classes=rot_classes)
            row["val"] = val
            score = float(val.get("loss") or 1e18)
            if best_val is None or score < best_val:
                best_val = score
                best_epoch = ep
                best_model = clone_model(model)
        history.append(row)
        print(json.dumps(row))

    if args.mode == "test_no_linht" and best_model is not None:
        model = best_model

    held_metrics = eval_graphs(model, held, seed=7, rot_classes=rot_classes) if held else {}
    train_metrics = eval_graphs(model, train, seed=8, rot_classes=rot_classes)
    n_designs = len({g.get("_design") for g in graphs if g.get("_design")})
    n_groups = len({g.get("_group") for g in graphs if g.get("_group")})
    meta = {
        "mode": args.mode,
        "n_manifest_boards": len(boards),
        "n_graphs": len(graphs),
        "n_train": len(train),
        "n_held": len(held),
        "n_groups": n_groups,
        "n_designs": n_designs,
        "held_groups": hold_groups,
        "split_check": split_check,
        "excluded_linht_files": excluded_print,
        "excluded_content_ids": sorted(excluded_ids),
        "rotation": rot_info,
        "train_metrics": train_metrics,
        "held_out_metrics": held_metrics,
        "best_epoch": best_epoch,
        "epochs_requested": epochs,
        "epochs_ran": len(history),
        "history": history,
        "framework": "numpy_message_passing",
        "note": "PyTorch was not installed. The GNN uses NumPy message passing.",
        "seconds": time.time() - t0,
        "n_distinct_boards": manifest.get("n_distinct"),
        "model_path": str(model_path),
        "weights": manifest.get("weights"),
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    save_model(model, model_path, meta)
    report_path = args.report or (model_dir / "train_report.json")
    Path(report_path).write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in meta if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
