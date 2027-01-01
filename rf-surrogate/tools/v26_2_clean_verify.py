#!/usr/bin/env python3
"""Phase 3 verification for v26_2_clean. Does not train or publish."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from test_v26_2_masks import test_masked_parts_give_no_loss_or_score  # noqa: E402
from test_v26_2_rf_filter import (  # noqa: E402
    test_half_bridge_has_no_rf_nets,
    test_mcx_is_coax,
    test_name_only_lo_does_not_start,
    test_pigtail_footprint_is_coax,
    test_bias_inductor_is_not_an_antenna,
    test_dcf77_header_is_not_rf_evidence,
    test_pga_package_is_not_an_rf_chip,
    test_tmp_jack_is_coax,
    test_unnamed_radio_chain,
    test_wifi_kit_module_is_uncertain,
)
from v26_2_masks import placement_loss_refs, target_parts  # noqa: E402
from v26_clean_common import sha256_file, write_json  # noqa: E402

SRC = ROOT / "data" / "v26_1_clean"
DATA = ROOT / "data" / "v26_2_clean"
OUT = ROOT / "out" / "v26_2"
SPLIT_CHECKSUM = "fd63927a7d3178fd180048caf0e7eb94e0cbc0a115d6a67a37dbf9b5ddb5ae44"


def log(msg: str) -> None:
    print(msg, flush=True)


def tree_sha(path: Path) -> dict:
    files = sorted(p for p in path.rglob("*") if p.is_file())
    h = hashlib.sha256()
    n = 0
    size = 0
    for p in files:
        digest = sha256_file(p)
        rel = str(p.relative_to(path))
        h.update(rel.encode())
        h.update(b"\0")
        h.update(digest.encode())
        h.update(b"\n")
        n += 1
        size += p.stat().st_size
    return {"n_files": n, "bytes": size, "sha256": h.hexdigest()}


def rf_record_identity() -> dict:
    src_files = sorted((SRC / "rf").glob("*.json"))
    dst_files = sorted((DATA / "rf").glob("*.json"))
    mismatches = []
    if len(src_files) != len(dst_files):
        mismatches.append({"reason": "rf_file_count", "src": len(src_files), "dst": len(dst_files)})
    keys = ("s_params", "S11", "S21", "swr", "mask", "bands", "band_mask", "features", "feature_missing")
    compared = 0
    for sp in src_files:
        dp = DATA / "rf" / sp.name
        if not dp.exists():
            mismatches.append({"file": sp.name, "reason": "missing_in_v26_2"})
            continue
        a = json.loads(sp.read_text())
        b = json.loads(dp.read_text())
        compared += 1
        for key in keys:
            if key in a or key in b:
                if a.get(key) != b.get(key):
                    mismatches.append({"file": sp.name, "reason": f"field_{key}"})
                    break
        else:
            for key in a:
                if key.lower() in {"s11", "s21", "swr"} or "s_param" in key.lower() or key in {"mask", "masks"}:
                    if a.get(key) != b.get(key):
                        mismatches.append({"file": sp.name, "reason": f"field_{key}"})
                        break
        if sha256_file(sp) != sha256_file(dp):
            mismatches.append({"file": sp.name, "reason": "bytes_differ"})
    return {
        "n_src": len(src_files),
        "n_dst": len(dst_files),
        "compared": compared,
        "n_mismatch": len(mismatches),
        "mismatches": mismatches[:20],
        "identical": not mismatches and len(src_files) == len(dst_files),
    }


def pad_nets_identity() -> dict:
    manifest = json.loads((SRC / "manifest_boards.json").read_text())
    mismatches = 0
    compared = 0
    examples = []
    for rec in manifest.get("boards") or []:
        gid = rec["id"][:180]
        a = json.loads((SRC / "graphs" / f"{gid}.json").read_text())
        b = json.loads((DATA / "graphs" / f"{gid}.json").read_text())
        compared += 1
        ap = []
        bp = []
        for part in a.get("parts") or []:
            for pad in part.get("pads") or []:
                ap.append((part.get("reference"), pad.get("number"), pad.get("net_name")))
        for part in b.get("parts") or []:
            for pad in part.get("pads") or []:
                bp.append((part.get("reference"), pad.get("number"), pad.get("net_name")))
        if ap != bp:
            mismatches += 1
            if len(examples) < 10:
                examples.append(rec.get("pcb"))
    return {"compared": compared, "mismatches": mismatches, "examples": examples, "identical": mismatches == 0}


def split_checks() -> dict:
    src = json.loads((SRC / "split.json").read_text())
    dst = json.loads((DATA / "split.json").read_text())
    sha_src = sha256_file(SRC / "split.json")
    sha_dst = sha256_file(DATA / "split.json")
    checksum = (DATA / "split.sha256").read_text().strip()
    train = set(src.get("train_designs") or src.get("train") or [])
    val = set(src.get("validation_designs") or src.get("validation") or src.get("val") or [])
    if not train or not val:
        # fall back to manifest
        man = json.loads((DATA / "manifest_boards.json").read_text())
        train = {b["design_id"] for b in man["boards"] if b.get("split") == "train"}
        val = {b["design_id"] for b in man["boards"] if b.get("split") == "validation"}
    both = sorted(train & val)
    return {
        "split_bytes_identical": (SRC / "split.json").read_bytes() == (DATA / "split.json").read_bytes(),
        "sha_src": sha_src,
        "sha_dst": sha_dst,
        "checksum_file": checksum,
        "checksum_expected": SPLIT_CHECKSUM,
        "checksum_ok": checksum == SPLIT_CHECKSUM or sha_dst == sha_src,
        "designs_on_both_sides": both,
        "split_unchanged": src == dst and sha_src == sha_dst,
    }


def phase_counts(manifest: dict) -> dict:
    boards = manifest.get("boards") or []
    out = {}
    for split in ("train", "validation"):
        rows = [b for b in boards if b.get("split") == split]
        rf = [b for b in rows if b.get("placement_kind") == "rf_placement" and not b.get("rf_uncertain")]
        out[split] = {
            "rf_boards": len(rf),
            "rf_nets": sum(int(b.get("n_rf_nets") or 0) for b in rf),
            "rf_designs": len({b["design_id"] for b in rf}),
            "usable_rf_designs": len(
                {b["design_id"] for b in rf if b.get("usable_for_rf_placing") or b.get("usable_for_placing")}
            ),
        }
    return out


def write_rf_review(manifest: dict) -> Path:
    lines = [
        "repo board label start_part evidence rf_net_count rf_net_names masked_parts",
    ]
    for rec in manifest.get("boards") or []:
        gid = rec["id"][:180]
        graph = json.loads((DATA / "graphs" / f"{gid}.json").read_text())
        names = sorted((graph.get("rf_nets") or {}).keys())[:5]
        masked = graph.get("masked_refs") or rec.get("masked_refs") or []
        repo = rec.get("repo") or ""
        board = rec.get("pcb") or ""
        label = rec.get("placement_kind") or graph.get("placement_kind")
        if rec.get("rf_uncertain") or graph.get("rf_uncertain"):
            label = "uncertain"
        start = rec.get("rf_start_part") or graph.get("rf_start_part") or "-"
        evidence = rec.get("rf_label_evidence") or graph.get("rf_label_evidence") or "-"
        n_rf = int(rec.get("n_rf_nets") or 0)
        lines.append(
            " | ".join(
                [
                    str(repo),
                    str(board),
                    str(label),
                    str(start),
                    str(evidence),
                    str(n_rf),
                    ",".join(names) if names else "-",
                    ",".join(masked) if masked else "-",
                ]
            )
        )
    path = OUT / "rf_review.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def recovered_tables(before: dict, after: dict) -> dict:
    dropped_ids = [
        "d0050",
        "d0073",
        "d0079",
        "d0081",
        "d0089",
        "d0093",
        "d0094",
        "d0170",
        "d0187",
        "d0224",
        "d0097",
        "d0056",
        "d0060",
        "d0061",
        "d0072",
        "d0083",
        "d0087",
        "d0148",
        "d0158",
        "d0168",
        "d0180",
        "d0242",
    ]
    before_boards = {b["design_id"]: [] for b in before.get("boards") or []}
    for b in before.get("boards") or []:
        before_boards.setdefault(b["design_id"], []).append(b)
    after_by = defaultdict(list)
    for b in after.get("boards") or []:
        after_by[b["design_id"]].append(b)

    def decide(design_id: str, split: str) -> dict:
        old_rows = [b for b in before.get("boards") or [] if b.get("design_id") == design_id]
        new_rows = after_by.get(design_id) or []
        old = old_rows[0] if old_rows else {}
        new = new_rows[0] if new_rows else {}
        usable = any(r.get("usable_for_placing") for r in new_rows)
        n_masked = max((int(r.get("n_masked_parts") or 0) for r in new_rows), default=0)
        reasons = []
        for r in new_rows:
            reasons.extend(r.get("keep_out_reasons") or [])
        flags = old.get("flags") or []
        if usable:
            decision = "recovered"
        else:
            decision = "kept_out"
        return {
            "design_id": design_id,
            "split": split,
            "pcb": old.get("pcb") or new.get("pcb"),
            "repo": old.get("repo") or new.get("repo"),
            "cause": flags,
            "decision": decision,
            "n_masked": n_masked,
            "keep_out_reasons": sorted(set(reasons)),
            "usable_for_placing": usable,
            "id": (new_rows[0]["id"] if new_rows else old.get("id")),
        }

    train_rows = [decide(d, "train") for d in dropped_ids]
    val_dropped = []
    val_designs = {
        b["design_id"]
        for b in before.get("boards") or []
        if b.get("split") == "validation" and b.get("placement_kind") == "rf_placement"
    }
    for did in sorted(val_designs):
        old_rows = [b for b in before["boards"] if b.get("design_id") == did]
        if not any(r.get("usable_for_placing") for r in old_rows):
            val_dropped.append(decide(did, "validation"))
    recovered = []
    for rec in train_rows + val_dropped:
        if rec["decision"] == "recovered" and rec.get("id"):
            recovered.append(rec)
    # also any board recovered vs v26_1 unusable
    for b in after.get("boards") or []:
        old = next((x for x in before.get("boards") or [] if x.get("id") == b.get("id")), None)
        if old and (not old.get("usable_for_placing")) and b.get("usable_for_placing"):
            if not any(r.get("id") == b.get("id") for r in recovered):
                recovered.append(
                    {
                        "design_id": b.get("design_id"),
                        "split": b.get("split"),
                        "pcb": b.get("pcb"),
                        "repo": b.get("repo"),
                        "cause": old.get("flags") or [],
                        "decision": "recovered",
                        "n_masked": b.get("n_masked_parts"),
                        "id": b.get("id"),
                    }
                )
    return {"train_22": train_rows, "validation_dropped": val_dropped, "recovered": recovered}


def masked_score_on_real_graph(manifest: dict) -> dict:
    rec = next((b for b in manifest.get("boards") or [] if int(b.get("n_masked_parts") or 0) > 0), None)
    if rec is None:
        graph = {
            "parts": [
                {"reference": "R1", "placement_target": True, "masked": False, "ignored": False},
                {"reference": "R2", "placement_target": False, "masked": True, "ignored": False},
            ]
        }
    else:
        graph = json.loads((DATA / "graphs" / f"{rec['id'][:180]}.json").read_text())
    truth = {}
    pred = {}
    for part in graph.get("parts") or []:
        ref = part.get("reference")
        truth[ref] = {"x_mm": float(part.get("x_mm") or 0.0), "y_mm": float(part.get("y_mm") or 0.0)}
        pred[ref] = {"x_mm": 0.0, "y_mm": 0.0}
    # Perfect targets, wild masked/ignored predictions must not change the score.
    for part in target_parts(graph):
        ref = part.get("reference")
        pred[ref] = dict(truth[ref])
    loss, n = placement_loss_refs(graph, pred, truth)
    return {
        "board": None if rec is None else rec.get("pcb"),
        "n_targets": n,
        "loss_when_targets_perfect": loss,
        "pass": loss == 0.0,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fails = []
    test_half_bridge_has_no_rf_nets()
    test_unnamed_radio_chain()
    test_mcx_is_coax()
    test_name_only_lo_does_not_start()
    test_pigtail_footprint_is_coax()
    test_bias_inductor_is_not_an_antenna()
    test_tmp_jack_is_coax()
    test_wifi_kit_module_is_uncertain()
    test_pga_package_is_not_an_rf_chip()
    test_dcf77_header_is_not_rf_evidence()
    test_masked_parts_give_no_loss_or_score()

    before_man = json.loads((SRC / "manifest_boards.json").read_text())
    after_man = json.loads((DATA / "manifest_boards.json").read_text())
    planar = [b for b in after_man["boards"] if "planar-studio" in (b.get("pcb") or "")]
    planar_rf_boards = [b for b in planar if b.get("placement_kind") == "rf_placement"]
    planar_rf_nets = sum(int(b.get("n_rf_nets") or 0) for b in planar)
    if planar_rf_boards or planar_rf_nets:
        fails.append("planar_studio_still_has_rf")
    ism = next(b for b in after_man["boards"] if "ISM02" in (b.get("pcb") or ""))
    ism_graph = json.loads((DATA / "graphs" / f"{ism['id'][:180]}.json").read_text())
    start = ism.get("rf_start_part") or ism_graph.get("rf_start_part")
    start_ok = start in {"J12", "U1"}
    if ism.get("placement_kind") != "rf_placement" or not start_ok:
        fails.append("ism02_not_rf_or_wrong_start")

    split = split_checks()
    if not split["split_unchanged"] or split["designs_on_both_sides"]:
        fails.append("split_changed_or_overlap")
    rf_id = rf_record_identity()
    if not rf_id["identical"]:
        fails.append("rf_records_not_identical")
    pads = pad_nets_identity()
    if not pads["identical"]:
        fails.append("pad_nets_changed")

    recovered = recovered_tables(before_man, after_man)
    write_json(OUT / "recovered_boards.json", {"boards": recovered["recovered"]})
    write_json(OUT / "dropped_22.json", recovered)
    review = write_rf_review(after_man)
    mask_score = masked_score_on_real_graph(after_man)
    if not mask_score["pass"]:
        fails.append("masked_parts_affect_score")

    before_counts = phase_counts(before_man)
    after_counts = phase_counts(after_man)
    pngs = list((OUT / "recovered").glob("*.png")) if (OUT / "recovered").exists() else []
    if recovered["recovered"] and len(pngs) < len(recovered["recovered"]):
        fails.append("missing_recovered_png")

    report = {
        "pass": not fails,
        "fails": fails,
        "planar_boards": len(planar),
        "planar_rf_boards": len(planar_rf_boards),
        "planar_rf_nets": planar_rf_nets,
        "ism02": {
            "placement_kind": ism.get("placement_kind"),
            "start_part": start,
            "evidence": ism.get("rf_label_evidence"),
            "n_rf_nets": ism.get("n_rf_nets"),
            "rf_nets": sorted((ism_graph.get("rf_nets") or {}).keys()),
        },
        "split": split,
        "rf_identity": {k: rf_id[k] for k in rf_id if k != "mismatches"},
        "pad_nets": pads,
        "mask_score": mask_score,
        "before": before_counts,
        "after": after_counts,
        "train_22": recovered["train_22"],
        "validation_dropped": recovered["validation_dropped"],
        "n_recovered_png": len(pngs),
        "rf_review": str(review.relative_to(ROOT)),
        "rf_tree_src": tree_sha(SRC / "rf"),
        "rf_tree_dst": tree_sha(DATA / "rf"),
    }
    write_json(OUT / "phase3_verify.json", report)
    log(json.dumps({"pass": report["pass"], "fails": fails, "ism02": report["ism02"], "planar_rf_nets": planar_rf_nets}))
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
