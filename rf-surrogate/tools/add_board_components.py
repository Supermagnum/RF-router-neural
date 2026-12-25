#!/usr/bin/env python3
"""Add board component records to local training-tree and packaged samples.

Does not change labels, Touchstone files, splits, or ideal cascade components.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_components import (  # noqa: E402
    compact_board_record,
    enrich_existing,
    load_chain_index,
    recover_sample,
)
from v22_comp_features import COMP_FEATURE_KEYS, LEGACY_COMP_FEATURE_KEYS, component_feature_dict  # noqa: E402

SAMPLES = ROOT / "samples"
HF_SAMPLES = ROOT / "out" / "hf_stage" / "samples"
HF_PARQUET = ROOT / "out" / "hf_stage" / "data" / "train.parquet"
OUT = ROOT / "out" / "v22_comp"


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def apply_to_placement(place: dict, recovered: dict) -> dict:
    board = [compact_board_record(p) for p in recovered["board_components"]]
    existing = place.get("components")
    if isinstance(existing, list) and existing:
        rf_parts = enrich_existing(existing, recovered["board_components"] or recovered["rf_components"])
    elif recovered["rf_components"]:
        rf_parts = [compact_board_record(p) for p in recovered["rf_components"]]
        # Keep a compact RF-path list. Pads stay on records that already had them.
    elif recovered["board_components"] and recovered.get("board_component_source") == "zachnad0_schematic":
        rf_parts = [compact_board_record(p) for p in recovered["board_components"]]
    else:
        rf_parts = [] if existing == [] or existing is None else existing
        if rf_parts is None:
            rf_parts = []
    place["components"] = rf_parts
    place["board_components"] = board
    place["board_component_source"] = recovered.get("board_component_source")
    if recovered.get("board_component_note"):
        place["board_component_note"] = recovered["board_component_note"]
    elif "board_component_note" in place and recovered["board_components"]:
        place.pop("board_component_note", None)
    if recovered.get("board_component_source"):
        place["placement_source"] = place.get("placement_source") or recovered["board_component_source"]
    return place


def coverage_row(sample_id: str, place: dict) -> dict:
    board = place.get("board_components") or []
    rf_parts = place.get("components") if isinstance(place.get("components"), list) else []
    n = len(board)
    n_place = sum(1 for p in board if p.get("x_mm") is not None and p.get("y_mm") is not None)
    n_rot = sum(1 for p in board if p.get("rotation_deg") is not None)
    n_value = sum(1 for p in board if p.get("value") not in (None, ""))
    n_kind = sum(1 for p in board if p.get("kind"))
    rf_value = sum(1 for p in rf_parts if p.get("value") not in (None, ""))
    rf_kind = sum(1 for p in rf_parts if p.get("kind"))
    return {
        "sample_id": sample_id,
        "n_board": n,
        "n_rf": len(rf_parts),
        "n_place": n_place,
        "n_orientation": n_rot,
        "n_value": n_value,
        "n_kind": n_kind,
        "rf_value": rf_value,
        "rf_kind": rf_kind,
        "source": place.get("board_component_source"),
        "note": place.get("board_component_note"),
        "place_ok": bool(n and n_place == n),
        "orientation_ok": bool(n and n_rot == n),
        "value_ok": bool(n and n_value == n),
        "kind_ok": bool(n and n_kind == n),
        "unavailable": n == 0 or n_place < n or n_value < n or n_kind < n,
    }


def update_features(sample_dir: Path, place: dict) -> None:
    feat_p = sample_dir / "features.json"
    if not feat_p.exists():
        return
    feat = json.loads(feat_p.read_text())
    keep_comp = set(COMP_FEATURE_KEYS)
    for k in list(feat):
        if str(k).startswith("comp_") and k not in keep_comp:
            feat.pop(k, None)
        elif k in LEGACY_COMP_FEATURE_KEYS and k not in keep_comp:
            feat.pop(k, None)
    extra = component_feature_dict(place)
    for k, v in extra.items():
        feat[k] = v
    write_json(feat_p, feat)


def update_parquet() -> dict:
    if not HF_PARQUET.exists():
        return {"updated": False, "reason": "train.parquet missing"}
    import pandas as pd

    df = pd.read_parquet(HF_PARQUET)
    label_cols = [c for c in df.columns if c.startswith("S") or c.startswith("dS")]
    before = df[label_cols].copy()
    extras = []
    for sid in df["sample_id"].tolist():
        feat_p = HF_SAMPLES / sid / "features.json"
        if not feat_p.exists():
            feat_p = SAMPLES / sid / "features.json"
        feat = json.loads(feat_p.read_text()) if feat_p.exists() else {}
        extras.append({f"feat_{k}": feat.get(k) for k in COMP_FEATURE_KEYS})
    extra_df = pd.DataFrame(extras)
    drop_cols = [c for c in df.columns if c.startswith("feat_comp_") and c not in extra_df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    for col in extra_df.columns:
        df[col] = extra_df[col].values
    after = df[label_cols]
    if not before.equals(after):
        raise RuntimeError("parquet label columns changed; aborting parquet write")
    df.to_parquet(HF_PARQUET, index=False)
    return {"updated": True, "n_rows": int(len(df)), "n_cols": int(len(df.columns)), "added": list(extra_df.columns)}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    chain_index = load_chain_index()
    board_cache: dict = {}
    coverage = []
    unavailable = []
    counts = Counter()
    sample_dirs = sorted(p for p in SAMPLES.iterdir() if p.is_dir())
    for i, sdir in enumerate(sample_dirs, 1):
        recovered = recover_sample(sdir, chain_index, board_cache)
        train_place = json.loads((sdir / "placement.json").read_text())
        hf_dir = HF_SAMPLES / sdir.name
        hf_place = None
        if hf_dir.exists() and (hf_dir / "placement.json").exists():
            hf_place = json.loads((hf_dir / "placement.json").read_text())
            # Enrich the packaged RF-path list, then copy the same records onto
            # the training-tree placement.
            packaged = apply_to_placement(hf_place, recovered)
            write_json(hf_dir / "placement.json", packaged)
            train_place["components"] = packaged.get("components")
            train_place["board_components"] = packaged.get("board_components")
            train_place["board_component_source"] = packaged.get("board_component_source")
            if packaged.get("board_component_note"):
                train_place["board_component_note"] = packaged["board_component_note"]
            if packaged.get("placement_source") and "placement_source" not in train_place:
                train_place["placement_source"] = packaged.get("placement_source")
            write_json(sdir / "placement.json", train_place)
            update_features(hf_dir, packaged)
            update_features(sdir, packaged)
            place_for_cov = packaged
        else:
            train_place = apply_to_placement(train_place, recovered)
            write_json(sdir / "placement.json", train_place)
            update_features(sdir, train_place)
            place_for_cov = train_place
        row = coverage_row(sdir.name, place_for_cov)
        coverage.append(row)
        counts["samples"] += 1
        counts["with_board_parts"] += int(row["n_board"] > 0)
        counts["place_complete"] += int(row["place_ok"])
        counts["orientation_complete"] += int(row["orientation_ok"])
        counts["value_complete"] += int(row["value_ok"])
        counts["kind_complete"] += int(row["kind_ok"])
        counts["parts"] += row["n_board"]
        counts["parts_with_place"] += row["n_place"]
        counts["parts_with_orientation"] += row["n_orientation"]
        counts["parts_with_value"] += row["n_value"]
        counts["parts_with_kind"] += row["n_kind"]
        if row["unavailable"]:
            unavailable.append(
                {
                    "sample_id": row["sample_id"],
                    "n_board": row["n_board"],
                    "n_place": row["n_place"],
                    "n_value": row["n_value"],
                    "n_kind": row["n_kind"],
                    "note": row["note"],
                    "source": row["source"],
                }
            )
        if i % 200 == 0:
            print(f"updated {i}/{len(sample_dirs)} cache={len(board_cache)}", flush=True)

    parquet_info = update_parquet()
    report = {
        "n_training_samples": counts["samples"],
        "counts": dict(counts),
        "unavailable_n": len(unavailable),
        "unavailable": unavailable,
        "parquet": parquet_info,
    }
    write_json(OUT / "coverage.json", report)
    print(json.dumps({"counts": dict(counts), "unavailable_n": len(unavailable), "parquet": parquet_info}, indent=2), flush=True)


if __name__ == "__main__":
    main()
