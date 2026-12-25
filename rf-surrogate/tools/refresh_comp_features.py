#!/usr/bin/env python3
"""Rewrite sample component features from existing placement records.

Does not change labels, Touchstone files, splits, or ideal cascade parts.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from v22_comp_features import COMP_FEATURE_KEYS, component_feature_dict  # noqa: E402

SAMPLES = ROOT / "samples"
HF_SAMPLES = ROOT / "out" / "hf_stage" / "samples"
HF_PARQUET = ROOT / "out" / "hf_stage" / "data" / "train.parquet"
SPLITS = ROOT / "out" / "hf_stage" / "data" / "splits.json"
OUT = ROOT / "out" / "v22_comp_fixed"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def update_features(sample_dir: Path, place: dict) -> bool:
    feat_p = sample_dir / "features.json"
    if not feat_p.exists():
        return False
    feat = json.loads(feat_p.read_text())
    keep_comp = set(COMP_FEATURE_KEYS)
    for k in list(feat):
        if str(k).startswith("comp_") and k not in keep_comp:
            feat.pop(k, None)
    feat.update(component_feature_dict(place))
    write_json(feat_p, feat)
    return True


def update_parquet() -> dict:
    if not HF_PARQUET.exists():
        return {"updated": False, "reason": "train.parquet missing"}
    import pandas as pd

    df = pd.read_parquet(HF_PARQUET)
    label_cols = [c for c in df.columns if c.startswith("S") or c.startswith("dS")]
    before = df[label_cols].copy()
    extras = []
    missing = 0
    for sid in df["sample_id"].tolist():
        feat_p = HF_SAMPLES / sid / "features.json"
        if not feat_p.exists():
            feat_p = SAMPLES / sid / "features.json"
        if not feat_p.exists():
            missing += 1
            extras.append({f"feat_{k}": None for k in COMP_FEATURE_KEYS})
            continue
        feat = json.loads(feat_p.read_text())
        extras.append({f"feat_{k}": feat.get(k) for k in COMP_FEATURE_KEYS})
    extra_df = pd.DataFrame(extras)
    drop_cols = [c for c in df.columns if c.startswith("feat_comp_") and c not in set(extra_df.columns)]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    for col in extra_df.columns:
        df[col] = extra_df[col].values
    after = df[label_cols]
    if not before.equals(after):
        raise RuntimeError("parquet label columns changed; aborting parquet write")
    df.to_parquet(HF_PARQUET, index=False)
    return {
        "updated": True,
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "dropped": drop_cols,
        "added_or_kept": list(extra_df.columns),
        "missing_features": missing,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    splits_before = sha256_file(SPLITS) if SPLITS.exists() else None
    n_train = 0
    n_hf = 0
    sample_dirs = sorted(p for p in SAMPLES.iterdir() if p.is_dir())
    for i, sdir in enumerate(sample_dirs, 1):
        place_p = sdir / "placement.json"
        if not place_p.exists():
            continue
        place = json.loads(place_p.read_text())
        if update_features(sdir, place):
            n_train += 1
        hf_dir = HF_SAMPLES / sdir.name
        if hf_dir.exists() and (hf_dir / "placement.json").exists():
            hf_place = json.loads((hf_dir / "placement.json").read_text())
            if update_features(hf_dir, hf_place):
                n_hf += 1
        if i % 400 == 0:
            print(f"updated {i}/{len(sample_dirs)}", flush=True)
    parquet_info = update_parquet()
    splits_after = sha256_file(SPLITS) if SPLITS.exists() else None
    if splits_before != splits_after:
        raise RuntimeError("splits.json changed")
    report = {
        "n_training_features": n_train,
        "n_hf_features": n_hf,
        "feature_keys": COMP_FEATURE_KEYS,
        "parquet": parquet_info,
        "splits_sha256": splits_after,
    }
    write_json(OUT / "feature_refresh.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
