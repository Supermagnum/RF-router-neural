#!/usr/bin/env python3
"""Retrain follow-on campaign models into train/campaign_v22/.

Does not write to train/out/ and does not delete old models.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from v22_features import FEATURE_KEYS, FIXED_FEATURE_KEYS, fixed_feat_vec, ideal_s11_table  # noqa: E402

SAMPLES = ROOT / "samples"
OUT = ROOT / "train" / "campaign_v22"
LABEL = "labels_openems_embed_v22.json"


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_rows() -> list[dict]:
    rows = []
    ideal = ideal_s11_table()
    for sdir in sorted(SAMPLES.iterdir()):
        if not sdir.is_dir():
            continue
        name = sdir.name.lower()
        if "sdr-repeater" in name or "openht" in name:
            continue
        lab_p = sdir / LABEL
        feat_p = sdir / "features.json"
        if not lab_p.exists() or not feat_p.exists():
            continue
        lab = json.loads(lab_p.read_text())
        if not (lab.get("cascade_check") or {}).get("ok", True):
            continue
        feat = json.loads(feat_p.read_text())
        place = json.loads((sdir / "placement.json").read_text()) if (sdir / "placement.json").exists() else {}
        fam = place.get("family") or {}
        band = place.get("band") or feat.get("band") or ""
        rows.append(
            {
                "id": sdir.name,
                "repo": fam.get("repo") or "unknown",
                "X": fixed_feat_vec(feat, band, ideal),
                "S11_dB": lab.get("S11_dB"),
                "S21_dB": lab.get("S21_dB"),
            }
        )
    return [r for r in rows if r["S11_dB"] is not None and r["S21_dB"] is not None]


def main() -> None:
    import lightgbm as lgb

    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    if len(rows) < 20:
        raise SystemExit(f"too few rows: {len(rows)}")
    X = np.asarray([r["X"] for r in rows], dtype=float)
    trained = _utc()
    stamp = trained.replace(":", "").replace("-", "")
    dest = OUT / f"n{len(rows)}_{stamp}"
    dest.mkdir(parents=True, exist_ok=False)
    report = {
        "trained_utc": trained,
        "n": len(rows),
        "model_dir": str(dest),
        "parent_dir": str(OUT),
        "old_models_kept": str(ROOT / "train" / "out"),
        "feature_keys": FIXED_FEATURE_KEYS,
        "baseline_feature_keys": FEATURE_KEYS,
        "metrics": {},
    }
    for key in ("S11_dB", "S21_dB"):
        y = np.asarray([float(r[key]) for r in rows], dtype=float)
        model = lgb.LGBMRegressor(
            n_estimators=120, max_depth=5, learning_rate=0.07, verbose=-1, n_jobs=16, random_state=22
        )
        model.fit(X, y)
        pred = model.predict(X)
        mae = float(np.mean(np.abs(pred - y)))
        path = dest / f"lgbm_abs_{key}_campaign_v22.txt"
        model.booster_.save_model(str(path))
        report["metrics"][key] = {"train_mae": mae, "model": str(path)}
    (dest / "retrain_report.json").write_text(json.dumps(report, indent=2))
    (OUT / "latest_retrain.json").write_text(json.dumps({"trained_utc": trained, "model_dir": str(dest), "n": len(rows)}, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
