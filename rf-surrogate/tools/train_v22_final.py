#!/usr/bin/env python3
"""Train final v22 LightGBM models on all cascade-passing complete samples."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gate_v22_final import load_rows  # noqa: E402
from v22_features import FIXED_FEATURE_KEYS, ideal_s11_table  # noqa: E402

OUT = ROOT / "models" / "v22_final"
TARGETS = [f"{kind}_{band}" for band in ("145", "435", "870", "1296") for kind in ("dS21", "dS11")]
LGBM_KW = dict(n_estimators=120, max_depth=5, learning_rate=0.07, verbose=-1, n_jobs=16)


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT.parent), text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    import lightgbm as lgb

    OUT.mkdir(parents=True, exist_ok=True)
    ideal = ideal_s11_table()
    rows, cascade_fail, artefact = load_rows(ideal)
    scores = {}
    gate_path = ROOT / "out" / "v22_final" / "gate_check.json"
    if gate_path.exists():
        scores = json.loads(gate_path.read_text()).get("fixed") or {}
    trained = utc()
    manifest = {
        "trained_utc": trained,
        "git_hash": git_hash(),
        "n_rows": len(rows),
        "cascade_fail": len(cascade_fail),
        "feature_keys": FIXED_FEATURE_KEYS,
        "ideal_s11": ideal,
        "s11_gt_1_counts": artefact,
        "model": "LightGBM n_estimators=120 max_depth=5 learning_rate=0.07",
        "targets": {},
        "note": "Models predict direct dB deltas versus the family anchor. Complex dS11 is not a gated target.",
    }
    for target in TARGETS:
        band = target.split("_", 1)[1]
        use = [r for r in rows if band in r["present"]]
        X = np.asarray([r["X_fix"] for r in use], dtype=float)
        y = np.asarray([r["y"][target] for r in use], dtype=float)
        model = lgb.LGBMRegressor(random_state=22, **LGBM_KW)
        model.fit(X, y)
        pred = model.predict(X)
        path = OUT / f"lgbm_{target}.txt"
        model.booster_.save_model(str(path))
        manifest["targets"][target] = {
            "n": len(use),
            "train_mae": float(np.mean(np.abs(pred - y))),
            "model": path.name,
            "gate_score": scores.get(target),
        }
        print(f"trained {target} n={len(use)}", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", OUT / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
