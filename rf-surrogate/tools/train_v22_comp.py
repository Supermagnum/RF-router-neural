#!/usr/bin/env python3
"""Train LightGBM and MLP models on the expanded component feature vector.

Writes models/v22_comp. Does not modify models/v22_final or models/v22_mlp.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gate_v22_comp import load_rows  # noqa: E402
from mlp_v22 import Standardizer, fit_mlp, save_model, scale_targets, target_matrix  # noqa: E402
from v22_comp_features import LEGACY_COMP_FEATURE_KEYS  # noqa: E402
from v22_features import FIXED_FEATURE_KEYS, ideal_s11_table  # noqa: E402

COMP_FIXED_FEATURE_KEYS = list(FIXED_FEATURE_KEYS) + list(LEGACY_COMP_FEATURE_KEYS)

OUT = ROOT / "models" / "v22_comp"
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
    gate_path = ROOT / "out" / "v22_comp" / "gate_check.json"
    if gate_path.exists():
        scores = json.loads(gate_path.read_text())
    trained = utc()
    manifest = {
        "trained_utc": trained,
        "git_hash": git_hash(),
        "n_rows": len(rows),
        "cascade_fail": len(cascade_fail),
        "feature_keys": COMP_FIXED_FEATURE_KEYS,
        "ideal_s11": ideal,
        "s11_gt_1_counts": artefact,
        "model": "LightGBM n_estimators=120 max_depth=5 learning_rate=0.07 plus NumPy MLP 128-128-64",
        "targets": {},
        "note": "Expanded features add board component counts, RF-path values, placement summaries, and missingness flags. S-parameter labels are not inputs.",
    }
    for target in TARGETS:
        band = target.split("_", 1)[1]
        use = [r for r in rows if band in r["present"]]
        X = np.asarray([r["X_comp"] for r in use], dtype=float)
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
            "gate_score": (scores.get("lightgbm_comp") or {}).get(target),
        }
        print(f"trained {target} n={len(use)}", flush=True)

    packed = [{**r, "X_fix": r["X_comp"]} for r in rows]
    X, Y, M, _groups = target_matrix(packed)
    scaler = Standardizer().fit(X)
    Ys, y_mean, y_scale = scale_targets(Y, M, np.arange(len(X)))
    mlp, history = fit_mlp(scaler.transform(X), Ys, M, seed=22, n_out=len(TARGETS))
    save_model(mlp, scaler, y_mean, y_scale, OUT / "mlp_multi.npz")
    manifest["mlp"] = {
        "model_file": "mlp_multi.npz",
        "architecture": {
            "hidden": [128, 128, 64],
            "activation": "relu",
            "dropout": 0.1,
            "optimizer": "AdamW",
            "lr": 0.001,
            "weight_decay": 0.0001,
            "early_stopping": True,
            "outputs": TARGETS,
            "missing_1296_mask": True,
            "backend": "numpy",
        },
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "y_mean": np.asarray(y_mean).tolist(),
            "y_scale": np.asarray(y_scale).tolist(),
        },
        "history": {"epochs": history["epochs"], "best_val_loss": history["best_val_loss"]},
        "gate_score": scores.get("mlp_comp"),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("wrote", OUT / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
