"""LightGBM surrogate: features → labels, GroupShuffleSplit by repo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = ROOT / "train" / "out"


FEATURE_KEYS = [
    "rf_path_length_mm",
    "bend_count",
    "shuntC_via_min_mm",
    "shuntC_via_mean_mm",
    "inout_separation_mm",
    "inductor_pair_min_mm",
    "inductor_pair_min_angle_deg",
    "pa_to_match_mm",
    "z50_width_rel_error",
    "n_segments",
    "n_vias",
    "n_footprints",
]
LABEL_KEYS = ["S21_dB", "S11_dB", "isolation_dB", "H2_rej_dB", "H3_rej_dB"]


def build_index() -> pd.DataFrame:
    rows = []
    for sdir in sorted(SAMPLES.iterdir()):
        if not sdir.is_dir() or (sdir / "DROPPED").exists():
            continue
        feat_p = sdir / "features.json"
        sim_p = sdir / "sim.json"
        place_p = sdir / "placement.json"
        if not (feat_p.exists() and sim_p.exists()):
            continue
        feat = json.loads(feat_p.read_text())
        sim = json.loads(sim_p.read_text())
        place = json.loads(place_p.read_text()) if place_p.exists() else {}
        lab = sim.get("labels") or {}
        row = {
            "id": sdir.name,
            "family": (place.get("family") or {}).get("generator"),
            "repo": (place.get("family") or {}).get("repo"),
            "license": place.get("license"),
            "band": place.get("band") or feat.get("band"),
        }
        for k in FEATURE_KEYS:
            row[f"f_{k}"] = feat.get(k)
        for k in LABEL_KEYS:
            row[f"y_{k}"] = lab.get(k)
        rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SAMPLES.parent / "index.parquet", index=False)
    df.to_csv(OUT / "index.csv", index=False)
    return df


def train_pilot(df: pd.DataFrame) -> dict:
    try:
        import lightgbm as lgb
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.metrics import mean_absolute_error
    except ImportError as e:
        return {"error": f"missing deps: {e}", "n": len(df)}

    df = df.dropna(subset=[f"y_{k}" for k in LABEL_KEYS])
    if len(df) < 10:
        return {"error": "need >=10 samples", "n": len(df)}

    X = df[[f"f_{k}" for k in FEATURE_KEYS]].fillna(0).to_numpy()
    groups = df["repo"].fillna("unknown").to_numpy()
    report = {"n": len(df), "n_repos": int(df["repo"].nunique()), "mae": {}}

    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    tr, te = next(gss.split(X, groups=groups))
    for key in LABEL_KEYS:
        y = df[f"y_{key}"].to_numpy()
        model = lgb.LGBMRegressor(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.08,
            verbose=-1,
        )
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        mae = float(mean_absolute_error(y[te], pred))
        report["mae"][key] = mae
        model.booster_.save_model(str(OUT / f"lgbm_{key}.txt"))
    (OUT / "surrogate_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    df = build_index()
    print("index", len(df))
    print(json.dumps(train_pilot(df), indent=2))
