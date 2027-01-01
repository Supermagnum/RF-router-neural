#!/usr/bin/env python3
"""Train v26_2 models A, B and C on data/v26_2_clean.

Does not edit v26_1_clean, existing samples, or existing models.
New models are written only under models/v26_2/.
SDR-repeater stays out. LinHT-hw is scored only as a final test.
Validation is scored once, after training-fold tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gnn_place_v24 import (  # noqa: E402
    ROT_CLASSES_45,
    NumpyGNN,
    load_model,
    neighbor_anchor,
    rot_class,
)
from train_v23_measured import HOLDOUT_REPOS, build_rows, choose_inputs  # noqa: E402
from v26_2_masks import placement_loss_refs, target_parts  # noqa: E402

DATA = ROOT / "data" / "v26_2_clean"
OUT = ROOT / "out" / "v26_2"
MODEL_DIR = ROOT / "models" / "v26_2"
V23_DIR = ROOT / "models" / "v23_measured"
V23_MEASURED = Path(
    os.environ.get(
        "V23_MEASURED_TABLE",
        str(ROOT.parent.parent / "rf-neural-1357-work" / "v23_measured" / "measured_table.json"),
    )
)
V24_MODEL = ROOT / "models" / "v24_netplace" / "gnn_place.json"
BANDS = ("145", "435", "870", "1270", "1296", "1305")
SEEDS = (26, 27, 28)
TIME_LIMIT_S = 2 * 3600
KINDS = [
    "capacitor",
    "inductor",
    "resistor",
    "ferrite",
    "ic",
    "transistor",
    "diode",
    "connector",
    "filter",
    "crystal",
    "switch",
    "mechanical",
    "other",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def refuse_overwrite(path: Path) -> None:
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")


def graph_id(rec: dict) -> str:
    return rec["id"][:180]


def load_graph(rec: dict) -> dict:
    return json.loads((DATA / "graphs" / f"{graph_id(rec)}.json").read_text())


def is_sdr(text: str) -> bool:
    blob = (text or "").lower()
    return "sdr-repeater" in blob or "sdr_repeater" in blob


def swr_from_s11_db(s11_db: float) -> float | None:
    if s11_db is None or not math.isfinite(s11_db):
        return None
    mag = 10 ** (float(s11_db) / 20.0)
    if mag >= 1.0:
        return None
    return (1.0 + mag) / (1.0 - mag)


def mae(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return float("nan")
    return float(np.mean(np.abs(y - p)))


def plot_curve(path: Path, xs, ys, title: str, ylabel: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    ax.plot(xs, ys, marker="o")
    ax.set_title(title)
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def group_folds(groups: list[str], n_splits: int, seed: int):
    uniq = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    fold_id = [fold_of[g] for g in groups]
    for k in range(n_splits):
        te = [i for i, f in enumerate(fold_id) if f == k]
        tr = [i for i, f in enumerate(fold_id) if f != k]
        if te and tr:
            yield tr, te


# ---------------------------------------------------------------------------
# A. RF states
# ---------------------------------------------------------------------------


def load_rf_rows() -> tuple[list[str], list[dict]]:
    man = json.loads((DATA / "manifest_rf.json").read_text())
    rows = []
    feature_keys = None
    for rec in man["rows"]:
        sid = rec["sample_id"]
        if is_sdr(sid) or is_sdr(rec.get("family_key") or ""):
            continue
        path = DATA / "rf" / f"{sid}.json"
        raw = json.loads(path.read_text())
        feats = raw.get("features") or {}
        missing = raw.get("feature_missing") or {}
        if feature_keys is None:
            feature_keys = list(feats.keys())
        x = []
        for key in feature_keys:
            val = feats.get(key)
            miss = bool(missing.get(f"{key}_missing")) or val is None
            try:
                num = float(val) if val is not None else float("nan")
            except (TypeError, ValueError):
                num = float("nan")
                miss = True
            x.append(num)
            x.append(1.0 if miss else 0.0)
        bands = {}
        for band in BANDS:
            b = (raw.get("bands") or {}).get(band) or {}
            present = bool(b.get("present")) and not bool(b.get("masked"))
            bands[band] = {
                "present": present,
                "S11_dB": b.get("S11_dB"),
                "S21_dB": b.get("S21_dB"),
                "SWR": b.get("SWR"),
            }
        rows.append(
            {
                "sample_id": sid,
                "family_key": rec.get("family_key") or raw.get("family_key"),
                "design_id": rec.get("design_id"),
                "split": rec.get("split") or raw.get("split"),
                "weight": float(rec.get("train_weight") or rec.get("design_weight") or 1.0),
                "X": x,
                "bands": bands,
            }
        )
    names = []
    for key in feature_keys or []:
        names.append(key)
        names.append(f"{key}_missing")
    return names, rows


def rf_xy(rows: list[dict], band: str, target: str):
    xs, ys, ws, ids = [], [], [], []
    for row in rows:
        rec = row["bands"][band]
        if not rec["present"] or rec.get(target) is None:
            continue
        xs.append(row["X"])
        ys.append(float(rec[target]))
        ws.append(row["weight"])
        ids.append(row["sample_id"])
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), np.asarray(ws, dtype=float), ids


def impute_fit(X: np.ndarray) -> np.ndarray:
    med = np.nanmedian(X, axis=0)
    return np.where(np.isfinite(med), med, 0.0)


def impute_apply(X: np.ndarray, med: np.ndarray) -> np.ndarray:
    out = np.array(X, dtype=float, copy=True)
    miss = ~np.isfinite(out)
    out[miss] = np.take(med, np.where(miss)[1])
    return out


def fit_lgbm(X, y, w, seed: int, n_estimators: int, max_depth: int):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=0.07,
        random_state=seed,
        verbose=-1,
        n_jobs=8,
    )
    model.fit(X, y, sample_weight=w)
    return model


def fit_mlp(X, y, seed: int, hidden: tuple[int, ...]):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    xs = scaler.fit_transform(X)
    model = MLPRegressor(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        alpha=1e-4,
        learning_rate_init=0.001,
        max_iter=250,
        random_state=seed,
        early_stopping=False,
    )
    model.fit(xs, y)
    return {"scaler": scaler, "model": model}


def predict_mlp(bundle, X):
    xs = bundle["scaler"].transform(X)
    return bundle["model"].predict(xs)


def tune_lgbm_a(train_rows: list[dict], seed: int) -> dict:
    grid = [(80, 4), (120, 5), (160, 6)]
    groups = [r["family_key"] for r in train_rows]
    n_splits = min(4, len(set(groups)))
    scores = []
    for n_est, depth in grid:
        fold_mae = []
        for tr, te in group_folds(groups, n_splits, seed):
            tr_rows = [train_rows[i] for i in tr]
            te_rows = [train_rows[i] for i in te]
            vals = []
            for band in BANDS:
                for target in ("S11_dB", "S21_dB"):
                    Xtr, ytr, wtr, _ = rf_xy(tr_rows, band, target)
                    Xte, yte, _, _ = rf_xy(te_rows, band, target)
                    if len(ytr) < 8 or len(yte) < 2:
                        continue
                    model = fit_lgbm(Xtr, ytr, wtr, seed, n_est, depth)
                    vals.append(mae(yte, model.predict(Xte)))
            if vals:
                fold_mae.append(float(np.mean(vals)))
        scores.append(
            {
                "n_estimators": n_est,
                "max_depth": depth,
                "cv_mae": float(np.mean(fold_mae)) if fold_mae else 1e9,
            }
        )
    best = min(scores, key=lambda r: r["cv_mae"])
    return {"grid": scores, "best": best}


def tune_mlp_a(train_rows: list[dict], seed: int) -> dict:
    grid = [(64, 32), (96, 48)]
    groups = [r["family_key"] for r in train_rows]
    n_splits = min(3, len(set(groups)))
    scores = []
    for hidden in grid:
        fold_mae = []
        for tr, te in group_folds(groups, n_splits, seed):
            tr_rows = [train_rows[i] for i in tr]
            te_rows = [train_rows[i] for i in te]
            vals = []
            for band in BANDS:
                for target in ("S11_dB", "S21_dB"):
                    Xtr, ytr, _, _ = rf_xy(tr_rows, band, target)
                    Xte, yte, _, _ = rf_xy(te_rows, band, target)
                    if len(ytr) < 8 or len(yte) < 2:
                        continue
                    med = impute_fit(Xtr)
                    bundle = fit_mlp(impute_apply(Xtr, med), ytr, seed, hidden)
                    vals.append(mae(yte, predict_mlp(bundle, impute_apply(Xte, med))))
            if vals:
                fold_mae.append(float(np.mean(vals)))
        scores.append({"hidden": list(hidden), "cv_mae": float(np.mean(fold_mae)) if fold_mae else 1e9})
    best = min(scores, key=lambda r: r["cv_mae"])
    return {"grid": scores, "best": best}


def score_a_split(rows: list[dict], predict_fn) -> dict:
    per = {}
    all_true = []
    all_pred = []
    swr_true = []
    swr_pred = []
    for band in BANDS:
        per[band] = {}
        for target in ("S11_dB", "S21_dB"):
            X, y, _, ids = rf_xy(rows, band, target)
            if len(y) == 0:
                per[band][target] = {"n": 0, "mae": None}
                continue
            pred = predict_fn(band, target, X, ids)
            per[band][target] = {"n": int(len(y)), "mae": mae(y, pred)}
            all_true.extend(y.tolist())
            all_pred.extend(np.asarray(pred, dtype=float).tolist())
            if target == "S11_dB":
                for yt, yp, row_id in zip(y, pred, ids):
                    row = next(r for r in rows if r["sample_id"] == row_id)
                    stored = row["bands"][band].get("SWR")
                    pt = stored if stored is not None else swr_from_s11_db(yt)
                    pp = swr_from_s11_db(float(yp))
                    if pt is not None and pp is not None:
                        swr_true.append(float(pt))
                        swr_pred.append(float(pp))
        if swr_true:
            # filled after loop per band below
            pass
        band_swr_t, band_swr_p = [], []
        X, y, _, ids = rf_xy(rows, band, "S11_dB")
        if len(y):
            pred = predict_fn(band, "S11_dB", X, ids)
            for yt, yp, row_id in zip(y, pred, ids):
                row = next(r for r in rows if r["sample_id"] == row_id)
                stored = row["bands"][band].get("SWR")
                pt = stored if stored is not None else swr_from_s11_db(yt)
                pp = swr_from_s11_db(float(yp))
                if pt is not None and pp is not None:
                    band_swr_t.append(float(pt))
                    band_swr_p.append(float(pp))
        per[band]["SWR"] = {"n": len(band_swr_t), "mae": mae(band_swr_t, band_swr_p) if band_swr_t else None}
    return {
        "per_band": per,
        "mean_mae": mae(all_true, all_pred) if all_true else None,
        "swr_mae": mae(swr_true, swr_pred) if swr_true else None,
        "n": len(all_true),
    }


def compare_v23(val_rows: list[dict]) -> dict:
    if not V23_MEASURED.exists():
        return {"ok": False, "reason": "measured_table_missing"}
    measured = json.loads(V23_MEASURED.read_text())
    ok_rows = [r for r in measured if r.get("ok")]
    train_meas = [r for r in ok_rows if r["info"]["repo"] not in HOLDOUT_REPOS]
    keys, _dropped = choose_inputs(train_meas)
    built = build_rows(measured, keys)
    by_id = {r["id"]: r for r in built}
    import lightgbm as lgb

    models = {}
    for band in ("145", "435", "870", "1296"):
        for kind in ("dS11", "dS21"):
            path = V23_DIR / f"lgbm_{kind}_{band}.txt"
            if path.exists():
                models[f"{kind}_{band}"] = lgb.Booster(model_file=str(path))
    val_ids = [r["sample_id"] for r in val_rows]
    overlap = []
    scored = []
    missing = 0
    for row in val_rows:
        rec = by_id.get(row["sample_id"])
        if rec is None:
            missing += 1
            continue
        in_train = rec["repo"] not in HOLDOUT_REPOS
        if in_train:
            overlap.append(row["sample_id"])
        item = {"sample_id": row["sample_id"], "repo": rec["repo"], "in_v23_train": in_train, "bands": {}}
        X = np.asarray([rec["X"]], dtype=float)
        for band in ("145", "435", "870", "1296"):
            item["bands"][band] = {}
            for src, dst in (("S11_dB", "dS11"), ("S21_dB", "dS21")):
                model = models.get(f"{dst}_{band}")
                truth = row["bands"].get(band) or {}
                if model is None or band not in rec["present"] or not truth.get("present"):
                    continue
                delta = float(model.predict(X)[0])
                anc = rec["anc_loc"][band][src]
                pred_abs = anc + delta
                item["bands"][band][src] = {"pred": pred_abs, "true": float(truth[src])}
        scored.append(item)
    per = {}
    all_t, all_p = [], []
    for band in ("145", "435", "870", "1296"):
        per[band] = {}
        for src in ("S11_dB", "S21_dB"):
            yt, yp = [], []
            for item in scored:
                rec = ((item.get("bands") or {}).get(band) or {}).get(src)
                if rec:
                    yt.append(rec["true"])
                    yp.append(rec["pred"])
            per[band][src] = {"n": len(yt), "mae": mae(yt, yp) if yt else None}
            all_t.extend(yt)
            all_p.extend(yp)
    return {
        "ok": True,
        "n_validation": len(val_rows),
        "n_scored": len(scored),
        "n_missing_measured": missing,
        "n_in_v23_training": len(overlap),
        "any_in_v23_training": bool(overlap),
        "holdout_repos": sorted(HOLDOUT_REPOS),
        "note": "v23_measured predicts family-anchor deltas. Absolute S is reconstructed as anchor plus predicted delta.",
        "per_band": per,
        "mean_mae": mae(all_t, all_p) if all_t else None,
    }


def train_a() -> dict:
    t0 = time.time()
    names, rows = load_rf_rows()
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "validation"]
    test_rows = [r for r in rows if r["split"] == "test_linht"]
    log(f"A rows train={len(train_rows)} val={len(val_rows)} linht={len(test_rows)} feats={len(names)}")

    # Runtime estimate from one fold fit.
    te0 = time.time()
    X, y, w, _ = rf_xy(train_rows, "435", "S21_dB")
    fit_lgbm(X, y, w, 26, 80, 4)
    one = time.time() - te0
    estimate = one * 12 * (3 * 4 + 3) + 90
    log(f"A estimate_s={estimate:.1f} from one_fit_s={one:.2f}")
    if estimate > TIME_LIMIT_S:
        return {"trained": False, "reason": "estimate_over_2h", "estimate_s": estimate}

    lgbm_tune = tune_lgbm_a(train_rows, SEEDS[0])
    mlp_tune = tune_mlp_a(train_rows, SEEDS[0])
    best_lgb = lgbm_tune["best"]
    best_mlp = tuple(mlp_tune["best"]["hidden"])
    log(f"A tuned lgbm={best_lgb} mlp={best_mlp}")

    median = {}
    for band in BANDS:
        median[band] = {}
        for target in ("S11_dB", "S21_dB"):
            _, y, _, _ = rf_xy(train_rows, band, target)
            median[band][target] = float(np.median(y)) if len(y) else 0.0

    def median_predict(band, target, X, ids):
        return np.full(len(ids), median[band][target], dtype=float)

    median_val = score_a_split(val_rows, median_predict)

    lgbm_models = {}
    mlp_models = {}
    lgbm_seed_scores = []
    mlp_seed_scores = []
    lgbm_curves = []
    mlp_curves = []
    for seed in SEEDS:
        lgbm_models[str(seed)] = {}
        mlp_models[str(seed)] = {}
        seed_curve = []
        for band in BANDS:
            lgbm_models[str(seed)][band] = {}
            mlp_models[str(seed)][band] = {}
            for target in ("S11_dB", "S21_dB"):
                X, y, w, _ = rf_xy(train_rows, band, target)
                if len(y) < 4:
                    continue
                model = fit_lgbm(X, y, w, seed, best_lgb["n_estimators"], best_lgb["max_depth"])
                path = MODEL_DIR / "A" / f"lgbm_{target}_{band}_seed{seed}.txt"
                refuse_overwrite(path)
                path.parent.mkdir(parents=True, exist_ok=True)
                model.booster_.save_model(str(path))
                lgbm_models[str(seed)][band][target] = str(path.relative_to(ROOT))
                med = impute_fit(X)
                bundle = fit_mlp(impute_apply(X, med), y, seed, best_mlp)
                mlp_path = MODEL_DIR / "A" / f"mlp_{target}_{band}_seed{seed}.npz"
                refuse_overwrite(mlp_path)
                np.savez(
                    mlp_path,
                    median=med,
                    coefs=np.array(bundle["model"].coefs_, dtype=object),
                    intercepts=np.array(bundle["model"].intercepts_, dtype=object),
                    mean=bundle["scaler"].mean_,
                    scale=bundle["scaler"].scale_,
                    hidden=np.asarray(best_mlp),
                )
                mlp_models[str(seed)][band][target] = {
                    "path": str(mlp_path.relative_to(ROOT)),
                    "bundle": bundle,
                    "median": med,
                }
                seed_curve.append(float(bundle["model"].loss_))
        lgbm_curves.append(seed_curve)

        def make_lgb_pred(seed_key=str(seed)):
            import lightgbm as lgb

            cache = {}

            def _pred(band, target, X, ids):
                key = (band, target)
                if key not in cache:
                    cache[key] = lgb.Booster(model_file=str(ROOT / lgbm_models[seed_key][band][target]))
                return cache[key].predict(X)

            return _pred

        def make_mlp_pred(seed_key=str(seed)):
            def _pred(band, target, X, ids):
                rec = mlp_models[seed_key][band][target]
                return predict_mlp(rec["bundle"], impute_apply(X, rec["median"]))

            return _pred

        lgbm_seed_scores.append(score_a_split(val_rows, make_lgb_pred()))
        mlp_seed_scores.append(score_a_split(val_rows, make_mlp_pred()))
        mlp_curves.append(seed_curve)

    def mean_seed(scores):
        return float(np.mean([s["mean_mae"] for s in scores]))

    lgbm_mean = mean_seed(lgbm_seed_scores)
    mlp_mean = mean_seed(mlp_seed_scores)
    base = median_val["mean_mae"]
    lgbm_pass = lgbm_mean < base
    mlp_pass = mlp_mean < base

    def ensemble_predict(kind: str):
        preds = []
        if kind == "lgbm":
            import lightgbm as lgb

            boosters = {
                seed: {
                    band: {
                        target: lgb.Booster(model_file=str(ROOT / lgbm_models[str(seed)][band][target]))
                        for target in ("S11_dB", "S21_dB")
                        if target in lgbm_models[str(seed)].get(band, {})
                    }
                    for band in BANDS
                }
                for seed in SEEDS
            }

            def _pred(band, target, X, ids):
                acc = [boosters[seed][band][target].predict(X) for seed in SEEDS]
                return np.mean(acc, axis=0)

            return _pred

        def _pred(band, target, X, ids):
            acc = []
            for seed in SEEDS:
                rec = mlp_models[str(seed)][band][target]
                acc.append(predict_mlp(rec["bundle"], impute_apply(X, rec["median"])))
            return np.mean(acc, axis=0)

        return _pred

    v23 = compare_v23(val_rows)
    linht_lgbm = score_a_split(test_rows, ensemble_predict("lgbm"))
    linht_mlp = score_a_split(test_rows, ensemble_predict("mlp"))
    plot_curve(
        OUT / "curves" / "A_mlp_loss.png",
        list(range(1, len(mlp_curves[0]) + 1)),
        mlp_curves[0],
        "A MLP final training loss by target",
        "loss",
    )
    result = {
        "trained": True,
        "elapsed_s": time.time() - t0,
        "estimate_s": estimate,
        "feature_names": names,
        "n_train": len(train_rows),
        "n_validation": len(val_rows),
        "n_linht": len(test_rows),
        "n_train_designs": len({r["family_key"] for r in train_rows}),
        "n_validation_designs": len({r["family_key"] for r in val_rows}),
        "seeds": list(SEEDS),
        "lgbm_tune": lgbm_tune,
        "mlp_tune": mlp_tune,
        "median_validation": median_val,
        "lgbm_validation_seeds": lgbm_seed_scores,
        "mlp_validation_seeds": mlp_seed_scores,
        "lgbm_mean_mae": lgbm_mean,
        "mlp_mean_mae": mlp_mean,
        "baseline_mae": base,
        "lgbm_pass": lgbm_pass,
        "mlp_pass": mlp_pass,
        "v23_measured": v23,
        "linht_lgbm": linht_lgbm,
        "linht_mlp": linht_mlp,
        "models": {"lgbm": lgbm_models, "mlp": {s: {b: {t: mlp_models[s][b][t]["path"] for t in mlp_models[s][b]} for b in mlp_models[s]} for s in mlp_models}},
        "curve_png": "out/v26_2/curves/A_mlp_loss.png",
    }
    write_json(OUT / "train_A.json", result)
    write_json(
        MODEL_DIR / "A" / "settings.json",
        {
            "data": "v26_2_clean",
            "features": names,
            "seeds": list(SEEDS),
            "lgbm": best_lgb,
            "mlp_hidden": list(best_mlp),
            "bands": list(BANDS),
            "targets": ["S11_dB", "S21_dB"],
        },
    )
    log(f"A done lgbm_mae={lgbm_mean:.4f} mlp_mae={mlp_mean:.4f} median={base:.4f} pass={lgbm_pass}/{mlp_pass}")
    return result


# ---------------------------------------------------------------------------
# B. Placing and rotation
# ---------------------------------------------------------------------------


def part_key(part: dict, index: int) -> str:
    return f"{part.get('reference') or 'part'}#{index}"


def board_scale(graph: dict) -> tuple[float, float, float]:
    bbox = (graph.get("outline") or {}).get("bbox") or [0.0, 0.0, 1.0, 1.0]
    cx = 0.5 * (bbox[0] + bbox[2])
    cy = 0.5 * (bbox[1] + bbox[3])
    scale = max(bbox[2] - bbox[0], bbox[3] - bbox[1], 1.0)
    return cx, cy, scale


def movable_targets(graph: dict) -> list[int]:
    out = []
    for i, part in enumerate(graph.get("parts") or []):
        if not part.get("placement_target") or part.get("masked") or part.get("ignored"):
            continue
        if part.get("fixed") or part.get("locked"):
            continue
        if part.get("x_mm") is None or part.get("y_mm") is None:
            continue
        out.append(i)
    return out


def kind_onehot(kind: str) -> list[float]:
    v = [0.0] * len(KINDS)
    k = kind if kind in KINDS else "other"
    v[KINDS.index(k)] = 1.0
    return v


def b_features(part: dict, hidden: bool, pose: dict | None) -> np.ndarray:
    cy = part.get("courtyard") or {}
    feat = [
        *kind_onehot(part.get("kind") or "other"),
        math.log1p(float(cy.get("w_mm") or 1.0)),
        math.log1p(float(cy.get("h_mm") or 1.0)),
        1.0 if part.get("side") == "bottom" else 0.0,
        1.0 if part.get("locked") or part.get("fixed") else 0.0,
        1.0 if part.get("rf") else 0.0,
        1.0 if part.get("masked") else 0.0,
        1.0 if part.get("ignored") else 0.0,
        math.log1p(int(part.get("n_pads") or 0)),
        0.0 if hidden else 1.0,
    ]
    if hidden or pose is None:
        feat.extend([0.0, 0.0, 0.0, 1.0])
    else:
        feat.extend(
            [
                float(pose["x_mm"]),
                float(pose["y_mm"]),
                math.sin(math.radians(float(pose["rotation_deg"]))),
                math.cos(math.radians(float(pose["rotation_deg"]))),
            ]
        )
    return np.asarray(feat, dtype=np.float64)


B_FEAT_DIM = len(KINDS) + 9 + 4


class PlaceGNN(NumpyGNN):
    def __init__(self, hidden: int = 32, steps: int = 4, n_rot: int = 8, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.hidden = hidden
        self.steps = steps
        self.n_rot = n_rot
        scale_in = 1.0 / math.sqrt(B_FEAT_DIM)
        scale_h = 1.0 / math.sqrt(hidden)
        self.w_in = rng.normal(0, scale_in, size=(B_FEAT_DIM, hidden))
        self.w_msg = rng.normal(0, scale_h, size=(hidden, hidden))
        self.w_self = rng.normal(0, scale_h, size=(hidden, hidden))
        self.w_xy = rng.normal(0, scale_h, size=(hidden, 2))
        self.w_rot = rng.normal(0, scale_h, size=(hidden, n_rot))
        self.b_xy = np.zeros(2)
        self.b_rot = np.zeros(n_rot)


def graph_edges_by_index(graph: dict) -> list[tuple[int, int, float]]:
    parts = graph.get("parts") or []
    ref_to_idx = defaultdict(list)
    for i, part in enumerate(parts):
        ref_to_idx[part.get("reference")].append(i)
    edges = []
    for e in graph.get("edges") or []:
        if e.get("net_class") == "gnd":
            continue
        aa = ref_to_idx.get(e.get("a")) or []
        bb = ref_to_idx.get(e.get("b")) or []
        w = float(e.get("weight") or 1.0)
        for i in aa:
            for j in bb:
                if i != j:
                    edges.append((i, j, w))
    return edges


def adj_from_edges(n: int, edges: list[tuple[int, int, float]]) -> np.ndarray:
    adj = np.eye(n)
    for i, j, w in edges:
        adj[i, j] += w
        adj[j, i] += w
    return adj


def neighbor_center(poses: dict[int, dict], edges, idx: int, visible: set[int]):
    xs, ys, ws = [], [], []
    for a, b, w in edges:
        other = b if a == idx else a if b == idx else None
        if other is None or other not in visible:
            continue
        xs.append(poses[other]["x_mm"] * w)
        ys.append(poses[other]["y_mm"] * w)
        ws.append(w)
    if not ws:
        return None
    s = sum(ws)
    return sum(xs) / s, sum(ys) / s


def load_place_boards(split: str, rf_only: bool = False) -> list[dict]:
    man = json.loads((DATA / "manifest_boards.json").read_text())
    recovered = json.loads((OUT / "recovered_boards.json").read_text()).get("boards") or []
    recovered_ids = {r.get("id") for r in recovered}
    boards = []
    for rec in man["boards"]:
        if rec.get("split") != split:
            continue
        if is_sdr(rec.get("pcb") or "") or is_sdr(rec.get("repo") or ""):
            continue
        if not rec.get("usable_for_placing"):
            continue
        if rf_only and not (
            rec.get("placement_kind") == "rf_placement"
            and not rec.get("rf_uncertain")
            and rec.get("usable_for_rf_placing")
        ):
            continue
        if rec.get("rf_uncertain") and rf_only:
            continue
        graph = load_graph(rec)
        if len(movable_targets(graph)) < 1:
            continue
        boards.append(
            {
                "rec": rec,
                "graph": graph,
                "weight": float(rec.get("train_weight") or rec.get("design_weight") or 1.0),
                "recovered": rec.get("id") in recovered_ids,
                "kind": rec.get("placement_kind"),
            }
        )
    return boards


def displace_targets(graph: dict, hidden: set[int], rng: random.Random) -> dict[int, dict]:
    cx, cy, scale = board_scale(graph)
    poses = {}
    for i, part in enumerate(graph.get("parts") or []):
        poses[i] = {
            "x_mm": float(part.get("x_mm") or 0.0),
            "y_mm": float(part.get("y_mm") or 0.0),
            "rotation_deg": float(part.get("rotation_deg") or 0.0),
        }
    for i in hidden:
        poses[i] = {
            "x_mm": cx + rng.uniform(-0.6, 0.6) * scale,
            "y_mm": cy + rng.uniform(-0.6, 0.6) * scale,
            "rotation_deg": float(rng.choice(ROT_CLASSES_45)),
        }
    return poses


def train_place_epoch(model: PlaceGNN, boards: list[dict], rng: random.Random, lr: float, repeats: int) -> dict:
    losses = []
    pos_err = []
    rot_ok = 0
    rot_n = 0
    order = list(range(len(boards))) * max(1, repeats)
    rng.shuffle(order)
    opt = {}
    for bi in order:
        item = boards[bi]
        graph = item["graph"]
        parts = graph.get("parts") or []
        n = len(parts)
        if n < 3:
            continue
        targets = movable_targets(graph)
        if not targets:
            continue
        frac = rng.uniform(0.3, 1.0)
        n_hide = max(1, int(round(frac * len(targets))))
        hidden = set(rng.sample(targets, n_hide))
        truth = {
            i: {
                "x_mm": float(parts[i]["x_mm"]),
                "y_mm": float(parts[i]["y_mm"]),
                "rotation_deg": float(parts[i].get("rotation_deg") or 0.0),
            }
            for i in range(n)
        }
        shown = displace_targets(graph, hidden, rng)
        visible = {i for i in range(n) if i not in hidden}
        cx, cy, scale = board_scale(graph)
        feats = []
        for i, part in enumerate(parts):
            hid = i in hidden
            feats.append(b_features(part, hid, None if hid else truth[i]))
        feats = np.stack(feats, axis=0)
        for i in range(n):
            if i not in hidden:
                feats[i, -4] = (feats[i, -4] - cx) / scale
                feats[i, -3] = (feats[i, -3] - cy) / scale
        edges = graph_edges_by_index(graph)
        adj = adj_from_edges(n, edges)
        xy_pred, rot_logits, cache = model.forward(feats, adj)
        d_xy = np.zeros_like(xy_pred)
        d_rot = np.zeros_like(rot_logits)
        loss = 0.0
        for i in hidden:
            anchor = neighbor_center(truth, edges, i, visible)
            tx = (truth[i]["x_mm"] - cx) / scale
            ty = (truth[i]["y_mm"] - cy) / scale
            if anchor is not None:
                tx -= (anchor[0] - cx) / scale
                ty -= (anchor[1] - cy) / scale
            dx = float(xy_pred[i, 0] - tx)
            dy = float(xy_pred[i, 1] - ty)
            loss += (dx * dx + dy * dy) * item["weight"]
            d_xy[i, 0] = 2.0 * dx * item["weight"] / max(1, len(hidden))
            d_xy[i, 1] = 2.0 * dy * item["weight"] / max(1, len(hidden))
            cls = rot_class(truth[i]["rotation_deg"], ROT_CLASSES_45)
            logits = rot_logits[i]
            ex = np.exp(logits - np.max(logits))
            prob = ex / np.sum(ex)
            d_rot[i] = prob
            d_rot[i, cls] -= 1.0
            d_rot[i] *= item["weight"] / max(1, len(hidden))
            px = (anchor[0] if anchor else cx) + float(xy_pred[i, 0]) * scale
            py = (anchor[1] if anchor else cy) + float(xy_pred[i, 1]) * scale
            pos_err.append(math.hypot(px - truth[i]["x_mm"], py - truth[i]["y_mm"]))
            pred_cls = int(np.argmax(rot_logits[i]))
            rot_ok += int(pred_cls == cls)
            rot_n += 1
        model.backward(cache, d_xy, d_rot, lr, opt)
        losses.append(loss / max(1, len(hidden)))
        _ = shown
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "pos_mae": float(np.mean(pos_err)) if pos_err else 0.0,
        "rot_acc": (rot_ok / rot_n) if rot_n else 0.0,
    }


def predict_place(model: PlaceGNN, graph: dict) -> dict[str, dict]:
    parts = graph.get("parts") or []
    n = len(parts)
    hidden = set(movable_targets(graph))
    truth_visible = {}
    for i, part in enumerate(parts):
        if i in hidden:
            continue
        truth_visible[i] = {
            "x_mm": float(part.get("x_mm") or 0.0),
            "y_mm": float(part.get("y_mm") or 0.0),
            "rotation_deg": float(part.get("rotation_deg") or 0.0),
        }
    cx, cy, scale = board_scale(graph)
    edges = graph_edges_by_index(graph)
    adj = adj_from_edges(n, edges)
    poses = dict(truth_visible)
    pred = {}
    for step in range(max(1, model.steps)):
        feats = []
        for i, part in enumerate(parts):
            if i in hidden and step == 0:
                feats.append(b_features(part, True, None))
            elif i in hidden:
                feats.append(b_features(part, False, poses[i]))
            else:
                feats.append(b_features(part, False, truth_visible[i]))
        feats = np.stack(feats, axis=0)
        for i in range(n):
            if not (i in hidden and step == 0):
                src = poses[i] if i in poses else truth_visible[i]
                feats[i, -4] = (float(src["x_mm"]) - cx) / scale
                feats[i, -3] = (float(src["y_mm"]) - cy) / scale
        xy_pred, rot_logits, _cache = model.forward(feats, adj)
        known = dict(truth_visible)
        if step:
            known.update({i: poses[i] for i in hidden if i in poses})
        for i in hidden:
            anchor = neighbor_center(known, edges, i, set(known))
            rx = float(xy_pred[i, 0])
            ry = float(xy_pred[i, 1])
            if anchor is not None:
                x = anchor[0] + rx * scale
                y = anchor[1] + ry * scale
            else:
                x = cx + rx * scale
                y = cy + ry * scale
            cls = int(np.argmax(rot_logits[i]))
            poses[i] = {"x_mm": x, "y_mm": y, "rotation_deg": ROT_CLASSES_45[cls]}
            pred[part_key(parts[i], i)] = dict(poses[i])
            pred[parts[i].get("reference")] = dict(poses[i])
    return pred


def baseline_neighbor(graph: dict) -> dict[str, dict]:
    parts = graph.get("parts") or []
    hidden = set(movable_targets(graph))
    visible = {}
    for i, part in enumerate(parts):
        if i in hidden:
            continue
        visible[i] = {
            "x_mm": float(part.get("x_mm") or 0.0),
            "y_mm": float(part.get("y_mm") or 0.0),
            "rotation_deg": float(part.get("rotation_deg") or 0.0),
        }
    cx, cy, _scale = board_scale(graph)
    edges = graph_edges_by_index(graph)
    pred = {}
    poses = dict(visible)
    for i in hidden:
        anchor = neighbor_center(poses, edges, i, set(visible))
        rots = []
        for a, b, _w in edges:
            other = b if a == i else a if b == i else None
            if other in visible:
                rots.append(visible[other]["rotation_deg"])
        rot = Counter(rots).most_common(1)[0][0] if rots else 0.0
        x, y = (anchor if anchor is not None else (cx, cy))
        rec = {"x_mm": float(x), "y_mm": float(y), "rotation_deg": float(rot)}
        pred[part_key(parts[i], i)] = rec
        pred[parts[i].get("reference")] = rec
    return pred


def baseline_v24(graph: dict, rng: random.Random) -> dict[str, dict]:
    from gnn_place_v24 import predict_hidden

    model = load_model(V24_MODEL)
    parts = graph.get("parts") or []
    hidden_idx = set(movable_targets(graph))
    # v24 keys by reference. Duplicate refs are rare; keep first mapping.
    hidden_refs = {parts[i].get("reference") for i in hidden_idx}
    raw = predict_hidden(model, graph, hidden_refs, rng)
    pred = {}
    for i, part in enumerate(parts):
        ref = part.get("reference")
        if i in hidden_idx and ref in raw:
            pred[part_key(part, i)] = raw[ref]
            pred[ref] = raw[ref]
    return pred


def score_place_boards(boards: list[dict], predict_fn) -> dict:
    pos = []
    rot_ok = 0
    rot_n = 0
    by_kind = {"rf_placement": [], "general_placement": []}
    with_rec = []
    without_rec = []
    for item in boards:
        graph = item["graph"]
        pred = predict_fn(graph)
        truth = {}
        pred_ref = {}
        for i, part in enumerate(graph.get("parts") or []):
            key = part_key(part, i)
            truth[part.get("reference")] = {
                "x_mm": float(part.get("x_mm") or 0.0),
                "y_mm": float(part.get("y_mm") or 0.0),
            }
            src = pred.get(key) or pred.get(part.get("reference"))
            if src:
                pred_ref[part.get("reference")] = src
        loss, n = placement_loss_refs(graph, pred_ref, truth)
        if n:
            pos.append(loss)
            by_kind.setdefault(item["kind"], []).append(loss)
            with_rec.append(loss)
            if not item["recovered"]:
                without_rec.append(loss)
        for part in target_parts(graph):
            if part.get("fixed") or part.get("locked"):
                continue
            i = int(part.get("part_index") or 0)
            src = pred.get(part_key(part, i)) or pred.get(part.get("reference"))
            if not src:
                continue
            rot_n += 1
            rot_ok += int(
                rot_class(float(src.get("rotation_deg") or 0.0), ROT_CLASSES_45)
                == rot_class(float(part.get("rotation_deg") or 0.0), ROT_CLASSES_45)
            )
    def mean(xs):
        return float(np.mean(xs)) if xs else None

    return {
        "n_boards": len(boards),
        "pos_mae_mm": mean(pos),
        "rot_acc": (rot_ok / rot_n) if rot_n else None,
        "rf_pos_mae_mm": mean(by_kind.get("rf_placement") or []),
        "general_pos_mae_mm": mean(by_kind.get("general_placement") or []),
        "pos_mae_with_recovered_mm": mean(with_rec),
        "pos_mae_without_recovered_mm": mean(without_rec),
        "n_with_recovered": len(with_rec),
        "n_without_recovered": len(without_rec),
    }


def save_place_model(model: PlaceGNN, path: Path, meta: dict) -> None:
    refuse_overwrite(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v.tolist() for k, v in model.state_dict().items()}
    payload["meta"] = meta
    payload["hidden"] = model.hidden
    payload["steps"] = model.steps
    payload["n_rot"] = model.n_rot
    payload["rot_classes"] = ROT_CLASSES_45
    payload["feat_dim"] = B_FEAT_DIM
    path.write_text(json.dumps(payload) + "\n")


def load_place_model(path: Path) -> PlaceGNN:
    payload = json.loads(path.read_text())
    model = PlaceGNN(
        hidden=int(payload.get("hidden") or 32),
        steps=int(payload.get("steps") or 4),
        n_rot=int(payload.get("n_rot") or 8),
    )
    model.load_state(payload)
    return model


def train_b() -> dict:
    t0 = time.time()
    train_all = load_place_boards("train", rf_only=False)
    train_rf = [
        b
        for b in train_all
        if b["kind"] == "rf_placement" and not b["rec"].get("rf_uncertain") and b["rec"].get("usable_for_rf_placing")
    ]
    val = load_place_boards("validation", rf_only=False)
    test = load_place_boards("test_linht", rf_only=False)
    log(f"B boards train={len(train_all)} train_rf={len(train_rf)} val={len(val)} linht={len(test)}")

    rng = random.Random(26)
    probe = PlaceGNN(seed=26)
    te0 = time.time()
    train_place_epoch(probe, train_all[: min(20, len(train_all))], rng, 0.01, 1)
    per_board = (time.time() - te0) / max(1, min(20, len(train_all)))
    # 12 pretrain + 8 finetune epochs, 3 seeds, plus scoring.
    estimate = per_board * (len(train_all) * 12 + len(train_rf) * 8) * 3 + 120
    log(f"B estimate_s={estimate:.1f} per_board_s={per_board:.3f}")
    if estimate > TIME_LIMIT_S:
        # Reduce epochs rather than skip if a shorter run fits.
        max_pre = 8
        max_ft = 4
        estimate2 = per_board * (len(train_all) * max_pre + len(train_rf) * max_ft) * 3 + 120
        log(f"B reduced estimate_s={estimate2:.1f}")
        if estimate2 > TIME_LIMIT_S:
            return {"trained": False, "reason": "estimate_over_2h", "estimate_s": estimate}
        pre_epochs, ft_epochs = max_pre, max_ft
        estimate = estimate2
    else:
        pre_epochs, ft_epochs = 12, 8

    neighbor_val = score_place_boards(val, baseline_neighbor)
    v24_val = score_place_boards(val, lambda g: baseline_v24(g, random.Random(0)))
    log(f"B baselines neighbor={neighbor_val['pos_mae_mm']} v24={v24_val['pos_mae_mm']}")

    seed_scores = []
    curves = []
    model_paths = []
    for seed in SEEDS:
        model = PlaceGNN(seed=seed)
        rng = random.Random(seed)
        curve = []
        for epoch in range(pre_epochs):
            stats = train_place_epoch(model, train_all, rng, 0.01, 1)
            curve.append(stats["pos_mae"])
            log(f"B seed={seed} pre {epoch+1}/{pre_epochs} mae={stats['pos_mae']:.3f}")
        for epoch in range(ft_epochs):
            stats = train_place_epoch(model, train_rf or train_all, rng, 0.005, 1)
            curve.append(stats["pos_mae"])
            log(f"B seed={seed} ft {epoch+1}/{ft_epochs} mae={stats['pos_mae']:.3f}")
        path = MODEL_DIR / "B" / f"gnn_place_seed{seed}.json"
        save_place_model(
            model,
            path,
            {
                "seed": seed,
                "pre_epochs": pre_epochs,
                "ft_epochs": ft_epochs,
                "relative_to_connected_parts": True,
                "keep_0_and_180_distinct": True,
            },
        )
        model_paths.append(str(path.relative_to(ROOT)))
        loaded = load_place_model(path)
        score = score_place_boards(val, lambda g, m=loaded: predict_place(m, g))
        seed_scores.append(score)
        curves.append(curve)
        log(f"B seed={seed} val_mae={score['pos_mae_mm']}")

    mean_mae = float(np.mean([s["pos_mae_mm"] for s in seed_scores]))
    passed = mean_mae < neighbor_val["pos_mae_mm"] and mean_mae < v24_val["pos_mae_mm"]
    best_i = int(np.argmin([s["pos_mae_mm"] for s in seed_scores]))
    best_model = load_place_model(ROOT / model_paths[best_i])
    linht = score_place_boards(test, lambda g: predict_place(best_model, g))
    plot_curve(
        OUT / "curves" / "B_place_mae.png",
        list(range(1, len(curves[0]) + 1)),
        curves[0],
        "B placement train MAE",
        "mm",
    )
    result = {
        "trained": True,
        "elapsed_s": time.time() - t0,
        "estimate_s": estimate,
        "pre_epochs": pre_epochs,
        "ft_epochs": ft_epochs,
        "n_train_boards": len(train_all),
        "n_train_rf_boards": len(train_rf),
        "n_validation_boards": len(val),
        "n_train_designs": len({b["rec"]["design_id"] for b in train_all}),
        "n_validation_designs": len({b["rec"]["design_id"] for b in val}),
        "seeds": list(SEEDS),
        "neighbor_validation": neighbor_val,
        "v24_validation": v24_val,
        "validation_seeds": seed_scores,
        "mean_pos_mae_mm": mean_mae,
        "pass": passed,
        "linht": linht,
        "models": model_paths,
        "curve_png": "out/v26_2/curves/B_place_mae.png",
        "relative_position": True,
        "keep_0_and_180_distinct": True,
    }
    write_json(OUT / "train_B.json", result)
    write_json(
        MODEL_DIR / "B" / "settings.json",
        {
            "data": "v26_2_clean",
            "seeds": list(SEEDS),
            "pretrain": "usable general_placement and rf_placement",
            "finetune": "usable rf_placement",
            "relative_to_connected_parts": True,
            "keep_0_and_180_distinct": True,
            "rot_classes": ROT_CLASSES_45,
        },
    )
    log(f"B done mean_mae={mean_mae:.3f} pass={passed}")
    return result


# ---------------------------------------------------------------------------
# C. Connections
# ---------------------------------------------------------------------------


def pad_lookup(graph: dict) -> dict[str, dict]:
    out = {}
    for part in graph.get("parts") or []:
        ref = part.get("reference")
        for pad in part.get("pads") or []:
            key = f"{ref}.{pad.get('number')}"
            out[key] = {
                "x_mm": float(pad.get("x_mm") or part.get("x_mm") or 0.0),
                "y_mm": float(pad.get("y_mm") or part.get("y_mm") or 0.0),
                "ref": ref,
                "number": pad.get("number"),
            }
    return out


def copper_joins(graph: dict, net: str, pads: list[str], lookup: dict[str, dict]) -> set[tuple[str, str]]:
    pts = []
    for i, name in enumerate(pads):
        rec = lookup.get(name)
        if rec:
            pts.append((f"p{i}", rec["x_mm"], rec["y_mm"], name))
    tracks = [t for t in (graph.get("tracks") or []) if t.get("net") == net]
    nodes = {name: (xy[0], xy[1]) for name, xy in ((p, (lookup[p]["x_mm"], lookup[p]["y_mm"])) for p in pads if p in lookup)}
    # Union-find on pad keys and rounded track endpoints.
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def snap(x, y):
        return f"t{round(x, 2)}:{round(y, 2)}"

    for name, rec in ((p, lookup[p]) for p in pads if p in lookup):
        union(name, snap(rec["x_mm"], rec["y_mm"]))
    for tr in tracks:
        a = snap(tr["start"][0], tr["start"][1])
        b = snap(tr["end"][0], tr["end"][1])
        union(a, b)
    groups = defaultdict(list)
    for name in pads:
        if name in lookup:
            groups[find(name)].append(name)
    joins = set()
    for members in groups.values():
        if len(members) < 2:
            continue
        # Direct joins: nearest-neighbour chain inside the copper component.
        unused = set(members)
        start = members[0]
        unused.remove(start)
        while unused:
            best = None
            best_d = 1e18
            for a in members:
                if a in unused:
                    continue
                ax, ay = lookup[a]["x_mm"], lookup[a]["y_mm"]
                for b in unused:
                    d = math.hypot(ax - lookup[b]["x_mm"], ay - lookup[b]["y_mm"])
                    if d < best_d:
                        best_d = d
                        best = (a, b)
            if best is None:
                break
            a, b = best
            joins.add(tuple(sorted((a, b))))
            unused.remove(b)
    _ = pts
    return joins


def mst_joins(pads: list[str], lookup: dict[str, dict]) -> set[tuple[str, str]]:
    names = [p for p in pads if p in lookup]
    if len(names) < 2:
        return set()
    used = {names[0]}
    joins = set()
    while len(used) < len(names):
        best = None
        best_d = 1e18
        for a in used:
            for b in names:
                if b in used:
                    continue
                d = math.hypot(lookup[a]["x_mm"] - lookup[b]["x_mm"], lookup[a]["y_mm"] - lookup[b]["y_mm"])
                if d < best_d:
                    best_d = d
                    best = (a, b)
        if best is None:
            break
        joins.add(tuple(sorted(best)))
        used.add(best[1])
    return joins


def net_width_layer(graph: dict, net: str) -> tuple[float | None, str | None]:
    widths = [float(t["width_mm"]) for t in (graph.get("tracks") or []) if t.get("net") == net and t.get("width_mm") is not None]
    layers = [t.get("layer") for t in (graph.get("tracks") or []) if t.get("net") == net and t.get("layer")]
    width = float(np.median(widths)) if widths else None
    layer = Counter(layers).most_common(1)[0][0] if layers else None
    return width, layer


def fully_routed_nets(graph: dict, max_pads: int = 16) -> list[dict]:
    if graph.get("routing") != "fully_routed":
        return []
    lookup = pad_lookup(graph)
    rows = []
    for name, rec in (graph.get("nets") or {}).items():
        pads = []
        seen = set()
        for p in rec.get("pads") or []:
            if p in lookup and p not in seen:
                seen.add(p)
                pads.append(p)
        if not (2 <= len(pads) <= max_pads):
            continue
        rf = name in (graph.get("rf_nets") or {})
        width, layer = net_width_layer(graph, name)
        joins = copper_joins(graph, name, pads, lookup)
        if not joins:
            joins = mst_joins(pads, lookup)
        rows.append(
            {
                "net": name,
                "pads": pads,
                "joins": joins,
                "width": width,
                "layer": layer,
                "rf": rf,
                "class": rec.get("class"),
            }
        )
    return rows


def pair_features(lookup, a, b, net_row) -> list[float]:
    ax, ay = lookup[a]["x_mm"], lookup[a]["y_mm"]
    bx, by = lookup[b]["x_mm"], lookup[b]["y_mm"]
    return [
        math.hypot(ax - bx, ay - by),
        abs(ax - bx),
        abs(ay - by),
        float(len(net_row["pads"])),
        1.0 if net_row.get("rf") else 0.0,
        1.0 if net_row.get("class") == "gnd" else 0.0,
        1.0 if net_row.get("class") == "power" else 0.0,
    ]


def collect_c_rows(split: str) -> list[dict]:
    man = json.loads((DATA / "manifest_boards.json").read_text())
    rows = []
    for rec in man["boards"]:
        if rec.get("split") != split:
            continue
        if is_sdr(rec.get("pcb") or ""):
            continue
        graph = load_graph(rec)
        lookup = pad_lookup(graph)
        for net in fully_routed_nets(graph):
            rows.append(
                {
                    "design_id": rec.get("design_id"),
                    "kind": rec.get("placement_kind"),
                    "rf_board": rec.get("placement_kind") == "rf_placement" and not rec.get("rf_uncertain"),
                    "graph": graph,
                    "lookup": lookup,
                    "net": net,
                    "weight": float(rec.get("train_weight") or 1.0),
                }
            )
    return rows


def pairs_from_rows(rows: list[dict]):
    X, y, w = [], [], []
    for row in rows:
        pads = row["net"]["pads"]
        lookup = row["lookup"]
        joins = row["net"]["joins"]
        for i in range(len(pads)):
            for j in range(i + 1, len(pads)):
                a, b = pads[i], pads[j]
                X.append(pair_features(lookup, a, b, row["net"]))
                y.append(1 if tuple(sorted((a, b))) in joins else 0)
                w.append(row["weight"])
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), np.asarray(w, dtype=float)


def decode_joins(model, row: dict) -> set[tuple[str, str]]:
    pads = row["net"]["pads"]
    lookup = row["lookup"]
    scored = []
    for i in range(len(pads)):
        for j in range(i + 1, len(pads)):
            a, b = pads[i], pads[j]
            feat = np.asarray([pair_features(lookup, a, b, row["net"])], dtype=float)
            if hasattr(model, "predict_proba"):
                score = float(model.predict_proba(feat)[0, 1])
            else:
                score = float(model.predict(feat)[0])
            dist = math.hypot(lookup[a]["x_mm"] - lookup[b]["x_mm"], lookup[a]["y_mm"] - lookup[b]["y_mm"])
            scored.append((score, -dist, a, b))
    # Kruskal using predicted score, keep a tree of n-1 edges.
    parent = {p: p for p in pads}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    joins = set()
    for score, _nd, a, b in sorted(scored, reverse=True):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[rb] = ra
        joins.add(tuple(sorted((a, b))))
        if len(joins) >= len(pads) - 1:
            break
    return joins


def f1_joins(true: set, pred: set) -> float:
    if not true and not pred:
        return 1.0
    tp = len(true & pred)
    fp = len(pred - true)
    fn = len(true - pred)
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


def score_c(rows: list[dict], join_fn, width_fn, layer_fn) -> dict:
    f1s = []
    width_err = []
    layer_ok = 0
    layer_n = 0
    rf_f1 = []
    gen_f1 = []
    for row in rows:
        pred_joins = join_fn(row)
        f1 = f1_joins(row["net"]["joins"], pred_joins)
        f1s.append(f1)
        if row["rf_board"]:
            rf_f1.append(f1)
        else:
            gen_f1.append(f1)
        if row["net"]["width"] is not None:
            width_err.append(abs(width_fn(row) - row["net"]["width"]))
        if row["net"]["layer"] is not None:
            layer_n += 1
            layer_ok += int(layer_fn(row) == row["net"]["layer"])
    return {
        "n_nets": len(rows),
        "join_f1": float(np.mean(f1s)) if f1s else None,
        "width_mae": float(np.mean(width_err)) if width_err else None,
        "layer_acc": (layer_ok / layer_n) if layer_n else None,
        "rf_join_f1": float(np.mean(rf_f1)) if rf_f1 else None,
        "general_join_f1": float(np.mean(gen_f1)) if gen_f1 else None,
    }


def train_c() -> dict:
    t0 = time.time()
    train_rows = collect_c_rows("train")
    val_rows = collect_c_rows("validation")
    test_rows = collect_c_rows("test_linht")
    log(f"C nets train={len(train_rows)} val={len(val_rows)} linht={len(test_rows)}")
    widths = [r["net"]["width"] for r in train_rows if r["net"]["width"] is not None]
    layers = [r["net"]["layer"] for r in train_rows if r["net"]["layer"]]
    common_width = float(Counter(round(w, 3) for w in widths).most_common(1)[0][0]) if widths else 0.25
    common_layer = Counter(layers).most_common(1)[0][0] if layers else "F.Cu"

    def base_join(row):
        return mst_joins(row["net"]["pads"], row["lookup"])

    baseline = score_c(val_rows, base_join, lambda _r: common_width, lambda _r: common_layer)
    log(f"C baseline f1={baseline['join_f1']}")

    X, y, w = pairs_from_rows(train_rows)
    te0 = time.time()
    probe = fit_lgbm(X, y.astype(float), w, 26, 40, 4)
    one = time.time() - te0
    estimate = one * 3 * 3 + 60
    log(f"C estimate_s={estimate:.1f} pairs={len(y)} one_fit_s={one:.2f}")
    if estimate > TIME_LIMIT_S:
        return {"trained": False, "reason": "estimate_over_2h", "estimate_s": estimate}

    # Tune tree count on training designs only.
    groups = [r["design_id"] for r in train_rows]
    best = {"n_estimators": 80, "cv_f1": -1.0}
    grid_scores = []
    for n_est in (60, 100):
        fold_f1 = []
        for tr, te in group_folds(groups, min(3, len(set(groups))), 26):
            tr_rows = [train_rows[i] for i in tr]
            te_rows = [train_rows[i] for i in te]
            Xt, yt, wt = pairs_from_rows(tr_rows)
            model = fit_lgbm(Xt, yt.astype(float), wt, 26, n_est, 5)
            scored = score_c(te_rows, lambda row, m=model: decode_joins(m, row), lambda _r: common_width, lambda _r: common_layer)
            fold_f1.append(scored["join_f1"] or 0.0)
        rec = {"n_estimators": n_est, "cv_f1": float(np.mean(fold_f1)) if fold_f1 else 0.0}
        grid_scores.append(rec)
        if rec["cv_f1"] > best["cv_f1"]:
            best = rec
    log(f"C tuned {best}")

    seed_scores = []
    model_paths = []
    width_X = []
    width_y = []
    layer_y = []
    layer_names = sorted(set(layers)) or ["F.Cu"]
    for row in train_rows:
        pads = row["net"]["pads"]
        xs = [row["lookup"][p]["x_mm"] for p in pads]
        ys = [row["lookup"][p]["y_mm"] for p in pads]
        width_X.append(
            [
                float(len(pads)),
                max(xs) - min(xs),
                max(ys) - min(ys),
                1.0 if row["net"]["rf"] else 0.0,
            ]
        )
        width_y.append(row["net"]["width"] if row["net"]["width"] is not None else common_width)
        layer_y.append(layer_names.index(row["net"]["layer"]) if row["net"]["layer"] in layer_names else 0)
    width_X = np.asarray(width_X, dtype=float)
    width_y = np.asarray(width_y, dtype=float)
    layer_y = np.asarray(layer_y, dtype=int)

    for seed in SEEDS:
        model = fit_lgbm(X, y.astype(float), w, seed, best["n_estimators"], 5)
        path = MODEL_DIR / "C" / f"lgbm_join_seed{seed}.txt"
        refuse_overwrite(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        model.booster_.save_model(str(path))
        wmodel = fit_lgbm(width_X, width_y, np.ones(len(width_y)), seed, 80, 4)
        wpath = MODEL_DIR / "C" / f"lgbm_width_seed{seed}.txt"
        refuse_overwrite(wpath)
        wmodel.booster_.save_model(str(wpath))
        import lightgbm as lgb

        lmodel = lgb.LGBMClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.07,
            random_state=seed,
            verbose=-1,
            n_jobs=8,
        )
        lmodel.fit(width_X, layer_y)
        lpath = MODEL_DIR / "C" / f"lgbm_layer_seed{seed}.txt"
        refuse_overwrite(lpath)
        lmodel.booster_.save_model(str(lpath))
        model_paths.append(
            {
                "join": str(path.relative_to(ROOT)),
                "width": str(wpath.relative_to(ROOT)),
                "layer": str(lpath.relative_to(ROOT)),
            }
        )

        def join_fn(row, m=model):
            return decode_joins(m, row)

        def width_fn(row, m=wmodel):
            pads = row["net"]["pads"]
            xs = [row["lookup"][p]["x_mm"] for p in pads]
            ys = [row["lookup"][p]["y_mm"] for p in pads]
            feat = np.asarray(
                [[float(len(pads)), max(xs) - min(xs), max(ys) - min(ys), 1.0 if row["net"]["rf"] else 0.0]],
                dtype=float,
            )
            return float(m.predict(feat)[0])

        def layer_fn(row, m=lmodel):
            pads = row["net"]["pads"]
            xs = [row["lookup"][p]["x_mm"] for p in pads]
            ys = [row["lookup"][p]["y_mm"] for p in pads]
            feat = np.asarray(
                [[float(len(pads)), max(xs) - min(xs), max(ys) - min(ys), 1.0 if row["net"]["rf"] else 0.0]],
                dtype=float,
            )
            idx = int(m.predict(feat)[0])
            return layer_names[idx] if 0 <= idx < len(layer_names) else common_layer

        score = score_c(val_rows, join_fn, width_fn, layer_fn)
        seed_scores.append(score)
        log(f"C seed={seed} val_f1={score['join_f1']}")

    mean_f1 = float(np.mean([s["join_f1"] for s in seed_scores]))
    passed = mean_f1 > (baseline["join_f1"] or 0.0)
    # LinHT with seed 0 model
    import lightgbm as lgb

    join_b = lgb.Booster(model_file=str(ROOT / model_paths[0]["join"]))
    width_b = lgb.Booster(model_file=str(ROOT / model_paths[0]["width"]))
    layer_b = lgb.Booster(model_file=str(ROOT / model_paths[0]["layer"]))

    class Wrap:
        def __init__(self, booster, proba=False):
            self.booster = booster
            self.proba = proba

        def predict_proba(self, feat):
            p = np.clip(self.booster.predict(feat), 0.0, 1.0)
            return np.stack([1 - p, p], axis=1)

        def predict(self, feat):
            return self.booster.predict(feat)

    linht = score_c(
        test_rows,
        lambda row: decode_joins(Wrap(join_b, True), row),
        lambda row: float(
            width_b.predict(
                np.asarray(
                    [[
                        float(len(row["net"]["pads"])),
                        max(row["lookup"][p]["x_mm"] for p in row["net"]["pads"])
                        - min(row["lookup"][p]["x_mm"] for p in row["net"]["pads"]),
                        max(row["lookup"][p]["y_mm"] for p in row["net"]["pads"])
                        - min(row["lookup"][p]["y_mm"] for p in row["net"]["pads"]),
                        1.0 if row["net"]["rf"] else 0.0,
                    ]],
                    dtype=float,
                )
            )[0]
        ),
        lambda row: layer_names[int(np.argmax(layer_b.predict(np.asarray([[
            float(len(row["net"]["pads"])),
            max(row["lookup"][p]["x_mm"] for p in row["net"]["pads"]) - min(row["lookup"][p]["x_mm"] for p in row["net"]["pads"]),
            max(row["lookup"][p]["y_mm"] for p in row["net"]["pads"]) - min(row["lookup"][p]["y_mm"] for p in row["net"]["pads"]),
            1.0 if row["net"]["rf"] else 0.0,
        ]], dtype=float))))] if layer_names else common_layer,
    )
    result = {
        "trained": True,
        "elapsed_s": time.time() - t0,
        "estimate_s": estimate,
        "n_train_nets": len(train_rows),
        "n_validation_nets": len(val_rows),
        "n_train_designs": len({r["design_id"] for r in train_rows}),
        "n_validation_designs": len({r["design_id"] for r in val_rows}),
        "common_width": common_width,
        "common_layer": common_layer,
        "layer_names": layer_names,
        "tune": {"grid": grid_scores, "best": best},
        "baseline_validation": baseline,
        "validation_seeds": seed_scores,
        "mean_join_f1": mean_f1,
        "pass": passed,
        "linht": linht,
        "models": model_paths,
        "seeds": list(SEEDS),
        "max_pads": 16,
        "note": "Fully routed nets with 2 to 16 pads. The netlist fixes membership. The model predicts direct pad joins, width and layer.",
    }
    write_json(OUT / "train_C.json", result)
    write_json(
        MODEL_DIR / "C" / "settings.json",
        {
            "data": "v26_2_clean",
            "seeds": list(SEEDS),
            "common_width": common_width,
            "common_layer": common_layer,
            "layer_names": layer_names,
            "fully_routed_only": True,
        },
    )
    log(f"C done mean_f1={mean_f1:.4f} baseline={baseline['join_f1']} pass={passed}")
    _ = probe
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["A", "B", "C", "all"], default="all")
    args = parser.parse_args()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    if args.task in {"A", "all"}:
        try:
            summary["A"] = train_a()
        except Exception as exc:
            summary["A"] = {"trained": False, "error": str(exc)}
            log(f"A error: {exc}")
    if args.task in {"B", "all"}:
        try:
            summary["B"] = train_b()
        except Exception as exc:
            summary["B"] = {"trained": False, "error": str(exc)}
            log(f"B error: {exc}")
    if args.task in {"C", "all"}:
        try:
            summary["C"] = train_c()
        except Exception as exc:
            summary["C"] = {"trained": False, "error": str(exc)}
            log(f"C error: {exc}")
    write_json(OUT / "train_summary.json", {k: {kk: vv for kk, vv in rec.items() if kk not in {"lgbm_validation_seeds", "mlp_validation_seeds", "validation_seeds", "models", "feature_names"}} for k, rec in summary.items()})
    log(json.dumps({k: {"trained": v.get("trained"), "pass": v.get("pass", v.get("lgbm_pass")), "error": v.get("error"), "reason": v.get("reason")} for k, v in summary.items()}))


if __name__ == "__main__":
    main()
