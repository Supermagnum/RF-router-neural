#!/usr/bin/env python3
"""Train v23_measured LightGBM models on measured RF-chain inputs.

Does not modify models/v22_* or sample labels. Hold-out boards are scored
once at the end. Missing measured values stay missing.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gate_v22_final import FREQS, LABEL, local_at  # noqa: E402
from measure_rf_chain import INPUT_KEYS  # noqa: E402
from v22_comp_features import MODEL_FEATURE_KEYS  # noqa: E402

WORK = Path("/home/haaken/rf-neural-1357-work/v23_measured")
OUT = ROOT / "models" / "v23_measured"
SAMPLES = ROOT / "samples"
HOLDOUT_REPOS = {"cfbird/ULNA-Lband-2S", "alicjamusial/LNA"}
LGBM_KW = dict(n_estimators=120, max_depth=5, learning_rate=0.07, verbose=-1, n_jobs=16)
SEED = 22
TARGETS = [f"{kind}_{band}" for band in ("145", "435", "870", "1296") for kind in ("dS21", "dS11")]
DROP_ALWAYS = {
    "stub_count",  # depends on how a straight track was split
    "dielectric_height_mm",  # identifies the source board
    "epsilon_r",
    "copper_thickness_mm",
}
V22_MAP = {
    "rf_path_length_mm": "chain_copper_length_mm",
    "bend_count": "bend_count",
    "return_via_count_along_path": "return_via_count",
    "return_via_min_mm": "return_via_min_mm",
    "return_via_mean_mm": "return_via_mean_mm",
    "ground_pour_gap_under_rf": "ground_gap_mean_mm",
    "stub_length_total_mm": "stub_length_total_mm",
    "stub_count": "stub_count",
    "Z_proxy_mean": "z0_mean_ohm",
    "Z_proxy_std": "z0_std_ohm",
    "Z_proxy_min": "z0_min_ohm",
    "Z_proxy_max": "z0_max_ohm",
    "inout_separation_mm": "start_end_distance_mm",
    "n_vias": "n_signal_vias",
    "width_mm": "width_mean_mm",
}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT.parent), text=True).strip()
    except Exception:
        return "unknown"


def as_float(v):
    if v is None:
        return float("nan")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x if math.isfinite(x) else float("nan")


def load_labels(sample_id: str) -> dict | None:
    lab_p = SAMPLES / sample_id / LABEL
    if not lab_p.exists():
        return None
    lab = json.loads(lab_p.read_text())
    if (lab.get("label_version") or lab.get("label_source")) != "openems-embed-v2.2":
        return None
    if not bool((lab.get("cascade_check") or {}).get("ok")):
        return None
    loc = {}
    for fname, fhz in FREQS.items():
        st = local_at(lab, fhz)
        if not st or st.get("S11_dB") is None or st.get("S21_dB") is None:
            continue
        loc[fname] = {"S11_dB": float(st["S11_dB"]), "S21_dB": float(st["S21_dB"])}
    if "145" not in loc or "435" not in loc:
        return None
    return loc


def choose_inputs(rows: list[dict]) -> tuple[list[str], list[dict]]:
    kept = []
    dropped = []
    n = len(rows)
    for key in INPUT_KEYS:
        if key in DROP_ALWAYS:
            dropped.append({"key": key, "reason": "removed by rule before variance check"})
            continue
        vals = [as_float((r.get("inputs") or {}).get(key)) for r in rows]
        finite = [v for v in vals if math.isfinite(v)]
        if not finite:
            dropped.append({"key": key, "reason": "missing on every training row"})
            continue
        # Nearly constant among measured values.
        uniq = {round(v, 6) for v in finite}
        if len(uniq) <= 1 and len(finite) >= max(10, int(0.9 * n)):
            dropped.append({"key": key, "reason": "same value on nearly all measured samples"})
            continue
        # Source-board identifier: nearly constant inside each board, different across boards.
        by_group = defaultdict(list)
        for r, v in zip(rows, vals):
            by_group[r["info"]["group"]].append(v)
        constant_groups = 0
        group_values = set()
        for gvals in by_group.values():
            finite_g = [v for v in gvals if math.isfinite(v)]
            uniq_g = {round(v, 6) for v in finite_g}
            if finite_g and len(uniq_g) <= 1:
                constant_groups += 1
                group_values.add(next(iter(uniq_g)))
        if by_group and constant_groups >= max(1, int(0.9 * len(by_group))) and len(group_values) > 1:
            dropped.append({"key": key, "reason": "constant within source boards and therefore identifies the board"})
            continue
        kept.append(key)
    return kept, dropped


def vector_for(meas: dict, keys: list[str]) -> list[float]:
    inp = meas.get("inputs") or {}
    return [as_float(inp.get(k)) for k in keys]


def build_rows(measured: list[dict], keys: list[str]) -> list[dict]:
    by_id = {r["id"]: r for r in measured if r.get("ok")}
    raw = []
    for rec in measured:
        if not rec.get("ok"):
            continue
        loc = load_labels(rec["id"])
        if loc is None:
            continue
        info = rec["info"]
        if "sdr-repeater" in rec["id"].lower():
            continue
        raw.append({"meas": rec, "loc": loc, "info": info})

    by_fam = defaultdict(list)
    for r in raw:
        by_fam[(r["info"]["repo"], r["info"]["chain"])].append(r)
    anchors = {}
    for key, items in by_fam.items():
        anc = next((x for x in items if "anchor" in (x["info"].get("tag") or "")), None)
        if anc is None:
            anc = sorted(items, key=lambda x: x["meas"]["id"])[0]
        anchors[key] = anc

    rows = []
    for r in raw:
        anc = anchors[(r["info"]["repo"], r["info"]["chain"])]
        y = {}
        present = []
        for fname in FREQS:
            if fname not in r["loc"] or fname not in anc["loc"]:
                continue
            y[f"dS21_{fname}"] = r["loc"][fname]["S21_dB"] - anc["loc"][fname]["S21_dB"]
            y[f"dS11_{fname}"] = r["loc"][fname]["S11_dB"] - anc["loc"][fname]["S11_dB"]
            present.append(fname)
        x_lay = vector_for(r["meas"], keys)
        x_ref = vector_for(anc["meas"], keys)
        x_diff = []
        for a, b in zip(x_lay, x_ref):
            if math.isfinite(a) and math.isfinite(b):
                x_diff.append(a - b)
            else:
                x_diff.append(float("nan"))
        rows.append(
            {
                "id": r["meas"]["id"],
                "group": r["info"]["group"],
                "repo": r["info"]["repo"],
                "chain": r["info"]["chain"],
                "kind": r["info"]["kind"],
                "tag": r["info"]["tag"],
                "anchor_id": anc["meas"]["id"],
                "X": x_lay + x_ref + x_diff,
                "y": y,
                "present": present,
                "loc": r["loc"],
                "anc_loc": anc["loc"],
                "meas": r["meas"],
                "ref_meas": anc["meas"],
            }
        )
    return rows


def group_folds(groups: np.ndarray, n_splits: int, seed: int):
    uniq = np.array(sorted(set(groups.tolist())))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    fold_id = np.array([fold_of[g] for g in groups])
    for k in range(n_splits):
        te = np.where(fold_id == k)[0]
        tr = np.where(fold_id != k)[0]
        if len(te) == 0 or len(tr) == 0:
            continue
        yield tr, te


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def fit_lgbm(X, y):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(random_state=SEED, **LGBM_KW)
    model.fit(X, y)
    return model


def fit_linear(X, y):
    from sklearn.linear_model import LinearRegression

    Xf = np.array(X, dtype=float)
    med = np.nanmedian(Xf, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    miss = ~np.isfinite(Xf)
    Xf[miss] = np.take(med, np.where(miss)[1])
    model = LinearRegression()
    model.fit(Xf, y)
    return model, med


def predict_linear(model, med, X):
    Xf = np.array(X, dtype=float)
    miss = ~np.isfinite(Xf)
    Xf[miss] = np.take(med, np.where(miss)[1])
    return model.predict(Xf)


def oof_predict(rows, target, kind: str):
    band = target.split("_", 1)[1]
    idx = [i for i, r in enumerate(rows) if band in r["present"]]
    X = np.asarray([rows[i]["X"] for i in idx], dtype=float)
    y = np.asarray([rows[i]["y"][target] for i in idx], dtype=float)
    groups = np.asarray([rows[i]["group"] for i in idx])
    pred = np.zeros(len(idx))
    n_splits = min(5, len(set(groups.tolist())))
    if n_splits < 2:
        return idx, y, pred, groups
    for tr, te in group_folds(groups, n_splits, SEED):
        if kind == "lgbm":
            model = fit_lgbm(X[tr], y[tr])
            pred[te] = model.predict(X[te])
        elif kind == "linear":
            model, med = fit_linear(X[tr], y[tr])
            pred[te] = predict_linear(model, med, X[te])
        elif kind == "zero":
            pred[te] = 0.0
    return idx, y, pred, groups


def pair_accuracy(rows, idx, y, pred, target: str):
    """How often the model picks the better of two layouts of the same chain."""
    band = target.split("_", 1)[1]
    better_high = target.startswith("dS21")
    by_chain = defaultdict(list)
    for j, i in enumerate(idx):
        r = rows[i]
        by_chain[(r["repo"], r["chain"], r["group"])].append((j, r, y[j], pred[j]))
    pair_rows = []
    for _key, items in by_chain.items():
        if len(items) < 2:
            continue
        for a in range(len(items)):
            for b in range(a + 1, len(items)):
                ya, yb = items[a][2], items[b][2]
                pa, pb = items[a][3], items[b][3]
                if abs(ya - yb) < 1e-12:
                    continue
                true_a_better = ya > yb if better_high else ya < yb
                pred_a_better = pa > pb if better_high else pa < pb
                pair_rows.append(
                    {
                        "group": items[a][1]["group"],
                        "correct": bool(true_a_better == pred_a_better),
                    }
                )
    if not pair_rows:
        return {"n_pairs": 0, "accuracy": None, "ci95": [None, None]}
    acc = sum(1 for p in pair_rows if p["correct"]) / len(pair_rows)
    groups = sorted({p["group"] for p in pair_rows})
    rng = np.random.RandomState(SEED)
    boots = []
    by_g = defaultdict(list)
    for p in pair_rows:
        by_g[p["group"]].append(p)
    for _ in range(400):
        draw = rng.choice(groups, size=len(groups), replace=True)
        picked = []
        for g in draw:
            picked.extend(by_g[g])
        if not picked:
            continue
        boots.append(sum(1 for p in picked if p["correct"]) / len(picked))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (None, None)
    return {"n_pairs": len(pair_rows), "accuracy": acc, "ci95": [lo, hi], "n_source_boards": len(groups)}


def v22_vector(meas: dict, ref: dict, manifest: dict) -> list[float]:
    keys = manifest["feature_keys"]
    med = manifest["imputation"]["median"]
    out = []
    for i, key in enumerate(keys):
        src = V22_MAP.get(key)
        val = None
        if src:
            val = (meas.get("inputs") or {}).get(src)
        if val is None:
            out.append(float(med[i]))
        else:
            out.append(float(val))
    return out


def eval_split(rows, label: str) -> dict:
    import lightgbm as lgb

    report = {"label": label, "n_rows": len(rows), "targets": {}}
    v22_manifest = json.loads((ROOT / "models" / "v22_comp_fixed" / "manifest.json").read_text())
    v22_models = {}
    for target in TARGETS:
        v22_models[target] = lgb.Booster(model_file=str(ROOT / "models" / "v22_comp_fixed" / f"lgbm_{target}.txt"))

    for target in TARGETS:
        idx, y, pred, groups = oof_predict(rows, target, "lgbm")
        _idx, _y, pred0, _g = oof_predict(rows, target, "zero")
        _idx, _y, predl, _g = oof_predict(rows, target, "linear")
        if len(idx) == 0:
            report["targets"][target] = {"n": 0}
            continue
        # v22 on measured values, OOF is not available; score the frozen model on the same unseen folds.
        band = target.split("_", 1)[1]
        v22_pred = []
        v22_y = []
        Xv = []
        for i in idx:
            Xv.append(v22_vector(rows[i]["meas"], rows[i]["ref_meas"], v22_manifest))
            v22_y.append(rows[i]["y"][target])
        v22_pred = v22_models[target].predict(np.asarray(Xv, dtype=float))
        pairs = pair_accuracy(rows, idx, y, pred, target)
        rec = {
            "n": int(len(idx)),
            "mae_lgbm": mae(y, pred),
            "mae_no_change": mae(y, pred0),
            "mae_linear": mae(y, predl),
            "mae_v22_comp_fixed_measured": mae(v22_y, v22_pred),
            "pairs": pairs,
        }
        rec["pass"] = bool(
            rec["mae_lgbm"] < rec["mae_no_change"]
            and rec["mae_lgbm"] < rec["mae_linear"]
            and pairs["accuracy"] is not None
            and pairs["accuracy"] >= 0.65
            and pairs["ci95"][0] is not None
            and pairs["ci95"][0] > 0.50
        )
        report["targets"][target] = rec
        print(
            f"{label} {target} n={rec['n']} mae={rec['mae_lgbm']:.4f} "
            f"zero={rec['mae_no_change']:.4f} lin={rec['mae_linear']:.4f} "
            f"v22={rec['mae_v22_comp_fixed_measured']:.4f} "
            f"pair={pairs['accuracy']} ci={pairs['ci95']} pass={rec['pass']}",
            flush=True,
        )
    return report


def eval_holdout(train_rows, hold_rows) -> dict:
    import lightgbm as lgb

    report = {"label": "holdout", "n_rows": len(hold_rows), "targets": {}}
    v22_manifest = json.loads((ROOT / "models" / "v22_comp_fixed" / "manifest.json").read_text())
    for target in TARGETS:
        band = target.split("_", 1)[1]
        tr = [r for r in train_rows if band in r["present"]]
        te = [r for r in hold_rows if band in r["present"]]
        if not tr or not te:
            report["targets"][target] = {"n": 0}
            continue
        Xtr = np.asarray([r["X"] for r in tr], dtype=float)
        ytr = np.asarray([r["y"][target] for r in tr], dtype=float)
        Xte = np.asarray([r["X"] for r in te], dtype=float)
        yte = np.asarray([r["y"][target] for r in te], dtype=float)
        model = fit_lgbm(Xtr, ytr)
        pred = model.predict(Xte)
        lin, med = fit_linear(Xtr, ytr)
        pred_lin = predict_linear(lin, med, Xte)
        pred0 = np.zeros_like(yte)
        booster = lgb.Booster(model_file=str(ROOT / "models" / "v22_comp_fixed" / f"lgbm_{target}.txt"))
        Xv = np.asarray([v22_vector(r["meas"], r["ref_meas"], v22_manifest) for r in te], dtype=float)
        pred_v22 = booster.predict(Xv)
        idx = list(range(len(te)))
        pairs = pair_accuracy(te, idx, yte, pred, target)
        rec = {
            "n": int(len(te)),
            "mae_lgbm": mae(yte, pred),
            "mae_no_change": mae(yte, pred0),
            "mae_linear": mae(yte, pred_lin),
            "mae_v22_comp_fixed_measured": mae(yte, pred_v22),
            "pairs": pairs,
        }
        rec["pass"] = bool(
            rec["mae_lgbm"] < rec["mae_no_change"]
            and rec["mae_lgbm"] < rec["mae_linear"]
            and pairs["accuracy"] is not None
            and pairs["accuracy"] >= 0.65
            and pairs["ci95"][0] is not None
            and pairs["ci95"][0] > 0.50
        )
        report["targets"][target] = rec
        print(
            f"holdout {target} n={rec['n']} mae={rec['mae_lgbm']:.4f} "
            f"zero={rec['mae_no_change']:.4f} lin={rec['mae_linear']:.4f} "
            f"v22={rec['mae_v22_comp_fixed_measured']:.4f} "
            f"pair={pairs['accuracy']} ci={pairs['ci95']} pass={rec['pass']}",
            flush=True,
        )
    return report


def main() -> None:
    measured = json.loads((WORK / "measured_table.json").read_text())
    ok_rows = [r for r in measured if r.get("ok")]
    train_meas = [r for r in ok_rows if r["info"]["repo"] not in HOLDOUT_REPOS]
    keys, dropped = choose_inputs(train_meas)
    # Also drop keys that only identify source boards: constant within almost every group
    # but different across groups. Already dropping stackup. start_end_distance may remain.
    rows = build_rows(measured, keys)
    train_rows = [r for r in rows if r["repo"] not in HOLDOUT_REPOS]
    hold_rows = [r for r in rows if r["repo"] in HOLDOUT_REPOS]
    real_rows = [r for r in train_rows if r["kind"] == "real_board"]
    gen_rows = [r for r in train_rows if r["kind"] == "gen_v22"]

    print(f"keys={keys}", flush=True)
    print(f"dropped={dropped}", flush=True)
    print(f"train={len(train_rows)} hold={len(hold_rows)} real={len(real_rows)} gen={len(gen_rows)}", flush=True)

    cv_all = eval_split(train_rows, "cv_unseen_boards")
    cv_real = eval_split(real_rows, "cv_real_boards") if real_rows else {"targets": {}}
    cv_gen = eval_split(gen_rows, "cv_gen_v22") if gen_rows else {"targets": {}}
    hold = eval_holdout(train_rows, hold_rows)

    # Pass rule uses unseen-board CV on training boards, not the hold-out.
    # Hold-out is reported separately and was not used for tuning.
    passed = [t for t, rec in cv_all["targets"].items() if rec.get("pass")]

    OUT.mkdir(parents=True, exist_ok=True)
    ranges = {}
    X = np.asarray([r["X"] for r in train_rows], dtype=float) if train_rows else np.zeros((0, 1))
    feat_names = [f"lay_{k}" for k in keys] + [f"ref_{k}" for k in keys] + [f"diff_{k}" for k in keys]
    for i, name in enumerate(feat_names):
        col = X[:, i] if len(train_rows) else np.array([])
        finite = col[np.isfinite(col)] if len(col) else np.array([])
        ranges[name] = {
            "min": float(np.min(finite)) if len(finite) else None,
            "max": float(np.max(finite)) if len(finite) else None,
        }

    for target in TARGETS:
        band = target.split("_", 1)[1]
        use = [r for r in train_rows if band in r["present"]]
        if not use:
            continue
        Xt = np.asarray([r["X"] for r in use], dtype=float)
        yt = np.asarray([r["y"][target] for r in use], dtype=float)
        model = fit_lgbm(Xt, yt)
        model.booster_.save_model(str(OUT / f"lgbm_{target}.txt"))
        print(f"trained {target} n={len(use)}", flush=True)

    manifest = {
        "model": "v23_measured",
        "trained_utc": utc(),
        "git_hash": git_hash(),
        "algorithm": "LightGBM n_estimators=120 max_depth=5 learning_rate=0.07 random_state=22",
        "input_keys_layout": keys,
        "feature_names": feat_names,
        "units": {
            "path_length_mm": "mm",
            "chain_copper_length_mm": "mm",
            "bend_count": "1",
            "stub_length_total_mm": "mm",
            "return_via_count": "1",
            "return_via_min_mm": "mm",
            "return_via_mean_mm": "mm",
            "ground_gap_min_mm": "mm",
            "ground_gap_mean_mm": "mm",
            "width_mean_mm": "mm",
            "width_min_mm": "mm",
            "width_max_mm": "mm",
            "z0_mean_ohm": "ohm",
            "z0_std_ohm": "ohm",
            "z0_min_ohm": "ohm",
            "z0_max_ohm": "ohm",
            "start_end_distance_mm": "mm",
            "n_signal_vias": "1",
            "series_hop_count": "1",
            "path_connected": "1",
        },
        "allowed_range_training": ranges,
        "missing_value_rules": "Missing values stay NaN. LightGBM treats NaN as missing. Do not replace missing values with 0.",
        "frequencies_MHz": [145, 435, 870, 1296],
        "targets": TARGETS,
        "passed_targets": passed,
        "dropped_inputs": dropped,
        "n_train_rows": len(train_rows),
        "n_holdout_rows": len(hold_rows),
        "holdout_repos": sorted(HOLDOUT_REPOS),
        "cv_unseen_boards": cv_all,
        "cv_real_boards": cv_real,
        "cv_gen_v22": cv_gen,
        "holdout": hold,
        "license": "Training boards keep their source licenses. Model files are provided for local Freerouting use.",
        "note": "Inputs are layout measurements, reference-layout measurements, and their differences. Reference S-parameters are not inputs.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (WORK / "train_report.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("passed", passed, flush=True)
    print("wrote", OUT / "manifest.json", flush=True)


if __name__ == "__main__":
    main()
