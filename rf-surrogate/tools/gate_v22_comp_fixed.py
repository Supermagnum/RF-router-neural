#!/usr/bin/env python3
"""Gate the fixed component-feature models with the v22 protocol.

Direct dB deltas, shuffled GroupKFold, seeds 7/19/41/73/101. 1296 MHz is
scored only where labels exist. Missing component values are imputed from
the train fold only. Existing 43-feature and failed 89-feature models are
not modified.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from gate_v22_final import (  # noqa: E402
    FREQS,
    LABEL,
    SAMPLES,
    SEEDS,
    TARGETS,
    bootstrap_mae,
    fit_predict,
    local_at,
    score,
    shuffled_group_folds,
    source_info,
)
from mlp_v22 import Standardizer, fit_mlp, scale_targets, summarize, target_matrix  # noqa: E402
from v22_comp_features import (  # noqa: E402
    COMP_FEATURE_KEYS,
    LEGACY_COMP_FEATURE_KEYS,
    MODEL_FEATURE_KEYS,
    expanded_feat_vec,
    legacy_expanded_feat_vec,
    median_impute_apply,
    median_impute_fit,
)
from v22_features import FIXED_FEATURE_KEYS, fixed_feat_vec, ideal_s11_table, s11_mesh_artefact  # noqa: E402

OUT = ROOT / "out" / "v22_comp_fixed"
FAILED_GATE = ROOT / "out" / "v22_comp" / "gate_check.json"


def load_rows(ideal: dict) -> tuple[list[dict], list[str], dict]:
    raw = []
    cascade_fail = []
    artefact = {name: 0 for name in FREQS}
    for sdir in sorted(SAMPLES.iterdir()):
        if not sdir.is_dir():
            continue
        name = sdir.name.lower()
        if "sdr-repeater" in name or "openht" in name:
            continue
        lab_p = sdir / LABEL
        feat_p = sdir / "features.json"
        place_p = sdir / "placement.json"
        if not lab_p.exists() or not feat_p.exists() or not place_p.exists():
            continue
        lab = json.loads(lab_p.read_text())
        if (lab.get("label_version") or lab.get("label_source")) != "openems-embed-v2.2":
            continue
        feat = json.loads(feat_p.read_text())
        place = json.loads(place_p.read_text())
        info = source_info(sdir)
        if not bool((lab.get("cascade_check") or {}).get("ok")):
            cascade_fail.append(sdir.name)
            continue
        loc = {}
        flags = {}
        for fname, fhz in FREQS.items():
            st = local_at(lab, fhz)
            if not st or st.get("S11_dB") is None or st.get("S21_dB") is None:
                continue
            s11 = float(st["S11_dB"])
            flag = s11_mesh_artefact(s11)
            if flag:
                artefact[fname] += 1
            loc[fname] = {"S11_dB": s11, "S21_dB": float(st["S21_dB"])}
            flags[fname] = flag
        if "145" not in loc or "435" not in loc:
            continue
        band = info["band"] or feat.get("band") or ""
        raw.append(
            {
                "id": sdir.name,
                "info": info,
                "loc": loc,
                "flags": flags,
                "X_fix": fixed_feat_vec(feat, band, ideal),
                "X_comp": expanded_feat_vec(feat, band, ideal, place),
                "X_legacy": legacy_expanded_feat_vec(feat, band, ideal, place),
            }
        )

    by_fam = defaultdict(list)
    for r in raw:
        by_fam[(r["info"]["repo"], r["info"]["chain"])].append(r)
    anchors = {}
    for key, rows in by_fam.items():
        anc = next((r for r in rows if "anchor" in (r["info"]["tag"] or "")), None)
        if anc is None:
            anc = sorted(rows, key=lambda x: x["id"])[0]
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
        rows.append(
            {
                "id": r["id"],
                "group": r["info"]["group"],
                "X_fix": r["X_fix"],
                "X_comp": r["X_comp"],
                "X_legacy": r["X_legacy"],
                "y": y,
                "present": present,
                "flags": r["flags"],
            }
        )
    return rows, cascade_fail, artefact


def oof_lgbm(rows: list[dict], target: str, seed: int, xkey: str, impute: bool):
    band = target.split("_", 1)[1]
    idx = [i for i, r in enumerate(rows) if band in r["present"]]
    X = np.asarray([rows[i][xkey] for i in idx], dtype=float)
    y = np.asarray([rows[i]["y"][target] for i in idx], dtype=float)
    groups = np.asarray([rows[i]["group"] for i in idx])
    n_splits = min(5, len(set(groups.tolist())))
    pred = np.zeros(len(idx))
    for tr, te in shuffled_group_folds(groups, n_splits, seed):
        Xtr, Xte = X[tr], X[te]
        if impute:
            med = median_impute_fit(Xtr)
            Xtr = median_impute_apply(Xtr, med)
            Xte = median_impute_apply(Xte, med)
        pred[te] = fit_predict(Xtr, y[tr], Xte, seed)
    return y, pred, groups


def eval_lgbm(rows: list[dict], xkey: str, tag: str, impute: bool) -> dict:
    out = {}
    for target in TARGETS:
        seed_scores = []
        seed_preds = []
        y_ref = None
        g_ref = None
        for seed in SEEDS:
            y, pred, groups = oof_lgbm(rows, target, seed, xkey, impute)
            sc = score(y, pred)
            seed_scores.append(sc)
            seed_preds.append(pred)
            y_ref, g_ref = y, groups
            print(f"{tag} {target} seed={seed} mae={sc['mae']:.4f} gate={sc['gate']:.4f}", flush=True)
        pred_mean = np.mean(np.vstack(seed_preds), axis=0)
        boot = bootstrap_mae(y_ref, pred_mean, g_ref)
        maes = [s["mae"] for s in seed_scores]
        mae_mean = float(np.mean(maes))
        gate = seed_scores[0]["gate"]
        out[target] = {
            "n": seed_scores[0]["n"],
            "mae_mean": mae_mean,
            "mae_seed_std": float(np.std(maes, ddof=0)),
            "mae_seeds": maes,
            "gate": gate,
            "label_std": seed_scores[0]["std"],
            "bootstrap": boot,
            "mae_plus_boot_std": mae_mean + boot["spread_std"],
            "pass_point": bool(mae_mean <= gate),
            "pass_mae_plus_std": bool(mae_mean + boot["spread_std"] <= gate),
        }
        print(
            f"{tag} {target} mae={mae_mean:.4f} seed_std={out[target]['mae_seed_std']:.4f} "
            f"boot_std={boot['spread_std']:.4f} gate={gate:.4f} point={out[target]['pass_point']}",
            flush=True,
        )
    return out


def oof_mlp_imputed(X, Y, M, groups, seed: int) -> np.ndarray:
    pred = np.zeros_like(Y)
    n_splits = min(5, len(set(groups.tolist())))
    for tr, te in shuffled_group_folds(groups, n_splits, seed):
        med = median_impute_fit(X[tr])
        Xtr = median_impute_apply(X[tr], med)
        Xte = median_impute_apply(X[te], med)
        scaler = Standardizer().fit(Xtr)
        Ys, mean, scale = scale_targets(Y, M, tr)
        model, _hist = fit_mlp(scaler.transform(Xtr), Ys[tr], M[tr], seed, Y.shape[1])
        raw = model.predict(scaler.transform(Xte))
        pred[te] = raw * scale + mean
    return pred


def eval_mlp(rows: list[dict], xkey: str, tag: str) -> dict:
    packed = [{**r, "X_fix": r[xkey]} for r in rows]
    X, Y, M, groups = target_matrix(packed)
    preds = []
    for seed in SEEDS:
        print(f"{tag} MLP seed={seed}", flush=True)
        preds.append(oof_mlp_imputed(X, Y, M, groups, seed))
    return summarize(Y, M, groups, preds)


def lime_heldout_z(rows: list[dict], xkey: str, keys: list[str], impute: bool) -> dict:
    X = np.asarray([r[xkey] for r in rows], dtype=float)
    groups = np.asarray([r["group"] for r in rows])
    n_splits = min(5, len(set(groups.tolist())))
    per_seed = []
    global_max = 0.0
    worst = None
    for seed in SEEDS:
        seed_max = 0.0
        seed_feat = None
        for tr, te in shuffled_group_folds(groups, n_splits, seed):
            if "myriadrf/LimeRFE" not in set(groups[te].tolist()):
                continue
            Xtr, Xte = X[tr], X[te]
            if impute:
                med = median_impute_fit(Xtr)
                Xtr = median_impute_apply(Xtr, med)
                Xte = median_impute_apply(Xte, med)
            scaler = Standardizer().fit(Xtr)
            Z = scaler.transform(Xte)
            lime = groups[te] == "myriadrf/LimeRFE"
            absmax = np.max(np.abs(Z[lime]), axis=0)
            k = int(np.argmax(absmax))
            if float(absmax[k]) > seed_max:
                seed_max = float(absmax[k])
                seed_feat = keys[k]
            if seed_max > global_max:
                global_max = seed_max
                worst = {"seed": seed, "feature": seed_feat, "max_abs_z": seed_max}
        per_seed.append({"seed": seed, "max_abs_z": seed_max, "feature": seed_feat})
        print(f"LimeRFE held-out {xkey} seed={seed} max|z|={seed_max:.3f} feat={seed_feat}", flush=True)
    return {"per_seed": per_seed, "max_abs_z": global_max, "worst": worst}


def stored_mae(block: dict) -> dict:
    return {target: {"mae_mean": block[target]["mae_mean"], "gate": block[target]["gate"], "pass_point": block[target]["pass_point"]} for target in TARGETS}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== ideal S11 ===", flush=True)
    ideal = ideal_s11_table()
    rows, cascade_fail, artefact = load_rows(ideal)
    print(f"rows={len(rows)} cascade_fail={len(cascade_fail)} s11_gt_1={artefact}", flush=True)
    print("features_43", len(FIXED_FEATURE_KEYS), "features_model", len(MODEL_FEATURE_KEYS), flush=True)

    print("=== LimeRFE held-out z-scores ===", flush=True)
    z_before = lime_heldout_z(rows, "X_legacy", list(FIXED_FEATURE_KEYS) + list(LEGACY_COMP_FEATURE_KEYS), impute=False)
    z_after = lime_heldout_z(rows, "X_comp", MODEL_FEATURE_KEYS, impute=True)

    print("=== LightGBM fixed ===", flush=True)
    lgbm_fixed = eval_lgbm(rows, "X_comp", "lgbm_fixed", impute=True)
    print("=== MLP fixed ===", flush=True)
    mlp_fixed = eval_mlp(rows, "X_comp", "mlp_fixed")

    failed = json.loads(FAILED_GATE.read_text()) if FAILED_GATE.exists() else {}
    report = {
        "n_rows": len(rows),
        "cascade_fail_ids": cascade_fail,
        "ideal_s11": ideal,
        "seeds": list(SEEDS),
        "fold": "shuffled GroupKFold by board; gen-v2.2 by topology",
        "s11_gt_1_counts": artefact,
        "feature_keys_43": FIXED_FEATURE_KEYS,
        "feature_keys_stored": list(FIXED_FEATURE_KEYS) + list(COMP_FEATURE_KEYS),
        "feature_keys_model": MODEL_FEATURE_KEYS,
        "imputation": "train-fold median for missing component values; missingness flags kept",
        "limerfe_heldout_z_before": z_before,
        "limerfe_heldout_z_after": z_after,
        "lightgbm_43": failed.get("lightgbm_43"),
        "lightgbm_89_failed": failed.get("lightgbm_comp"),
        "mlp_43": failed.get("mlp_43"),
        "mlp_89_failed": failed.get("mlp_comp"),
        "lightgbm_fixed": lgbm_fixed,
        "mlp_fixed": mlp_fixed,
        "stored_43_and_failed_89": {
            "lightgbm_43": stored_mae(failed["lightgbm_43"]) if failed.get("lightgbm_43") else None,
            "lightgbm_89_failed": stored_mae(failed["lightgbm_comp"]) if failed.get("lightgbm_comp") else None,
            "mlp_43": stored_mae(failed["mlp_43"]) if failed.get("mlp_43") else None,
            "mlp_89_failed": stored_mae(failed["mlp_comp"]) if failed.get("mlp_comp") else None,
        },
    }
    (OUT / "gate_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", OUT / "gate_check.json", flush=True)
    mlp_pass = all(mlp_fixed[t]["pass_point"] for t in TARGETS)
    lgbm_pass = all(lgbm_fixed[t]["pass_point"] for t in TARGETS)
    print(f"lgbm_fixed_all_point_gates={lgbm_pass} mlp_fixed_all_point_gates={mlp_pass}", flush=True)


if __name__ == "__main__":
    main()
