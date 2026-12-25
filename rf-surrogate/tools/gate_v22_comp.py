#!/usr/bin/env python3
"""Gate the expanded component-feature models with the v22 protocol.

Direct dB deltas, shuffled GroupKFold, seeds 7/19/41/73/101. 1296 MHz is
scored only where labels exist. Existing 43-feature models are not modified.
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
from v22_comp_features import (  # noqa: E402
    LEGACY_COMP_FEATURE_KEYS,
    legacy_expanded_feat_vec,
)
from v22_features import FIXED_FEATURE_KEYS, fixed_feat_vec, ideal_s11_table, s11_mesh_artefact  # noqa: E402

COMP_FIXED_FEATURE_KEYS = list(FIXED_FEATURE_KEYS) + list(LEGACY_COMP_FEATURE_KEYS)
from mlp_v22 import oof_mlp, summarize, target_matrix  # noqa: E402

OUT = ROOT / "out" / "v22_comp"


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
                "X_comp": legacy_expanded_feat_vec(feat, band, ideal, place),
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
                "y": y,
                "present": present,
                "flags": r["flags"],
            }
        )
    return rows, cascade_fail, artefact


def oof_lgbm(rows: list[dict], target: str, seed: int, xkey: str):
    band = target.split("_", 1)[1]
    idx = [i for i, r in enumerate(rows) if band in r["present"]]
    X = np.asarray([rows[i][xkey] for i in idx], dtype=float)
    y = np.asarray([rows[i]["y"][target] for i in idx], dtype=float)
    groups = np.asarray([rows[i]["group"] for i in idx])
    n_splits = min(5, len(set(groups.tolist())))
    pred = np.zeros(len(idx))
    for tr, te in shuffled_group_folds(groups, n_splits, seed):
        pred[te] = fit_predict(X[tr], y[tr], X[te], seed)
    return y, pred, groups


def eval_lgbm(rows: list[dict], xkey: str, tag: str) -> dict:
    out = {}
    for target in TARGETS:
        seed_scores = []
        seed_preds = []
        y_ref = None
        g_ref = None
        for seed in SEEDS:
            y, pred, groups = oof_lgbm(rows, target, seed, xkey)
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


def eval_mlp(rows: list[dict], xkey: str, tag: str) -> dict:
    packed = []
    for r in rows:
        packed.append({**r, "X_fix": r[xkey]})
    X, Y, M, groups = target_matrix(packed)
    preds = []
    for seed in SEEDS:
        print(f"{tag} MLP seed={seed}", flush=True)
        preds.append(oof_mlp(X, Y, M, groups, seed))
    return summarize(Y, M, groups, preds)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== ideal S11 ===", flush=True)
    ideal = ideal_s11_table()
    rows, cascade_fail, artefact = load_rows(ideal)
    print(f"rows={len(rows)} cascade_fail={len(cascade_fail)} s11_gt_1={artefact}", flush=True)
    print("features_43", len(FIXED_FEATURE_KEYS), "features_comp", len(COMP_FIXED_FEATURE_KEYS), flush=True)
    print("=== LightGBM 43 ===", flush=True)
    lgbm_43 = eval_lgbm(rows, "X_fix", "lgbm43")
    print("=== LightGBM component ===", flush=True)
    lgbm_comp = eval_lgbm(rows, "X_comp", "lgbm_comp")
    print("=== MLP 43 ===", flush=True)
    mlp_43 = eval_mlp(rows, "X_fix", "mlp43")
    print("=== MLP component ===", flush=True)
    mlp_comp = eval_mlp(rows, "X_comp", "mlp_comp")
    report = {
        "n_rows": len(rows),
        "cascade_fail_ids": cascade_fail,
        "ideal_s11": ideal,
        "seeds": list(SEEDS),
        "fold": "shuffled GroupKFold by board; gen-v2.2 by topology",
        "s11_gt_1_counts": artefact,
        "feature_keys_43": FIXED_FEATURE_KEYS,
        "feature_keys_comp": COMP_FIXED_FEATURE_KEYS,
        "lightgbm_43": lgbm_43,
        "lightgbm_comp": lgbm_comp,
        "mlp_43": mlp_43,
        "mlp_comp": mlp_comp,
    }
    (OUT / "gate_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print("wrote", OUT / "gate_check.json", flush=True)


if __name__ == "__main__":
    main()
