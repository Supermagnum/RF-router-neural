#!/usr/bin/env python3
"""Final v22 gate check on complete samples.

Direct dB dS21 and dS11 only. Complex dS11 is excluded from the gates and
from the FLAT check. GroupKFold is shuffled by seed. Spread is a board bootstrap.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from v22_features import FEATURE_KEYS, feat_vec, fixed_feat_vec, ideal_s11_table, s11_mesh_artefact  # noqa: E402

SAMPLES = ROOT / "samples"
OUT = ROOT / "out" / "v22_final"
LABEL = "labels_openems_embed_v22.json"
SEEDS = (7, 19, 41, 73, 101)
LGBM_KW = dict(n_estimators=120, max_depth=5, learning_rate=0.07, verbose=-1, n_jobs=16)
FREQS = {"145": 145e6, "435": 435e6, "870": 870e6, "1296": 1296e6}
TARGETS = [f"{kind}_{band}" for band in ("145", "435", "870", "1296") for kind in ("dS21", "dS11")]
N_BOOT = 200
OLD_REPOS = {
    "M17-Project/LinHT-hw",
    "do1xx/sawfilter-mini-open",
    "mangobanaani/cirradio",
    "mlab-modules/RFSWITCH01",
    "uzzambutt/NorthernStudios-Low-Noise-Amplifier",
    "zeroerrata/wideband-lna-433",
    "Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32",
    "WA1CYB/SDR_Gen2",
    "rigplane/rig-iq",
    "meshsat/meshsat-fieldkit",
    "Isno-Open/OpenSuperRF",
    "wa1hco/Synthesizer-VHF",
    "maelh/radio-frequency-prototype-boards",
    "tejeez/rf-frontends",
    "oresat/oresat-c3-rf",
}


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_at(lab: dict, f_hz: float) -> dict | None:
    for st in ((lab.get("local") or {}).get("freq_stages")) or []:
        if st.get("stage") not in (None, "full_path"):
            continue
        if abs(float(st.get("f_Hz") or 0.0) - f_hz) < 1e6:
            return st
    return None


def source_info(sdir: Path) -> dict:
    place = json.loads((sdir / "placement.json").read_text())
    fam = place.get("family") or {}
    repo = fam.get("repo") or "unknown"
    chain = fam.get("chain") or "unknown"
    tag = fam.get("tag") or ""
    topology = (place.get("route_recipe") or {}).get("topology") or fam.get("source_id") or chain
    band = place.get("band") or ""
    if repo == "gen-v2.2" or "__v22_" in sdir.name:
        kind = "gen_v22"
        group = f"gen-v2.2/{topology}"
    elif repo in OLD_REPOS:
        kind = "old"
        group = repo
    else:
        kind = "new_board"
        group = repo
    return {
        "repo": repo,
        "chain": chain,
        "tag": tag,
        "topology": topology,
        "band": band,
        "kind": kind,
        "group": group,
    }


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
        if not lab_p.exists() or not feat_p.exists() or not (sdir / "placement.json").exists():
            continue
        lab = json.loads(lab_p.read_text())
        if (lab.get("label_version") or lab.get("label_source")) != "openems-embed-v2.2":
            continue
        feat = json.loads(feat_p.read_text())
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
                "X": feat_vec(feat),
                "X_fix": fixed_feat_vec(feat, band, ideal),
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
                "X": r["X"],
                "X_fix": r["X_fix"],
                "y": y,
                "present": present,
                "flags": r["flags"],
            }
        )
    return rows, cascade_fail, artefact


def shuffled_group_folds(groups: np.ndarray, n_splits: int, seed: int):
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


def fit_predict(Xtr, ytr, Xte, seed: int):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(random_state=seed, **LGBM_KW)
    model.fit(Xtr, ytr)
    return model.predict(Xte)


def oof(rows: list[dict], target: str, seed: int, xkey: str):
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


def score(y, pred) -> dict:
    err = np.abs(np.asarray(y) - np.asarray(pred))
    std = float(np.std(y, ddof=0))
    mae = float(np.mean(err))
    gate = 0.3 * std
    return {"mae": mae, "std": std, "gate": gate, "n": int(len(y)), "pass_point": bool(mae <= gate)}


def bootstrap_mae(y, pred, groups, n_boot=N_BOOT, seed=7) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    groups = np.asarray(groups)
    boards = np.array(sorted(set(groups.tolist())))
    by = {b: np.where(groups == b)[0] for b in boards}
    rng = np.random.RandomState(seed)
    maes = []
    for _ in range(n_boot):
        draw = rng.choice(boards, size=len(boards), replace=True)
        ix = np.concatenate([by[b] for b in draw])
        maes.append(float(np.mean(np.abs(y[ix] - pred[ix]))))
    a = np.asarray(maes)
    return {
        "n_boot": n_boot,
        "mae_mean": float(np.mean(a)),
        "spread_std": float(np.std(a, ddof=0)),
        "ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
    }


def flat_check(mae_prev: float, mae_now: float, n_prev: int, n_now: int, boot_std: float) -> dict:
    """FLAT if the MAE drop is within the bootstrap spread and under 2% of MAE per +500 samples."""
    drop = mae_prev - mae_now
    per_500 = drop * (500.0 / max(1, n_now - n_prev))
    flat = bool(abs(drop) <= boot_std and abs(per_500) < 0.02 * max(mae_now, 1e-12))
    return {"drop": drop, "drop_per_500": per_500, "bootstrap_std": boot_std, "flat": flat}


def eval_variant(rows: list[dict], xkey: str, tag: str) -> dict:
    out = {}
    for target in TARGETS:
        seed_scores = []
        seed_preds = []
        y_ref = None
        g_ref = None
        for seed in SEEDS:
            y, pred, groups = oof(rows, target, seed, xkey)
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


def make_plot(base: dict, fixed: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = TARGETS
    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - w, [base[t]["mae_mean"] for t in names], w, label="baseline MAE")
    ax.bar(x, [fixed[t]["mae_mean"] for t in names], w, label="fixed MAE")
    ax.bar(x + w, [fixed[t]["gate"] for t in names], w, label="gate")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("dB")
    ax.set_title("Direct-target MAE vs gate, baseline and feature fix")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== ideal S11 ===", flush=True)
    ideal = ideal_s11_table()
    print(json.dumps(ideal), flush=True)
    rows, cascade_fail, artefact = load_rows(ideal)
    print(f"rows={len(rows)} cascade_fail={len(cascade_fail)} s11_gt_1={artefact}", flush=True)
    print("=== baseline ===", flush=True)
    baseline = eval_variant(rows, "X", "base")
    print("=== fixed ===", flush=True)
    fixed = eval_variant(rows, "X_fix", "fix")
    point_fail = [t for t in TARGETS if not fixed[t]["pass_point"]]
    weak = [t for t in TARGETS if fixed[t]["pass_point"] and not fixed[t]["pass_mae_plus_std"]]
    accept = len(point_fail) == 0
    make_plot(baseline, fixed, OUT / "mae_vs_gate.png")
    report = {
        "created": utc(),
        "n_complete_dirs": sum(1 for p in SAMPLES.iterdir() if p.is_dir()),
        "n_rows": len(rows),
        "cascade_fail_ids": cascade_fail,
        "ideal_s11": ideal,
        "seeds": list(SEEDS),
        "fold": "shuffled GroupKFold by board; gen-v2.2 by topology",
        "n_boot": N_BOOT,
        "complex_ds11_excluded": True,
        "s11_gt_1_counts": artefact,
        "baseline": baseline,
        "fixed": fixed,
        "point_fail": point_fail,
        "known_weak_spots": weak,
        "accept_point_gates": accept,
        "feature_keys_base": FEATURE_KEYS,
    }
    (OUT / "gate_check.json").write_text(json.dumps(report, indent=2))
    print("accept", accept, "point_fail", point_fail, "weak", weak, flush=True)
    print("wrote gate_check.json", flush=True)


if __name__ == "__main__":
    main()
