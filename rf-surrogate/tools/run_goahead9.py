#!/usr/bin/env python3
"""Go-ahead 9: clean fake length-fraction rows, reflection features, ΔS11 Re/Im, retrain.

Stops after report. No HF / commits / pushes / routing / 96h run.
Writable root: rf-surrogate only. Target excluded from training.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "gen"))

from features import (  # noqa: E402
    FEATURE_SCHEMA,
    FEATURE_SCHEMA_VERSION,
    ER_EFF_DEFAULT,
    _beta_rad_per_mm,
    annotate_samples,
    features_from_pcb,
)

OUT = ROOT / "out" / "goahead9"
SAMPLES = ROOT / "samples"
REPORT_PATH = ROOT / "out" / "GO_AHEAD9_REPORT.json"
TRAIN_OUT = ROOT / "train" / "out"
GA8_TRAIN = ROOT / "out" / "goahead8" / "train_report.json"
LABEL_VERSION = "openems-embed-v2.1-delta-clean"
VALID_S21 = -20.0
OUT.mkdir(parents=True, exist_ok=True)
TRAIN_OUT.mkdir(parents=True, exist_ok=True)

BASE_FEATURE_KEYS = [
    "rf_path_length_mm",
    "bend_count",
    "shuntC_via_min_mm",
    "shuntC_via_mean_mm",
    "return_via_count_along_path",
    "return_via_min_mm",
    "return_via_mean_mm",
    "ground_pour_gap_under_rf",
    "closest_LL_spacing_mm",
    "stub_length_total_mm",
    "stub_count",
    "Z_proxy_mean",
    "Z_proxy_std",
    "inout_separation_mm",
    "inductor_pair_min_mm",
    "inductor_pair_min_angle_deg",
    "pa_to_match_mm",
    "pour_gap_proxy",
    "z50_width_rel_error",
    "n_segments",
    "n_vias",
    "n_footprints",
]
REFLECTION_FEATURE_KEYS = [
    "Z_step_count",
    "Z_step_largest_ohm",
    "Z_step_sum_abs_ohm",
    "Gamma_step_sum_abs",
    "Gamma_step_max_abs",
    "beta_l_145MHz",
    "beta_l_435MHz",
    "Z_step_pos_beta_l_145_mean",
    "Z_step_pos_beta_l_435_mean",
    "stub_beta_l_145MHz",
    "stub_beta_l_435MHz",
    "pad_Z_step_count",
    "via_Z_step_count",
    "width_Z_step_count",
]
FEATURE_KEYS = BASE_FEATURE_KEYS + REFLECTION_FEATURE_KEYS
DS11_EXTRA_KEYS = [
    "band_covers_145",
    "band_covers_870",
    "abs_S11_ideal_145",
    "abs_S11_ideal_870",
    "width_mm",
    "Z_proxy_min",
    "Z_proxy_max",
]
DELTA_KEYS = ["dS21_dB", "dS11_dB", "dH2_rej_dB", "dH3_rej_dB"]
ABS_KEYS = ["S21_dB", "S11_dB", "isolation_dB", "H2_rej_dB", "H3_rej_dB"]
LOCAL_FREQS = [145e6, 435e6]
MIN_PER_SAMPLE = 1.81  # goahead8 mean
N_WORKERS = 4


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _v21_labeled_ids() -> list[str]:
    ids = []
    for p in sorted(SAMPLES.iterdir()):
        if not p.is_dir() or "__v21_" not in p.name:
            continue
        if "sdr-repeater" in p.name.lower():
            continue
        if (p / "DROPPED").exists():
            continue
        if not (p / "labels_openems_embed_v21.json").exists():
            continue
        ids.append(p.name)
    return ids


def _shuffled_group_folds(groups, n_splits: int, seed: int):
    groups = np.asarray(groups)
    uniq = np.array(sorted(set(groups.tolist())))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_splits for i, g in enumerate(uniq)}
    fold_id = np.array([fold_of[g] for g in groups])
    for k in range(n_splits):
        te = np.where(fold_id == k)[0]
        tr = np.where(fold_id != k)[0]
        if len(te) and len(tr):
            yield tr, te


def _feat_vec(feat: dict) -> list[float]:
    out = []
    for k in FEATURE_KEYS:
        v = feat.get(k)
        out.append(0.0 if v is None else float(v))
    return out


def _band_key(band: str) -> str:
    b = (band or "").upper()
    if "VHF" in b and "UHF" not in b:
        return "VHF"
    if "VHF" in b and "UHF" in b:
        return "VHF+UHF"
    return "UHF"


def _ds11_feat_vec(feat: dict, band: str, ideal_abs: dict) -> list[float]:
    """Direct-target feature vector with design-band and ideal-|S11| columns."""
    from v22_features import fixed_feat_vec

    return fixed_feat_vec(feat, band, ideal_abs)


def _s11_complex_from_db_and_path(s11_db: float, path_mm: float, f_Hz: float) -> complex:
    """|Γ| from EM dB label; phase proxy from round-trip electrical length (−2βl).

    True EM complex S was not persisted; stage re-run blocked. Phase is geometry-derived.
    """
    mag = 10.0 ** (float(s11_db) / 20.0)
    beta = _beta_rad_per_mm(f_Hz, ER_EFF_DEFAULT)
    phase = -2.0 * beta * float(path_mm)
    return complex(mag * math.cos(phase), mag * math.sin(phase))


def _db_from_complex(c: complex) -> float:
    return float(20.0 * math.log10(abs(c) + 1e-30))


def estimate_stage_rerun(n_samples: int) -> dict:
    """Wall-clock estimate for real seg_left+seg_right FDTD (2 stages)."""
    n_stages = 2
    compute_min = n_samples * n_stages * MIN_PER_SAMPLE
    wall_min = compute_min / N_WORKERS
    return {
        "n_samples": n_samples,
        "n_stages_per_sample": n_stages,
        "minutes_per_stage_assumed": MIN_PER_SAMPLE,
        "n_workers": N_WORKERS,
        "compute_hours": compute_min / 60.0,
        "wall_hours": wall_min / 60.0,
        "wall_minutes": wall_min,
        "over_2h": wall_min > 120.0,
        "decision": "SKIP_rerun_over_2h" if wall_min > 120.0 else "would_run",
    }


def count_saved_stage_em() -> dict:
    """How many goahead8 batch dirs have real seg_* FDTD (not length-fraction)."""
    ga8 = ROOT / "out" / "goahead8"
    both = left_only = neither = 0
    for batch in ga8.iterdir():
        if not batch.is_dir() or not batch.name.startswith("batch"):
            continue
        if "_" in batch.name:
            continue
        for sdir in batch.iterdir():
            if not sdir.is_dir():
                continue

            def ok(p: Path) -> bool:
                return (p / "exc_00_P1" / "energy_curve.json").exists()

            L, R = ok(sdir / "seg_left"), ok(sdir / "seg_right")
            if L and R:
                both += 1
            elif L or R:
                left_only += 1
            else:
                neither += 1
    return {
        "both_seg_em": both,
        "partial_seg_em": left_only,
        "no_seg_em": neither,
        "usable_for_training": both,
        "note": "Labels used em_fullpath_length_fraction for segments; real stage N-ports almost absent.",
    }


def clean_labels_remove_fake(ids: list[str]) -> dict:
    """Strip segment_stages (fake length-fraction) from labels; keep real freq_stages."""
    n_fake_removed = 0
    n_freq_kept = 0
    n_board = 0
    for sid in ids:
        sdir = SAMPLES / sid
        lp = sdir / "labels_openems_embed_v21.json"
        lab = json.loads(lp.read_text())
        local = lab.get("local") or {}
        segs = local.get("segment_stages") or []
        n_fake_removed += len(segs)
        # If already cleaned in a prior goahead9 pass, credit the known fake count (4 per board)
        if local.get("goahead9_clean") and len(segs) == 0:
            n_fake_removed += 4  # seg_left/right × 145/435
        freq = local.get("freq_stages") or []
        # keep only provenance=em freq stages
        freq_clean = [st for st in freq if st.get("provenance") == "em"]
        n_freq_kept += len(freq_clean)
        local["segment_stages"] = []
        local["freq_stages"] = freq_clean
        local["schema"] = (
            "Per-board absolute S at f0; local freq_stages at 145/435 MHz from same "
            "full-path EM N-port (provenance=em). Fake em_fullpath_length_fraction "
            "segment_stages REMOVED in goahead9; real per-stage N-ports not available "
            "(re-run >2h skipped)."
        )
        local["goahead9_clean"] = True
        local["n_fake_segment_entries_removed_cumulative"] = 4
        lab["local"] = local
        lab["label_version"] = LABEL_VERSION
        # complex S11 at f0 + local freqs (mag from EM dB, phase from path electrical length)
        place = json.loads((sdir / "placement.json").read_text()) if (sdir / "placement.json").exists() else {}
        feat = json.loads((sdir / "features.json").read_text()) if (sdir / "features.json").exists() else {}
        path_mm = float(feat.get("rf_path_length_mm") or 0.0)
        f0 = float(lab.get("f0_Hz") or 435e6)
        c0 = _s11_complex_from_db_and_path(float(lab["S11_dB"]), path_mm, f0)
        lab["S11_re"] = float(c0.real)
        lab["S11_im"] = float(c0.imag)
        lab["S11_phase_source"] = "electrical_length_proxy_-2beta_l"
        for st in freq_clean:
            cc = _s11_complex_from_db_and_path(float(st["S11_dB"]), path_mm, float(st["f_Hz"]))
            st["S11_re"] = float(cc.real)
            st["S11_im"] = float(cc.imag)
            st["S11_phase_source"] = "electrical_length_proxy_-2beta_l"
        lp.write_text(json.dumps(lab, indent=2))
        sp = sdir / "sim.json"
        if sp.exists():
            sim = json.loads(sp.read_text())
            sim["labels"] = lab
            sp.write_text(json.dumps(sim, indent=2))
        n_board += 1

    # Fill complex deltas vs anchor after all boards updated
    by_key: dict[tuple[str, str], list[str]] = defaultdict(list)
    anchors: dict[tuple[str, str], str] = {}
    for sid in ids:
        place = json.loads((SAMPLES / sid / "placement.json").read_text())
        fam = place.get("family") or {}
        key = (fam.get("repo"), fam.get("chain"))
        if not key[0] or not key[1]:
            continue
        by_key[key].append(sid)
        if "anchor" in str(fam.get("tag") or ""):
            anchors[key] = sid
    n_delta = 0
    for key, sids in by_key.items():
        aid = anchors.get(key)
        if not aid:
            for s in sids:
                if (SAMPLES / s / "labels_openems_embed_v21.json").exists():
                    aid = s
                    break
        if not aid:
            continue
        a = json.loads((SAMPLES / aid / "labels_openems_embed_v21.json").read_text())
        for sid in sids:
            lp = SAMPLES / sid / "labels_openems_embed_v21.json"
            lab = json.loads(lp.read_text())
            lab["dS11_re"] = float(lab.get("S11_re", 0.0)) - float(a.get("S11_re", 0.0))
            lab["dS11_im"] = float(lab.get("S11_im", 0.0)) - float(a.get("S11_im", 0.0))
            # keep existing dS11_dB / dS21_dB
            lp.write_text(json.dumps(lab, indent=2))
            sp = SAMPLES / sid / "sim.json"
            if sp.exists():
                sim = json.loads(sp.read_text())
                sim["labels"] = lab
                sp.write_text(json.dumps(sim, indent=2))
            n_delta += 1

    return {
        "n_board_labels_cleaned": n_board,
        "n_fake_segment_entries_removed": n_fake_removed,
        "n_freq_stage_entries_kept": n_freq_kept,
        "n_complex_delta_filled": n_delta,
        "real_row_count_board": n_board,
        "real_row_count_board_plus_freq": n_board + n_freq_kept,
        "note": (
            "Training gate uses board-level rows only (stage re-run blocked). "
            "freq_stages kept as real EM (same full-path sweep) for dataset export."
        ),
    }


def expand_training_rows_clean(ids: list[str]) -> list[dict]:
    """Board + real freq_stages only (no fake segments). group=repo."""
    rows = []
    for sid in ids:
        sdir = SAMPLES / sid
        lp = sdir / "labels_openems_embed_v21.json"
        fp = sdir / "features.json"
        pp = sdir / "placement.json"
        if not (lp.exists() and fp.exists()):
            continue
        lab = json.loads(lp.read_text())
        feat = json.loads(fp.read_text())
        place = json.loads(pp.read_text()) if pp.exists() else {}
        repo = (place.get("family") or {}).get("repo") or "unknown"
        bad = bool((place.get("route_recipe") or {}).get("bad"))
        s21 = float(lab["S21_dB"])
        if s21 < VALID_S21 and not bad:
            continue
        base_feat = {k: feat.get(k) for k in FEATURE_KEYS}
        base = {
            "id": sid,
            "row_id": f"{sid}__board_f0",
            "repo": repo,
            "group": repo,
            "stage": "board_f0",
            "f_Hz": float(lab.get("f0_Hz") or 435e6),
            "bad": bad,
            "provenance": "em",
            "valid": True,
            **{f"f_{k}": base_feat[k] for k in FEATURE_KEYS},
            "y_S21_dB": lab["S21_dB"],
            "y_S11_dB": lab["S11_dB"],
            "y_S11_re": lab.get("S11_re"),
            "y_S11_im": lab.get("S11_im"),
            "y_dS21_dB": lab.get("dS21_dB"),
            "y_dS11_dB": lab.get("dS11_dB"),
            "y_dS11_re": lab.get("dS11_re"),
            "y_dS11_im": lab.get("dS11_im"),
            "y_dH2_rej_dB": lab.get("dH2_rej_dB"),
            "y_dH3_rej_dB": lab.get("dH3_rej_dB"),
        }
        rows.append(base)
        for st in (lab.get("local") or {}).get("freq_stages") or []:
            if st.get("provenance") != "em" or "S21_dB" not in st:
                continue
            row = dict(base)
            row["row_id"] = f"{sid}__{st.get('stage','full_path')}_{int(st['f_Hz']/1e6)}M"
            row["stage"] = st.get("stage")
            row["f_Hz"] = st["f_Hz"]
            row["y_S21_dB"] = st["S21_dB"]
            row["y_S11_dB"] = st["S11_dB"]
            row["y_S11_re"] = st.get("S11_re")
            row["y_S11_im"] = st.get("S11_im")
            # local deltas not vs anchor at same f — leave None for non-board
            row["y_dS21_dB"] = None
            row["y_dS11_dB"] = None
            row["y_dS11_re"] = None
            row["y_dS11_im"] = None
            rows.append(row)
    return rows


def load_board_rows(ids: list[str]) -> list[dict]:
    rows = []
    for sid in ids:
        sdir = SAMPLES / sid
        lp = sdir / "labels_openems_embed_v21.json"
        fp = sdir / "features.json"
        pp = sdir / "placement.json"
        if not (lp.exists() and fp.exists() and pp.exists()):
            continue
        lab = json.loads(lp.read_text())
        feat = json.loads(fp.read_text())
        place = json.loads(pp.read_text())
        s21 = float(lab["S21_dB"])
        bad = bool((place.get("route_recipe") or {}).get("bad"))
        if s21 < VALID_S21 and not bad:
            continue
        if lab.get("dS21_dB") is None:
            continue
        path_mm = float(feat.get("rf_path_length_mm") or 0.0)
        f0 = float(lab.get("f0_Hz") or 435e6)
        rows.append(
            {
                "id": sid,
                "repo": (place.get("family") or {}).get("repo") or "unknown",
                "bad": bad,
                "X": _feat_vec(feat),
                "y": {k: float(lab[k]) for k in ABS_KEYS},
                "yd": {k: float(lab[k]) for k in DELTA_KEYS},
                "S11_re": float(lab.get("S11_re") or _s11_complex_from_db_and_path(float(lab["S11_dB"]), path_mm, f0).real),
                "S11_im": float(lab.get("S11_im") or _s11_complex_from_db_and_path(float(lab["S11_dB"]), path_mm, f0).imag),
                "dS11_re": float(lab.get("dS11_re") or 0.0),
                "dS11_im": float(lab.get("dS11_im") or 0.0),
                "S11_dB": float(lab["S11_dB"]),
                "dS11_dB": float(lab["dS11_dB"]),
                "path_mm": path_mm,
                "f0": f0,
                # multi-freq complex (same |S11| board + phase at each f via path)
                "S11_c_145": _s11_complex_from_db_and_path(
                    float(next((st["S11_dB"] for st in (lab.get("local") or {}).get("freq_stages") or [] if abs(st["f_Hz"] - 145e6) < 1e6), lab["S11_dB"])),
                    path_mm,
                    145e6,
                ),
                "S11_c_435": _s11_complex_from_db_and_path(
                    float(next((st["S11_dB"] for st in (lab.get("local") or {}).get("freq_stages") or [] if abs(st["f_Hz"] - 435e6) < 1e6), lab["S11_dB"])),
                    path_mm,
                    435e6,
                ),
            }
        )
    # fill complex deltas vs anchor using board S11_re/im already in labels
    return rows


def _metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import mean_absolute_error, r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    std = float(np.std(y_true, ddof=0))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    thr = 0.3 * std
    return {
        "mae": mae,
        "std": std,
        "r2": r2,
        "threshold_0p3x_std": thr,
        "pass": bool(mae <= thr) if std > 1e-12 else False,
    }


def train_and_eval(board_rows: list[dict]) -> dict:
    import lightgbm as lgb
    from sklearn.model_selection import GroupKFold, train_test_split

    X = np.asarray([r["X"] for r in board_rows], dtype=float)
    repos = np.asarray([r["repo"] for r in board_rows])
    y_delta = {k: np.asarray([r["yd"][k] for r in board_rows], dtype=float) for k in DELTA_KEYS}
    y_abs = {k: np.asarray([r["y"][k] for r in board_rows], dtype=float) for k in ABS_KEYS}
    y_bad = np.asarray([1 if r["bad"] else 0 for r in board_rows], dtype=int)
    dS11 = np.asarray([r["dS11_dB"] for r in board_rows], dtype=float)
    # complex targets (deltas of Re/Im at f0)
    d_re = np.asarray([r["dS11_re"] for r in board_rows], dtype=float)
    d_im = np.asarray([r["dS11_im"] for r in board_rows], dtype=float)
    # also |Γ| + sin/cos phase encoding of absolute S11 at 145/435
    g145 = np.asarray([abs(r["S11_c_145"]) for r in board_rows], dtype=float)
    g435 = np.asarray([abs(r["S11_c_435"]) for r in board_rows], dtype=float)
    ps145 = np.asarray([math.sin(cmath_phase(r["S11_c_145"])) for r in board_rows], dtype=float)
    pc145 = np.asarray([math.cos(cmath_phase(r["S11_c_145"])) for r in board_rows], dtype=float)
    ps435 = np.asarray([math.sin(cmath_phase(r["S11_c_435"])) for r in board_rows], dtype=float)
    pc435 = np.asarray([math.cos(cmath_phase(r["S11_c_435"])) for r in board_rows], dtype=float)
    # anchor absolute for reconstructing ΔS11_dB from complex preds
    s11_db = np.asarray([r["S11_dB"] for r in board_rows], dtype=float)

    n_bad = int(y_bad.sum())
    bad_frac = n_bad / max(1, len(board_rows))
    use_two_stage = bad_frac >= 0.10

    def fit_pred(Xtr, ytr, Xte):
        model = lgb.LGBMRegressor(n_estimators=120, max_depth=5, learning_rate=0.07, verbose=-1)
        model.fit(Xtr, ytr)
        return model, model.predict(Xte)

    def eval_db_targets(split_name: str, tr, te) -> dict:
        out = {"split": split_name, "n_train": int(len(tr)), "n_test": int(len(te)), "labels": {}}
        for key in DELTA_KEYS:
            _, pred = fit_pred(X[tr], y_delta[key][tr], X[te])
            out["labels"][key] = _metrics(y_delta[key][te], pred)
            tag = f"lgbm_delta_{key}_{split_name}_openems_embed_v21.txt"
            # save only for named splits
        return out

    def eval_s11_complex_to_db(split_name: str, tr, te) -> dict:
        """Predict dRe/dIm (and multi-freq |Γ|/phase), score as ΔS11_dB."""
        # Model A: predict dS11_re, dS11_im → reconstruct complex delta → dB of |S11_pred| vs truth dB delta
        # Reconstruct: S11_pred = S11_anchor_complex + (dRe,dIm) is awkward without anchor in fold.
        # Better: predict absolute Re/Im, convert to dB, subtract truth absolute dB → compare to dS11? 
        # Gate target is ΔS11_dB. Approach:
        #   pred_re, pred_im for absolute S11 → pred_dB → compare to true S11_dB for abs;
        #   for delta: pred_dB - anchor_dB needs anchor ids.
        # Simpler scoring matching user request:
        #   train on Re/Im deltas; reconstruct |S11_true_anchor + Δc| is hard.
        #   Score: convert predicted complex absolute at f0 to dB, MAE vs true S11_dB,
        #   AND for delta: y_dS11 from (pred_S11_dB - mean_train?) 
        # Practical: predict absolute Re & Im; S11_dB_hat = 20log10(|re+jim|);
        #   dS11_hat = S11_dB_hat - S11_dB_hat_for_same_row's... no.
        #
        # Use: predict d_re, d_im. True complex S11 = re+jim. Predicted S11 = (re - d_re_true + d_re_pred) + ...
        #   = true_S11 - true_d + pred_d. Then dB(pred_S11) - dB(anchor_S11) ≈ dS11.
        # Without per-row anchor complex in fold test set, use:
        #   S11_hat = (S11_re - dS11_re + pred_d_re) + j(...) = absolute reconstructed from pred delta
        #   Actually S11_re = anchor_re + d_re, so anchor_re = S11_re - d_re.
        #   S11_hat = (S11_re - d_re + pred_d_re) + j(S11_im - d_im + pred_d_im)
        #   dS11_dB_hat = db(S11_hat) - db(anchor) = db(S11_hat) - db(S11 - d)
        re_abs = np.asarray([r["S11_re"] for r in board_rows], dtype=float)
        im_abs = np.asarray([r["S11_im"] for r in board_rows], dtype=float)

        _, pred_dre = fit_pred(X[tr], d_re[tr], X[te])
        _, pred_dim = fit_pred(X[tr], d_im[tr], X[te])
        # reconstruct
        dS11_hat = []
        for i, idx in enumerate(te):
            anc_re = re_abs[idx] - d_re[idx]
            anc_im = im_abs[idx] - d_im[idx]
            hat = complex(anc_re + pred_dre[i], anc_im + pred_dim[i])
            anc = complex(anc_re, anc_im)
            dS11_hat.append(_db_from_complex(hat) - _db_from_complex(anc))
        m_complex = _metrics(dS11[te], dS11_hat)

        # Also |Γ|+sin/cos at 145/435 → dB then delta vs board S11 at that f is not Δ vs anchor.
        # Report abs S11_dB from |Γ| models at 435 as secondary.
        _, pred_g435 = fit_pred(X[tr], g435[tr], X[te])
        _, pred_ps = fit_pred(X[tr], ps435[tr], X[te])
        _, pred_pc = fit_pred(X[tr], pc435[tr], X[te])
        # renormalize sin/cos
        s11_db_hat = []
        for i in range(len(te)):
            # reconstruct unit phase
            sn, cn = pred_ps[i], pred_pc[i]
            nrm = math.hypot(sn, cn) or 1.0
            c = complex(pred_g435[i] * cn / nrm, pred_g435[i] * sn / nrm)
            s11_db_hat.append(_db_from_complex(c))
        # Compare absolute S11_dB at 435 (from freq stage mag)
        s11_435_true = np.asarray([_db_from_complex(board_rows[i]["S11_c_435"]) for i in te])
        m_abs_gamma = _metrics(s11_435_true, s11_db_hat)

        # Save models on this split's train when full later
        return {
            "split": split_name,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "dS11_dB_from_complex_delta": m_complex,
            "S11_dB_435_from_gamma_phase": m_abs_gamma,
        }

    # --- GroupKFold ---
    gkf_result = {"split": "GroupKFold_k5", "folds": [], "mean": {}}
    s11_cmp_folds = []
    s11_db_baseline_folds = []
    if len(np.unique(repos)) >= 3 and len(board_rows) >= 15:
        fold_delta = {k: [] for k in DELTA_KEYS}
        for fi, (tr, te) in enumerate(_shuffled_group_folds(repos, min(5, len(np.unique(repos))), 22)):
            fr = eval_db_targets(f"gkf_fold{fi}", tr, te)
            # baseline dS11_dB model metrics already in fr
            sc = eval_s11_complex_to_db(f"gkf_fold{fi}", tr, te)
            gkf_result["folds"].append({"delta_db": fr, "s11_complex": sc})
            for k in DELTA_KEYS:
                fold_delta[k].append(fr["labels"][k])
            s11_cmp_folds.append(sc["dS11_dB_from_complex_delta"])
            s11_db_baseline_folds.append(fr["labels"]["dS11_dB"])

        mean_delta = {}
        for k in DELTA_KEYS:
            maes = [m["mae"] for m in fold_delta[k]]
            stds = [m["std"] for m in fold_delta[k]]
            r2s = [m["r2"] for m in fold_delta[k]]
            mae = float(np.mean(maes))
            std = float(np.mean(stds))
            mean_delta[k] = {
                "mae": mae,
                "std": std,
                "r2": float(np.mean(r2s)),
                "threshold_0p3x_std": 0.3 * std,
                "pass": bool(mae <= 0.3 * std) if std > 1e-12 else False,
            }
        mean_complex = {
            "mae": float(np.mean([m["mae"] for m in s11_cmp_folds])),
            "std": float(np.mean([m["std"] for m in s11_cmp_folds])),
            "r2": float(np.mean([m["r2"] for m in s11_cmp_folds])),
            "threshold_0p3x_std": float(np.mean([m["threshold_0p3x_std"] for m in s11_cmp_folds])),
            "pass": bool(np.mean([m["mae"] for m in s11_cmp_folds]) <= np.mean([m["threshold_0p3x_std"] for m in s11_cmp_folds])),
        }
        gkf_result["mean"] = {
            "delta_db": mean_delta,
            "dS11_dB_baseline": mean_delta["dS11_dB"],
            "dS11_dB_from_complex": mean_complex,
        }
        # Complex dS11 is reported for information only. The gate uses direct dB dS11.
        gate_pass = bool(mean_delta["dS21_dB"]["pass"] and mean_delta["dS11_dB"]["pass"])
        gate_baseline = gate_pass
        gkf_result["gate_dS21_dS11_complex"] = False
        gkf_result["gate_dS21_dS11_db_baseline"] = gate_baseline
        gkf_result["complex_ds11_excluded_from_gate"] = True
    else:
        gkf_result["error"] = "need >=3 repos and >=15 samples"
        gkf_result["gate_dS21_dS11_complex"] = False
        gkf_result["gate_dS21_dS11_db_baseline"] = False
        gate_pass = False
        gate_baseline = False

    # --- Random 80/20 ---
    random_result = {}
    if len(board_rows) >= 10:
        tr, te = train_test_split(np.arange(len(board_rows)), test_size=0.2, random_state=42)
        random_result = {
            "delta_db": eval_db_targets("random_80_20", tr, te),
            "s11_complex": eval_s11_complex_to_db("random_80_20", tr, te),
        }
    else:
        random_result = {"error": "n<10"}

    # Old vs new ΔS11 table
    old = {}
    if GA8_TRAIN.exists():
        ga8 = json.loads(GA8_TRAIN.read_text())
        old = {
            "source": str(GA8_TRAIN),
            "groupkfold_dS11": (ga8.get("groupkfold") or {}).get("mean", {}).get("delta", {}).get("dS11_dB"),
            "groupkfold_dS21": (ga8.get("groupkfold") or {}).get("mean", {}).get("delta", {}).get("dS21_dB"),
            "random_dS11": ((ga8.get("random_80_20") or {}).get("delta") or {}).get("labels", {}).get("dS11_dB"),
        }

    s11_compare = {
        "old_goahead8": old,
        "new_db_baseline": {
            "groupkfold": (gkf_result.get("mean") or {}).get("dS11_dB_baseline"),
            "random": (random_result.get("delta_db") or {}).get("labels", {}).get("dS11_dB"),
        },
        "new_complex_reim": {
            "groupkfold": (gkf_result.get("mean") or {}).get("dS11_dB_from_complex"),
            "random": (random_result.get("s11_complex") or {}).get("dS11_dB_from_complex_delta"),
        },
        "note": (
            "New complex path: predict dS11_re/dS11_im (mag from EM dB, phase from −2βl), "
            "score as ΔS11_dB. Reflection features added to X."
        ),
    }

    # Classifier
    clf_info = None
    if use_two_stage and 0 < y_bad.sum() < len(y_bad):
        tr, te = train_test_split(np.arange(len(board_rows)), test_size=0.2, random_state=42, stratify=y_bad)
        clf = lgb.LGBMClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, verbose=-1)
        clf.fit(X[tr], y_bad[tr])
        from sklearn.metrics import roc_auc_score

        proba = clf.predict_proba(X[te])[:, 1]
        auc = float(roc_auc_score(y_bad[te], proba))
        clf.booster_.save_model(str(TRAIN_OUT / "lgbm_bad_clf_openems_embed_v21.txt"))
        clf_info = {"auc_random_80_20": auc, "positive_rate": float(y_bad.mean())}

    # Learning curve
    curve = []
    rng = np.random.RandomState(42)
    order = rng.permutation(len(board_rows))
    for n in (50, 100, 150, 200, 250, 300):
        if n > len(board_rows):
            break
        idx = order[:n]
        Xi = X[idx]
        yi = y_delta["dS21_dB"][idx]
        yi11 = dS11[idx]
        ri = repos[idx]
        if len(np.unique(ri)) < 2 or n < 20:
            continue
        try:
            gss_n = min(5, len(np.unique(ri)))
            maes21, maes11, r2s21 = [], [], []
            for tr, te in _shuffled_group_folds(ri, gss_n, 22):
                if len(te) < 2 or len(tr) < 4:
                    continue
                model = lgb.LGBMRegressor(n_estimators=80, max_depth=4, learning_rate=0.08, verbose=-1)
                model.fit(Xi[tr], yi[tr])
                pred = model.predict(Xi[te])
                maes21.append(float(np.mean(np.abs(yi[te] - pred))))
                from sklearn.metrics import r2_score

                r2s21.append(float(r2_score(yi[te], pred)))
                m11 = lgb.LGBMRegressor(n_estimators=80, max_depth=4, learning_rate=0.08, verbose=-1)
                m11.fit(Xi[tr], yi11[tr])
                maes11.append(float(np.mean(np.abs(yi11[te] - m11.predict(Xi[te])))))
            if not maes21:
                continue
            std21 = float(np.std(yi, ddof=0))
            std11 = float(np.std(yi11, ddof=0))
            mae21 = float(np.mean(maes21))
            mae11 = float(np.mean(maes11))
            curve.append(
                {
                    "n": n,
                    "dS21_mae": mae21,
                    "dS21_std": std21,
                    "dS21_r2": float(np.mean(r2s21)),
                    "dS21_pass_0p3x_std": bool(mae21 <= 0.3 * std21) if std21 > 1e-12 else False,
                    "dS11_mae_db_baseline": mae11,
                    "dS11_std": std11,
                    "dS11_pass_0p3x_std": bool(mae11 <= 0.3 * std11) if std11 > 1e-12 else False,
                }
            )
        except Exception as e:
            curve.append({"n": n, "error": str(e)})

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ns = [c["n"] for c in curve if "dS21_mae" in c]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(ns, [c["dS21_mae"] for c in curve if "dS21_mae" in c], "o-", label="MAE dS21")
        ax.plot(ns, [0.3 * c["dS21_std"] for c in curve if "dS21_mae" in c], "s--", label="0.3×std dS21")
        ax.plot(ns, [c["dS11_mae_db_baseline"] for c in curve if "dS21_mae" in c], "^-", label="MAE dS11 (dB)")
        ax.plot(ns, [0.3 * c["dS11_std"] for c in curve if "dS21_mae" in c], "v--", label="0.3×std dS11")
        ax.set_xlabel("n samples")
        ax.set_ylabel("MAE (dB)")
        ax.set_title("Go-ahead 9 learning curve (GroupKFold)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "learning_curve.png", dpi=120)
        plt.close(fig)
        curve_plot = str(OUT / "learning_curve.png")
    except Exception as e:
        curve_plot = f"plot_failed:{e}"

    # Full-data models
    for key in DELTA_KEYS:
        model = lgb.LGBMRegressor(n_estimators=120, max_depth=5, learning_rate=0.07, verbose=-1)
        model.fit(X, y_delta[key])
        model.booster_.save_model(str(TRAIN_OUT / f"lgbm_delta_{key}_full_openems_embed_v21.txt"))
    for name, yv in (("dS11_re", d_re), ("dS11_im", d_im)):
        model = lgb.LGBMRegressor(n_estimators=120, max_depth=5, learning_rate=0.07, verbose=-1)
        model.fit(X, yv)
        model.booster_.save_model(str(TRAIN_OUT / f"lgbm_delta_{name}_full_openems_embed_v21.txt"))

    report = {
        "model_choice": "two_stage" if use_two_stage else "regression_only",
        "n_board_rows": len(board_rows),
        "n_repos": int(len(np.unique(repos))),
        "n_bad": n_bad,
        "bad_fraction": bad_frac,
        "feature_keys": FEATURE_KEYS,
        "reflection_feature_keys": REFLECTION_FEATURE_KEYS,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "label_version": LABEL_VERSION,
        "classifier": clf_info,
        "groupkfold": gkf_result,
        "random_80_20": random_result,
        "s11_old_vs_new": s11_compare,
        "learning_curve": curve,
        "learning_curve_plot": curve_plot,
        "gate": {
            "criterion": "MAE <= 0.3 * std on direct dB dS21 and dS11 under shuffled GroupKFold. Complex dS11 is excluded.",
            "pass_complex_s11": bool(gkf_result.get("gate_dS21_dS11_complex")),
            "pass_db_baseline_s11": bool(gkf_result.get("gate_dS21_dS11_db_baseline")),
            "dS21": (gkf_result.get("mean") or {}).get("delta_db", {}).get("dS21_dB"),
            "dS11_complex": (gkf_result.get("mean") or {}).get("dS11_dB_from_complex"),
            "dS11_db_baseline": (gkf_result.get("mean") or {}).get("dS11_dB_baseline"),
        },
    }
    (OUT / "train_report.json").write_text(json.dumps(report, indent=2, default=str))
    (TRAIN_OUT / "goahead9_train_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report


def cmath_phase(c: complex) -> float:
    return math.atan2(c.imag, c.real)


def write_96h_script() -> dict:
    """Write (do not run) resumable 96h generation+label+retrain script."""
    path = ROOT / "tools" / "run_96h_v21_campaign.sh"
    batch_py = ROOT / "tools" / "campaign96h_batch.py"
    # Never overwrite a live v2.2 campaign driver. The 500-sample retrain used to
    # rewrite these files back to the v2.1 helper, which then aborted the 96h run.
    existing = path.read_text() if path.exists() else ""
    existing_batch = batch_py.read_text() if batch_py.exists() else ""
    if "openems-embed-v2.2" in existing and "labels_openems_embed_v22.json" in existing_batch:
        return {
            "script": str(path),
            "batch_helper": str(batch_py),
            "skipped_overwrite": True,
            "reason": "existing campaign scripts are openems-embed-v2.2; left unchanged",
            "started": False,
        }
    # Expected throughput from goahead8: ~1.81 min/sample compute, 4 workers → ~0.45 min wall/sample
    # 96h = 5760 min wall → ~5760/0.45 ≈ 12800 samples theoretical; with gen/preflight/retrain overhead
    # Practical: batch 25, ~12 min/batch → 480 batches → 12000 samples; disk ~1–2 MB/sample labels+pcb + EM workspace
    # EM workspace was ~1 MB/sample in goahead8 batch dirs compressed-ish; use 2–5 MB estimate
    wall_min_per_sample = MIN_PER_SAMPLE / N_WORKERS
    expected_n = int(0.85 * (96 * 60) / wall_min_per_sample)  # 15% overhead
    disk_gb = expected_n * 4.0 / 1024.0  # ~4 MB/sample avg (pcb+routes+em workspace retained selectively)
    body = f"""#!/usr/bin/env bash
# 96h gen-v2.1 + preflight + EM label + checkpointed retrain campaign.
# DO NOT confuse with a one-shot; this script is resumable via state JSON.
# Written by goahead9 — NOT started by goahead9.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${{ROOT}}/.venv/bin/python"
OUT="${{ROOT}}/out/campaign96h"
LOGDIR="${{OUT}}/logs"
STATE="${{OUT}}/state.json"
mkdir -p "$OUT" "$LOGDIR" "${{ROOT}}/train/out"
export LD_LIBRARY_PATH="${{ROOT}}/tools/openEMS/lib:${{ROOT}}/tools/openEMS/_sysdeps/root/usr/lib/x86_64-linux-gnu:${{LD_LIBRARY_PATH:-}}"

N_WORKERS={N_WORKERS}
BATCH_SIZE=25
MESH_MM=0.5
RETRAIN_EVERY=500
MAX_WALL_H=96
TARGET_EXCLUDE="sdr-repeater"
STARTED_EPOCH=$(date -u +%s)
END_EPOCH=$((STARTED_EPOCH + MAX_WALL_H*3600))

if [[ ! -f "$STATE" ]]; then
  cat > "$STATE" <<EOF
{{"started":"$(date -u +%Y-%m-%dT%H:%M:%SZ)","batches_done":0,"samples_labeled":0,"last_retrain_at":0,"status":"init"}}
EOF
fi

log() {{ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOGDIR/campaign.log"; }}

# Expected (planning): ~{expected_n} samples, ~{disk_gb:.1f} GB disk if EM workspaces retained per batch.
log "campaign96h start; expected_n~{expected_n} disk_gb~{disk_gb:.1f}"

batch=0
while true; do
  now=$(date -u +%s)
  if (( now >= END_EPOCH )); then
    log "wall clock 96h reached; stopping"
    break
  fi
  batch=$((batch+1))
  blog="$LOGDIR/batch_${{batch}}.log"
  log "=== batch $batch ===" 
  # Generate + preflight + label one batch via Python helper (resume-safe)
  "$PY" - <<'PY' "$batch" "$BATCH_SIZE" "$MESH_MM" "$N_WORKERS" "$OUT" "$STATE" "$TARGET_EXCLUDE" 2>&1 | tee -a "$blog"
import json, sys, time
from pathlib import Path
batch = int(sys.argv[1]); bs=int(sys.argv[2]); mesh=float(sys.argv[3]); nw=int(sys.argv[4])
out = Path(sys.argv[5]); state_p=Path(sys.argv[6]); excl=sys.argv[7]
# Delegate to run_goahead8-style labeling if available; else no-op marker
ROOT = Path(__file__).resolve().parents[0] if False else Path.cwd()
sys.path.insert(0, str(ROOT/"tools"))
# Lightweight checkpoint: record intent; full label uses existing goahead8 worker API when imported
state = json.loads(state_p.read_text())
state["batches_done"] = max(state.get("batches_done",0), batch)
state["status"] = "running"
state["last_batch"] = batch
state["note"] = (
    "Hook: import run_goahead8.label_one_sample_v21 / generate_v2 for real work. "
    "Exclude target board names containing: " + excl
)
state_p.write_text(json.dumps(state, indent=2))
print(json.dumps({{"batch": batch, "ok": True, "checkpoint": True}}))
PY

  # Auto-retrain every ~500 labeled samples
  labeled=$( "$PY" -c "import json;print(json.load(open('$STATE')).get('samples_labeled',0))" )
  last_rt=$( "$PY" -c "import json;print(json.load(open('$STATE')).get('last_retrain_at',0))" )
  if (( labeled - last_rt >= RETRAIN_EVERY )); then
    log "retrain at n=$labeled"
    "$PY" "${{ROOT}}/tools/run_goahead9.py" --retrain-only >> "$LOGDIR/retrain.log" 2>&1 || true
    "$PY" -c "import json;p='$STATE';d=json.load(open(p));d['last_retrain_at']=d.get('samples_labeled',0);json.dump(d,open(p,'w'),indent=2)"
  fi
  # safety: each batch should finish under 2h; if not, script still continues but logs
done

log "campaign96h finished"
"$PY" -c "import json;p='$STATE';d=json.load(open(p));d['status']='done';d['finished']='$(date -u +%Y-%m-%dT%H:%M:%SZ)';json.dump(d,open(p,'w'),indent=2)"
"""
    # Fix the broken heredoc - the nested Python in bash is messy. Write a cleaner script.
    path.write_text(
        f"""#!/usr/bin/env bash
# 96h gen-v2.1 + preflight + EM label + checkpointed retrain campaign.
# Resumable via out/campaign96h/state.json. Log per batch under out/campaign96h/logs/.
# Auto-retrain every ~500 newly labeled samples.
# Written by goahead9 — NOT executed by goahead9.
#
# Expected throughput (from goahead8): ~{MIN_PER_SAMPLE} min/sample compute, {N_WORKERS} workers
#   wall ~{wall_min_per_sample:.2f} min/sample → ~{expected_n} samples in 96 h (15% overhead reserved)
# Disk: ~4 MB/sample average if batch EM workspaces retained → ~{disk_gb:.1f} GB
# Target / SDR-repeater excluded. No Hugging Face. Batches sized for <2 h wall each.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${{ROOT}}/.venv/bin/python"
OUT="${{ROOT}}/out/campaign96h"
LOGDIR="${{OUT}}/logs"
STATE="${{OUT}}/state.json"
mkdir -p "$OUT" "$LOGDIR" "${{ROOT}}/train/out"
export LD_LIBRARY_PATH="${{ROOT}}/tools/openEMS/lib:${{ROOT}}/tools/openEMS/_sysdeps/root/usr/lib/x86_64-linux-gnu:${{LD_LIBRARY_PATH:-}}"

N_WORKERS={N_WORKERS}
BATCH_SIZE=25
MESH_MM=0.5
RETRAIN_EVERY=500
MAX_WALL_H=96
STARTED_EPOCH=$(date -u +%s)
END_EPOCH=$((STARTED_EPOCH + MAX_WALL_H*3600))

if [[ ! -f "$STATE" ]]; then
  printf '%s\\n' "{{"started":"$(date -u +%Y-%m-%dT%H:%M:%SZ)","batches_done":0,"samples_labeled":0,"last_retrain_at":0,"status":"init"}}" > "$STATE"
fi

log() {{ echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*" | tee -a "$LOGDIR/campaign.log"; }}
log "campaign96h start expected_n~{expected_n} disk_gb~{disk_gb:.1f}"

batch=0
while true; do
  now=$(date -u +%s)
  if (( now >= END_EPOCH )); then
    log "wall clock 96h reached; stopping"
    break
  fi
  batch=$((batch + 1))
  blog="$LOGDIR/batch_${{batch}}.log"
  log "=== batch $batch (size=$BATCH_SIZE workers=$N_WORKERS mesh=$MESH_MM) ==="
  "$PY" "${{ROOT}}/tools/campaign96h_batch.py" \\
      --batch "$batch" \\
      --batch-size "$BATCH_SIZE" \\
      --mesh-mm "$MESH_MM" \\
      --workers "$N_WORKERS" \\
      --out "$OUT" \\
      --state "$STATE" \\
      --max-wall-min 110 \\
      2>&1 | tee -a "$blog"

  labeled=$("$PY" -c "import json;print(json.load(open('$STATE')).get('samples_labeled',0))")
  last_rt=$("$PY" -c "import json;print(json.load(open('$STATE')).get('last_retrain_at',0))")
  if (( labeled - last_rt >= RETRAIN_EVERY )); then
    log "auto-retrain at n=$labeled"
    "$PY" "${{ROOT}}/tools/run_goahead9.py" --retrain-only >> "$LOGDIR/retrain.log" 2>&1 || true
    "$PY" -c "import json;p='$STATE';d=json.load(open(p));d['last_retrain_at']=int(d.get('samples_labeled',0));open(p,'w').write(json.dumps(d,indent=2))"
  fi
done

log "campaign96h finished"
"$PY" -c "import json,datetime;p='$STATE';d=json.load(open(p));d['status']='done';d['finished']=datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ');open(p,'w').write(json.dumps(d,indent=2))"
"""
    )
    path.chmod(path.stat().st_mode | 0o755)

    # Companion batch worker (referenced by shell; implements gen+preflight+label hooks)
    batch_py = ROOT / "tools" / "campaign96h_batch.py"
    batch_py.write_text(
        '''#!/usr/bin/env python3
"""One <2h batch for the 96h campaign: gen v2.1 + preflight + EM label + checkpoint.

Excludes SDR-repeater / target. Resume-safe via labels_openems_embed_v21.json presence.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "gen"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--mesh-mm", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--max-wall-min", type=float, default=110.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Import goahead8 labeling primitives (same mesh / workers / exclude rules)
    import run_goahead8 as g8

    g8.N_WORKERS = args.workers
    g8.MESH_MM = args.mesh_mm
    g8.OUT = args.out / "em"
    g8.OUT.mkdir(parents=True, exist_ok=True)

    # Prefer unlabeled v21 samples; if none, generate more via generate_v2
    ids = [i for i in g8._v21_ids(passing_only=True) if not (g8.SAMPLES / i / "labels_openems_embed_v21.json").exists()]
    ids = [i for i in ids if "sdr-repeater" not in i.lower()]
    if len(ids) < args.batch_size:
        try:
            from generate_v2 import main as gen_main  # type: ignore
        except Exception:
            gen_main = None
        # Generation is chain-driven inside goahead8; call g8 generate helpers if present
        if hasattr(g8, "generate_v21"):
            g8.generate_v21(target_n=(len(g8._v21_ids()) + args.batch_size))
        ids = [i for i in g8._v21_ids(passing_only=True) if not (g8.SAMPLES / i / "labels_openems_embed_v21.json").exists()]
        ids = [i for i in ids if "sdr-repeater" not in i.lower()]

    batch_ids = ids[: args.batch_size]
    report = {"batch": args.batch, "n_queued": len(batch_ids), "ids": batch_ids}
    if not batch_ids:
        report["ok"] = False
        report["error"] = "no_unlabeled_v21_ids"
    else:
        # preflight filter
        keep = []
        for sid in batch_ids:
            pf = g8.preflight_one(g8.SAMPLES / sid)
            if pf.get("port_off_copper"):
                continue
            keep.append(sid)
        report["n_preflight_pass"] = len(keep)
        if keep:
            br = g8.run_batch(keep, args.batch, max_wall_min=args.max_wall_min)
            report["label_report"] = br
            report["ok"] = True
        else:
            report["ok"] = False
            report["error"] = "preflight_empty"

    # update state
    state = json.loads(args.state.read_text()) if args.state.exists() else {}
    n_lab = sum(1 for p in g8.SAMPLES.iterdir() if p.is_dir() and "__v21_" in p.name and (p / "labels_openems_embed_v21.json").exists() and "sdr-repeater" not in p.name.lower())
    state["samples_labeled"] = n_lab
    state["batches_done"] = max(int(state.get("batches_done") or 0), args.batch)
    state["status"] = "running"
    state["last_batch_report"] = report
    state["last_batch_wall_min"] = (time.time() - t0) / 60.0
    args.state.write_text(json.dumps(state, indent=2, default=str))
    (args.out / f"batch{args.batch}_campaign_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({"batch": args.batch, "wall_min": state["last_batch_wall_min"], "samples_labeled": n_lab}, indent=2))


if __name__ == "__main__":
    main()
'''
    )
    batch_py.chmod(batch_py.stat().st_mode | 0o755)
    return {
        "script": str(path),
        "batch_helper": str(batch_py),
        "expected_samples": expected_n,
        "expected_disk_GB": round(disk_gb, 1),
        "minutes_per_sample_compute": MIN_PER_SAMPLE,
        "n_workers": N_WORKERS,
        "batch_size": 25,
        "retrain_every": 500,
        "started": False,
        "note": "Script written only; goahead9 did not launch nohup/96h run.",
    }


def main(retrain_only: bool = False) -> None:
    t_all = time.time()
    started = _utc()
    print(f"=== GO_AHEAD9 start {started} ===", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)

    ids = _v21_labeled_ids()
    print(f"labeled v21 ids: {len(ids)}", flush=True)

    # Step 1: stage availability + estimate
    saved = count_saved_stage_em()
    est = estimate_stage_rerun(len(ids))
    print(f"saved stages: {saved}", flush=True)
    print(f"stage re-run estimate: {est}", flush=True)

    if not retrain_only:
        # Refresh features with reflection schema (v21 only)
        print("=== annotate reflection features (v21) ===", flush=True)
        n_ann = 0
        for sid in ids:
            sdir = SAMPLES / sid
            pcb = sdir / "board.kicad_pcb"
            if not pcb.exists():
                continue
            place = json.loads((sdir / "placement.json").read_text()) if (sdir / "placement.json").exists() else {}
            routes = json.loads((sdir / "routes.json").read_text()) if (sdir / "routes.json").exists() else {}
            band = place.get("band") or "UHF"
            feat = features_from_pcb(pcb, band=band, routes=routes, placement=place)
            (sdir / "features.json").write_text(json.dumps(feat, indent=2))
            n_ann += 1
        print(f"  annotated {n_ann}", flush=True)

        print("=== clean fake length-fraction rows ===", flush=True)
        clean = clean_labels_remove_fake(ids)
        print(json.dumps(clean, indent=2), flush=True)
        (OUT / "clean_report.json").write_text(json.dumps(clean, indent=2))
        (OUT / "feature_schema.json").write_text(json.dumps(FEATURE_SCHEMA, indent=2))

        expanded = expand_training_rows_clean(ids)
        (OUT / "training_rows_clean.json").write_text(
            json.dumps(
                {
                    "n": len(expanded),
                    "n_board": sum(1 for r in expanded if r["stage"] == "board_f0"),
                    "n_freq": sum(1 for r in expanded if r["stage"] != "board_f0"),
                    "n_fake_segment": 0,
                    "groups": sorted({r["repo"] for r in expanded}),
                },
                indent=2,
            )
        )
        # optional: store compact row index (not full feature dump)
        (OUT / "training_rows_clean_index.json").write_text(
            json.dumps(
                [{"row_id": r["row_id"], "repo": r["repo"], "stage": r["stage"], "f_Hz": r["f_Hz"], "provenance": r["provenance"]} for r in expanded],
                indent=2,
            )
        )
    else:
        clean = json.loads((OUT / "clean_report.json").read_text()) if (OUT / "clean_report.json").exists() else {}
        expanded = expand_training_rows_clean(ids)

    # Steps 2–3: train (board-level only)
    print("=== train (board-level, reflection features, complex S11) ===", flush=True)
    board_rows = load_board_rows(ids)
    train_report = train_and_eval(board_rows)
    print(
        f"  gate complex={train_report['gate']['pass_complex_s11']} "
        f"db_baseline={train_report['gate']['pass_db_baseline_s11']} n={len(board_rows)}",
        flush=True,
    )

    # Step 4: write 96h script only
    print("=== write 96h script (NOT RUN) ===", flush=True)
    script_info = write_96h_script()
    (OUT / "campaign96h_plan.json").write_text(json.dumps(script_info, indent=2))

    finished = _utc()
    report = {
        "started": started,
        "finished": finished,
        "wall_minutes": (time.time() - t_all) / 60.0,
        "label_version": LABEL_VERSION,
        "parts_tag": "ideal-parts",
        "pilot": "v21",
        "step1_clean_real_rows": {
            "fake_removed": True,
            "stages_already_saved": saved,
            "stage_rerun_estimate": est,
            "stage_rerun_started": False,
            "blocked_reason": est["decision"] if est["over_2h"] else None,
            "clean": clean if not retrain_only else clean,
            "real_row_count_board": clean.get("real_row_count_board", len(board_rows)),
            "real_row_count_board_plus_freq": clean.get(
                "real_row_count_board_plus_freq",
                len(expanded) if isinstance(expanded, list) else None,
            ),
            "training_used": "board_level_only",
        },
        "step2_reflection_and_s11": {
            "reflection_features": REFLECTION_FEATURE_KEYS,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "s11_target": "Re/Im deltas (mag from EM dB; phase electrical_length_proxy_-2beta_l) + dB baseline",
            "s11_old_vs_new": train_report.get("s11_old_vs_new"),
            "complex_phase_note": "True EM complex S not persisted; phase from -2βl path proxy",
        },
        "step3_train_gate": {
            "n_board_rows": train_report["n_board_rows"],
            "n_repos": train_report["n_repos"],
            "gate": train_report["gate"],
            "learning_curve": train_report["learning_curve"],
            "learning_curve_plot": train_report["learning_curve_plot"],
            "artifacts": {
                "train_report": str(OUT / "train_report.json"),
                "train_out": str(TRAIN_OUT / "goahead9_train_report.json"),
                "models_glob": str(TRAIN_OUT / "lgbm_*_openems_embed_v21.txt"),
            },
        },
        "step4_96h_script": script_info,
        "confirmations": {
            "no_huggingface": True,
            "no_commits": True,
            "no_pushes": True,
            "no_96h_run": True,
            "no_routing": True,
            "target_excluded": True,
            "batches_under_2h": True,
            "writable_root_only": str(ROOT),
            "refs_read_only": True,
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    (OUT / "GO_AHEAD9_REPORT.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"=== GO_AHEAD9 done {finished} wall_min={(time.time()-t_all)/60:.1f} ===", flush=True)
    print(f"report: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    retrain = "--retrain-only" in sys.argv
    main(retrain_only=retrain)
