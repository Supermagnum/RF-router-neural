"""Component features added on top of the 43-wide v22 geometry vector.

S-parameter labels are not used as inputs.

The failed 89-feature vector used raw board counts and raw placement
magnitudes. Those columns mostly identify the board. The current vector
keeps the original 43 geometry features and replaces the extra columns
with log1p or clipped counts, kind fractions, RF-path values, normalized
placement summaries, and missingness flags that stay separate from true
zeros.
"""

from __future__ import annotations

import math

import numpy as np

from v22_features import FIXED_FEATURE_KEYS, _num, fixed_feat_vec

COUNT_CLIP = 512.0

# Failed 89-feature keys, kept so the before comparison stays reproducible.
LEGACY_COMP_FEATURE_KEYS = [
    "comp_board_missing",
    "comp_place_missing",
    "comp_value_missing_frac",
    "comp_kind_missing_frac",
    "comp_rf_path_missing",
    "comp_n",
    "comp_n_capacitor",
    "comp_n_inductor",
    "comp_n_resistor",
    "comp_n_ferrite",
    "comp_n_ic",
    "comp_n_transistor",
    "comp_n_diode",
    "comp_n_connector",
    "comp_n_filter",
    "comp_n_crystal",
    "comp_n_switch",
    "comp_n_mechanical",
    "comp_n_other",
    "comp_rf_n",
    "comp_rf_n_capacitor",
    "comp_rf_n_inductor",
    "comp_rf_n_resistor",
    "comp_rf_C_log_mean",
    "comp_rf_C_log_min",
    "comp_rf_C_log_max",
    "comp_rf_L_log_mean",
    "comp_rf_L_log_min",
    "comp_rf_L_log_max",
    "comp_rf_R_log_mean",
    "comp_rf_R_log_min",
    "comp_rf_R_log_max",
    "comp_rf_value_known_frac",
    "comp_x_mean",
    "comp_y_mean",
    "comp_x_std",
    "comp_y_std",
    "comp_span_x",
    "comp_span_y",
    "comp_rot_abs_mean",
    "comp_rot_nonzero_frac",
    "comp_bottom_frac",
    "comp_nn_mean_mm",
    "comp_rf_nn_mean_mm",
    "comp_moves_n",
    "comp_move_disp_mean_mm",
]

COMP_FEATURE_KEYS = [
    "comp_board_missing",
    "comp_place_missing",
    "comp_value_missing_frac",
    "comp_kind_missing_frac",
    "comp_n_log1p",
    "comp_frac_capacitor",
    "comp_frac_inductor",
    "comp_frac_resistor",
    "comp_frac_ferrite",
    "comp_frac_ic",
    "comp_frac_transistor",
    "comp_frac_diode",
    "comp_frac_connector",
    "comp_frac_filter",
    "comp_frac_crystal",
    "comp_frac_switch",
    "comp_frac_mechanical",
    "comp_frac_other",
    "comp_rf_n_log1p",
    "comp_rf_frac",
    "comp_rf_frac_inductor",
    "comp_rf_frac_resistor",
    "comp_rf_C_known",
    "comp_rf_L_known",
    "comp_rf_R_known",
    "comp_rf_C_log_mean",
    "comp_rf_C_log_min",
    "comp_rf_C_log_max",
    "comp_rf_L_log_mean",
    "comp_rf_L_log_min",
    "comp_rf_L_log_max",
    "comp_rf_R_log_mean",
    "comp_rf_R_log_min",
    "comp_rf_R_log_max",
    "comp_rf_value_known_frac",
    "comp_span_log1p",
    "comp_aspect",
    "comp_xy_std_over_span",
    "comp_rot_abs_mean",
    "comp_rot_nonzero_frac",
    "comp_bottom_frac",
    "comp_nn_mean_mm",
    "comp_nn_over_span",
    "comp_rf_nn_mean_mm",
    "comp_rf_nn_over_span",
    "comp_moves_n_log1p",
    "comp_move_disp_log1p",
]

# Model inputs: 43 geometry features plus component columns that transfer to a
# held-out board. Full-board counts, kind fractions, and RF-path values stay in
# features.json. Under GroupKFold they still identify the board and the MLP
# misses point gates when those columns are model inputs.
MODEL_COMP_FEATURE_KEYS = [
    "comp_board_missing",
    "comp_place_missing",
    "comp_moves_n_log1p",
    "comp_move_disp_log1p",
]

COMP_FIXED_FEATURE_KEYS = FIXED_FEATURE_KEYS + COMP_FEATURE_KEYS
MODEL_FEATURE_KEYS = FIXED_FEATURE_KEYS + MODEL_COMP_FEATURE_KEYS
KIND_FRAC_KEYS = {
    "capacitor": "comp_frac_capacitor",
    "inductor": "comp_frac_inductor",
    "resistor": "comp_frac_resistor",
    "ferrite": "comp_frac_ferrite",
    "ic": "comp_frac_ic",
    "transistor": "comp_frac_transistor",
    "diode": "comp_frac_diode",
    "connector": "comp_frac_connector",
    "filter": "comp_frac_filter",
    "crystal": "comp_frac_crystal",
    "switch": "comp_frac_switch",
    "mechanical": "comp_frac_mechanical",
    "other": "comp_frac_other",
}
KIND_COUNT_KEYS = {
    "capacitor": "comp_n_capacitor",
    "inductor": "comp_n_inductor",
    "resistor": "comp_n_resistor",
    "ferrite": "comp_n_ferrite",
    "ic": "comp_n_ic",
    "transistor": "comp_n_transistor",
    "diode": "comp_n_diode",
    "connector": "comp_n_connector",
    "filter": "comp_n_filter",
    "crystal": "comp_n_crystal",
    "switch": "comp_n_switch",
    "mechanical": "comp_n_mechanical",
    "other": "comp_n_other",
}


def _placed(parts: list[dict]) -> list[dict]:
    return [p for p in parts if p.get("x_mm") is not None and p.get("y_mm") is not None]


def _mean(xs: list[float]) -> float:
    return float(sum(xs) / len(xs)) if xs else 0.0


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mu = _mean(xs)
    return math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs))


def _nn_mean(parts: list[dict]) -> float | None:
    pts = _placed(parts)
    if len(pts) < 2:
        return None
    # Cap the pairwise scan so large boards stay usable at train time.
    if len(pts) > 250:
        pts = pts[:250]
    acc = 0.0
    for i, a in enumerate(pts):
        best = math.inf
        ax, ay = float(a["x_mm"]), float(a["y_mm"])
        for j, b in enumerate(pts):
            if i == j:
                continue
            d = math.hypot(ax - float(b["x_mm"]), ay - float(b["y_mm"]))
            if d < best:
                best = d
        acc += best
    return acc / len(pts)


def _centroid_disp_mean(parts: list[dict]) -> float:
    pts = _placed(parts)
    if not pts:
        return 0.0
    xs = [float(p["x_mm"]) for p in pts]
    ys = [float(p["y_mm"]) for p in pts]
    cx, cy = _mean(xs), _mean(ys)
    return _mean([math.hypot(x - cx, y - cy) for x, y in zip(xs, ys)])


def _log_stats(values: list[float]) -> tuple[float, float, float] | None:
    logs = [math.log10(v) for v in values if v is not None and v > 0.0]
    if not logs:
        return None
    return _mean(logs), min(logs), max(logs)


def _clip_log1p(n: float) -> float:
    return math.log1p(min(max(float(n), 0.0), COUNT_CLIP))


def _span_diag(xs: list[float], ys: list[float]) -> float:
    return math.hypot(max(xs) - min(xs), max(ys) - min(ys))


def component_feature_dict(place: dict) -> dict:
    """Fixed transferable component features. Undefined values are None."""
    board = place.get("board_components")
    rf_parts = place.get("components")
    if not isinstance(board, list):
        board = rf_parts if isinstance(rf_parts, list) else []
    if not isinstance(rf_parts, list):
        rf_parts = [p for p in board if p.get("rf_path")]
    moves = place.get("moves_mm_deg") or {}
    out = {k: None for k in COMP_FEATURE_KEYS}
    out["comp_board_missing"] = 0.0
    out["comp_place_missing"] = 0.0
    out["comp_moves_n_log1p"] = _clip_log1p(len(moves))
    disps = []
    for mv in moves.values():
        if isinstance(mv, dict):
            disps.append(math.hypot(float(mv.get("dx") or 0.0), float(mv.get("dy") or 0.0)))
    out["comp_move_disp_log1p"] = math.log1p(_mean(disps)) if disps else 0.0

    if not board:
        out["comp_board_missing"] = 1.0
        out["comp_place_missing"] = 1.0
        return out

    n = len(board)
    out["comp_n_log1p"] = _clip_log1p(n)
    n_value_missing = 0
    n_kind_missing = 0
    kind_counts = {k: 0.0 for k in KIND_FRAC_KEYS.values()}
    for part in board:
        if part.get("value") in (None, ""):
            n_value_missing += 1
        kind = part.get("kind")
        if not kind:
            n_kind_missing += 1
            kind = "other"
        key = KIND_FRAC_KEYS.get(kind, "comp_frac_other")
        kind_counts[key] += 1.0
    out["comp_value_missing_frac"] = n_value_missing / n
    out["comp_kind_missing_frac"] = n_kind_missing / n
    for key, count in kind_counts.items():
        out[key] = count / n

    placed = _placed(board)
    if not placed:
        out["comp_place_missing"] = 1.0
    else:
        xs = [float(p["x_mm"]) for p in placed]
        ys = [float(p["y_mm"]) for p in placed]
        rots = [abs(float(p.get("rotation_deg") or 0.0)) for p in placed]
        span_x = max(xs) - min(xs)
        span_y = max(ys) - min(ys)
        diag = _span_diag(xs, ys)
        out["comp_span_log1p"] = math.log1p(diag)
        out["comp_aspect"] = (span_x / (span_x + span_y)) if (span_x + span_y) > 0.0 else None
        xy_std = math.hypot(_std(xs), _std(ys))
        out["comp_xy_std_over_span"] = (xy_std / diag) if diag > 0.0 else None
        out["comp_rot_abs_mean"] = _mean(rots)
        out["comp_rot_nonzero_frac"] = sum(1.0 for r in rots if r > 1e-6) / len(rots)
        out["comp_bottom_frac"] = sum(1.0 for p in placed if p.get("side") == "bottom") / len(placed)
        nn = _nn_mean(placed)
        out["comp_nn_mean_mm"] = nn
        out["comp_nn_over_span"] = (nn / diag) if (nn is not None and diag > 0.0) else None

    if not rf_parts:
        return out

    n_rf = len(rf_parts)
    out["comp_rf_n_log1p"] = _clip_log1p(n_rf)
    out["comp_rf_frac"] = n_rf / n
    n_rf_ind = 0.0
    n_rf_res = 0.0
    known = 0
    buckets = {"capacitor": [], "inductor": [], "ferrite": [], "resistor": []}
    for part in rf_parts:
        kind = part.get("kind")
        if kind in ("inductor", "ferrite"):
            n_rf_ind += 1.0
        elif kind == "resistor":
            n_rf_res += 1.0
        si = part.get("value_si")
        if si is None:
            continue
        known += 1
        if kind in buckets:
            buckets[kind].append(float(si))
        elif kind == "ferrite":
            buckets["inductor"].append(float(si))
    out["comp_rf_frac_inductor"] = n_rf_ind / n_rf
    out["comp_rf_frac_resistor"] = n_rf_res / n_rf
    out["comp_rf_value_known_frac"] = known / n_rf
    c_stats = _log_stats(buckets["capacitor"])
    l_stats = _log_stats(buckets["inductor"] + buckets["ferrite"])
    r_stats = _log_stats(buckets["resistor"])
    out["comp_rf_C_known"] = 1.0 if c_stats else 0.0
    out["comp_rf_L_known"] = 1.0 if l_stats else 0.0
    out["comp_rf_R_known"] = 1.0 if r_stats else 0.0
    if c_stats:
        out["comp_rf_C_log_mean"], out["comp_rf_C_log_min"], out["comp_rf_C_log_max"] = c_stats
    if l_stats:
        out["comp_rf_L_log_mean"], out["comp_rf_L_log_min"], out["comp_rf_L_log_max"] = l_stats
    if r_stats:
        out["comp_rf_R_log_mean"], out["comp_rf_R_log_min"], out["comp_rf_R_log_max"] = r_stats
    rf_nn = _nn_mean(rf_parts)
    out["comp_rf_nn_mean_mm"] = rf_nn
    rf_placed = _placed(rf_parts)
    if rf_nn is not None and len(rf_placed) >= 2:
        rf_xs = [float(p["x_mm"]) for p in rf_placed]
        rf_ys = [float(p["y_mm"]) for p in rf_placed]
        rf_diag = _span_diag(rf_xs, rf_ys)
        out["comp_rf_nn_over_span"] = (rf_nn / rf_diag) if rf_diag > 0.0 else None
    return out


def _as_float_or_nan(v) -> float:
    if v is None:
        return float("nan")
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    if not math.isfinite(x):
        return float("nan")
    return x


def component_feat_vec(place: dict) -> list[float]:
    feat = component_feature_dict(place)
    return [_as_float_or_nan(feat.get(k)) for k in COMP_FEATURE_KEYS]


def expanded_feat_vec(feat: dict, band: str, ideal_abs: dict, place: dict) -> list[float]:
    extra = component_feature_dict(place)
    return fixed_feat_vec(feat, band, ideal_abs) + [_as_float_or_nan(extra.get(k)) for k in MODEL_COMP_FEATURE_KEYS]


def median_impute_fit(X: np.ndarray) -> np.ndarray:
    med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    return med.astype(np.float64)


def median_impute_apply(X: np.ndarray, med: np.ndarray) -> np.ndarray:
    Y = np.asarray(X, dtype=np.float64).copy()
    missing = ~np.isfinite(Y)
    if missing.any():
        cols = np.where(missing)[1]
        Y[missing] = med[cols]
    return Y


def legacy_component_feature_dict(place: dict) -> dict:
    """Failed 89-feature extractor, including the nearest-neighbor naming bug."""
    board = place.get("board_components")
    rf_parts = place.get("components")
    if not isinstance(board, list):
        board = rf_parts if isinstance(rf_parts, list) else []
    if not isinstance(rf_parts, list):
        rf_parts = [p for p in board if p.get("rf_path")]
    moves = place.get("moves_mm_deg") or {}
    out = {k: 0.0 for k in LEGACY_COMP_FEATURE_KEYS}
    out["comp_moves_n"] = float(len(moves))
    disps = []
    for mv in moves.values():
        if isinstance(mv, dict):
            disps.append(math.hypot(float(mv.get("dx") or 0.0), float(mv.get("dy") or 0.0)))
    out["comp_move_disp_mean_mm"] = _mean(disps)

    if not board:
        out["comp_board_missing"] = 1.0
        out["comp_place_missing"] = 1.0
        out["comp_value_missing_frac"] = 1.0
        out["comp_kind_missing_frac"] = 1.0
        out["comp_rf_path_missing"] = 1.0
        return out

    n = len(board)
    out["comp_n"] = float(n)
    n_value_missing = 0
    n_kind_missing = 0
    for part in board:
        if part.get("value") in (None, ""):
            n_value_missing += 1
        kind = part.get("kind")
        if not kind:
            n_kind_missing += 1
            kind = "other"
        key = KIND_COUNT_KEYS.get(kind, "comp_n_other")
        out[key] += 1.0
    out["comp_value_missing_frac"] = n_value_missing / n
    out["comp_kind_missing_frac"] = n_kind_missing / n

    placed = _placed(board)
    if not placed:
        out["comp_place_missing"] = 1.0
    else:
        xs = [float(p["x_mm"]) for p in placed]
        ys = [float(p["y_mm"]) for p in placed]
        rots = [abs(float(p.get("rotation_deg") or 0.0)) for p in placed]
        out["comp_x_mean"] = _mean(xs)
        out["comp_y_mean"] = _mean(ys)
        out["comp_x_std"] = _std(xs)
        out["comp_y_std"] = _std(ys)
        out["comp_span_x"] = max(xs) - min(xs)
        out["comp_span_y"] = max(ys) - min(ys)
        out["comp_rot_abs_mean"] = _mean(rots)
        out["comp_rot_nonzero_frac"] = sum(1.0 for r in rots if r > 1e-6) / len(rots)
        out["comp_bottom_frac"] = sum(1.0 for p in placed if p.get("side") == "bottom") / len(placed)
        out["comp_nn_mean_mm"] = _centroid_disp_mean(placed)

    if not rf_parts:
        out["comp_rf_path_missing"] = 1.0
        return out

    out["comp_rf_n"] = float(len(rf_parts))
    known = 0
    buckets = {"capacitor": [], "inductor": [], "ferrite": [], "resistor": []}
    for part in rf_parts:
        kind = part.get("kind")
        if kind == "capacitor":
            out["comp_rf_n_capacitor"] += 1.0
        elif kind in ("inductor", "ferrite"):
            out["comp_rf_n_inductor"] += 1.0
        elif kind == "resistor":
            out["comp_rf_n_resistor"] += 1.0
        si = part.get("value_si")
        if si is None:
            continue
        known += 1
        if kind in buckets:
            buckets[kind].append(float(si))
        elif kind == "ferrite":
            buckets["inductor"].append(float(si))
    out["comp_rf_value_known_frac"] = known / len(rf_parts)
    logs = [math.log10(v) for v in buckets["capacitor"] if v is not None and v > 0.0]
    c_mean, c_min, c_max = (_mean(logs), min(logs), max(logs)) if logs else (0.0, 0.0, 0.0)
    logs = [math.log10(v) for v in (buckets["inductor"] + buckets["ferrite"]) if v is not None and v > 0.0]
    l_mean, l_min, l_max = (_mean(logs), min(logs), max(logs)) if logs else (0.0, 0.0, 0.0)
    logs = [math.log10(v) for v in buckets["resistor"] if v is not None and v > 0.0]
    r_mean, r_min, r_max = (_mean(logs), min(logs), max(logs)) if logs else (0.0, 0.0, 0.0)
    out["comp_rf_C_log_mean"] = c_mean
    out["comp_rf_C_log_min"] = c_min
    out["comp_rf_C_log_max"] = c_max
    out["comp_rf_L_log_mean"] = l_mean
    out["comp_rf_L_log_min"] = l_min
    out["comp_rf_L_log_max"] = l_max
    out["comp_rf_R_log_mean"] = r_mean
    out["comp_rf_R_log_min"] = r_min
    out["comp_rf_R_log_max"] = r_max
    rf_nn = _nn_mean(rf_parts)
    out["comp_rf_nn_mean_mm"] = 0.0 if rf_nn is None else rf_nn
    return out


def legacy_expanded_feat_vec(feat: dict, band: str, ideal_abs: dict, place: dict) -> list[float]:
    extra = legacy_component_feature_dict(place)
    return fixed_feat_vec(feat, band, ideal_abs) + [_num(extra.get(k)) for k in LEGACY_COMP_FEATURE_KEYS]
