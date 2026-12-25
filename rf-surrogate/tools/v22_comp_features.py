"""Fixed component features added on top of the 43-wide v22 geometry vector.

S-parameter labels are not used as inputs.
"""

from __future__ import annotations

import math

from v22_features import FIXED_FEATURE_KEYS, _num, fixed_feat_vec

COMP_FEATURE_KEYS = [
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

COMP_FIXED_FEATURE_KEYS = FIXED_FEATURE_KEYS + COMP_FEATURE_KEYS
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


def _nn_mean(parts: list[dict]) -> float:
    pts = _placed(parts)
    if len(pts) < 2:
        return 0.0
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


def _log_stats(values: list[float]) -> tuple[float, float, float]:
    logs = [math.log10(v) for v in values if v is not None and v > 0.0]
    if not logs:
        return 0.0, 0.0, 0.0
    return _mean(logs), min(logs), max(logs)


def component_feature_dict(place: dict) -> dict:
    board = place.get("board_components")
    rf_parts = place.get("components")
    if not isinstance(board, list):
        board = rf_parts if isinstance(rf_parts, list) else []
    if not isinstance(rf_parts, list):
        rf_parts = [p for p in board if p.get("rf_path")]
    moves = place.get("moves_mm_deg") or {}
    out = {k: 0.0 for k in COMP_FEATURE_KEYS}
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
    c_mean, c_min, c_max = _log_stats(buckets["capacitor"])
    l_mean, l_min, l_max = _log_stats(buckets["inductor"] + buckets["ferrite"])
    r_mean, r_min, r_max = _log_stats(buckets["resistor"])
    out["comp_rf_C_log_mean"] = c_mean
    out["comp_rf_C_log_min"] = c_min
    out["comp_rf_C_log_max"] = c_max
    out["comp_rf_L_log_mean"] = l_mean
    out["comp_rf_L_log_min"] = l_min
    out["comp_rf_L_log_max"] = l_max
    out["comp_rf_R_log_mean"] = r_mean
    out["comp_rf_R_log_min"] = r_min
    out["comp_rf_R_log_max"] = r_max
    out["comp_rf_nn_mean_mm"] = _nn_mean(rf_parts)
    return out


def component_feat_vec(place: dict) -> list[float]:
    feat = component_feature_dict(place)
    return [_num(feat.get(k)) for k in COMP_FEATURE_KEYS]


def expanded_feat_vec(feat: dict, band: str, ideal_abs: dict, place: dict) -> list[float]:
    return fixed_feat_vec(feat, band, ideal_abs) + component_feat_vec(place)
