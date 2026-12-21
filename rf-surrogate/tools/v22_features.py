"""Feature vectors for the v22 final direct-dB models.

Baseline keys match the campaign scorer. The fix adds design-band coverage,
band-level ideal |S11|, and three geometry columns. Ideal |S11| comes from
cascade and models only. This module does not import openEMS.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

FEATURE_KEYS = [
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
DS11_EXTRA_KEYS = [
    "band_covers_145",
    "band_covers_870",
    "abs_S11_ideal_145",
    "abs_S11_ideal_870",
    "width_mm",
    "Z_proxy_min",
    "Z_proxy_max",
]
FIXED_FEATURE_KEYS = FEATURE_KEYS + DS11_EXTRA_KEYS


def _num(v) -> float:
    if v is None:
        return 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def feat_vec(feat: dict) -> list[float]:
    return [_num(feat.get(k)) for k in FEATURE_KEYS]


def band_key(band: str) -> str:
    b = (band or "").upper()
    if "VHF" in b and "UHF" not in b:
        return "VHF"
    if "VHF" in b and "UHF" in b:
        return "VHF+UHF"
    return "UHF"


def ideal_s11_table() -> dict:
    """Band-level ideal |S11| at 145 and 870 MHz."""
    import skrf as rf
    import cascade

    def ideal_parts(freq, band: str):
        band_u = "VHF" if "VHF" in (band or "").upper() and "UHF" not in (band or "").upper() else "UHF"
        match = cascade.build_rfin_match(band_u, freq)
        try:
            import models as M

            if band_u == "VHF":
                filt = cascade.build_vhf_lpf(freq)
            else:
                catalog = M.load_all()
                filt = cascade.band_filter(band_u, freq, catalog["LFCN-490+"]["default"])
        except Exception:
            try:
                parts = cascade._load_design_b_parts()
                filt = cascade.build_match_body(band_u, freq, parts)
            except Exception:
                filt = cascade.ideal_line(freq)
        return match ** cascade.ideal_line(freq) ** filt

    freq = rf.Frequency.from_f([145e6, 870e6], unit="Hz")
    out = {}
    for band in ("VHF", "UHF", "VHF+UHF"):
        net = ideal_parts(freq, band)
        rec = {}
        for f_hz, name in ((145e6, "145"), (870e6, "870")):
            i = int(np.argmin(np.abs(net.f - f_hz)))
            rec[name] = float(abs(complex(net.s[i, 0, 0])))
        out[band] = rec
    return out


def fixed_feat_vec(feat: dict, band: str, ideal_abs: dict) -> list[float]:
    bk = band_key(band or feat.get("band") or "")
    extra = {
        "band_covers_145": 1.0 if bk in ("VHF", "VHF+UHF") else 0.0,
        "band_covers_870": 1.0 if bk in ("UHF", "VHF+UHF") else 0.0,
        "abs_S11_ideal_145": float(ideal_abs[bk]["145"]),
        "abs_S11_ideal_870": float(ideal_abs[bk]["870"]),
        "width_mm": feat.get("width_mm"),
        "Z_proxy_min": feat.get("Z_proxy_min"),
        "Z_proxy_max": feat.get("Z_proxy_max"),
    }
    out = feat_vec(feat)
    for k in DS11_EXTRA_KEYS:
        out.append(_num(extra.get(k)))
    return out


def s11_mesh_artefact(s11_db) -> bool:
    """True when |S11| > 1, i.e. S11_dB > 0."""
    if s11_db is None:
        return False
    try:
        return float(s11_db) > 0.0
    except (TypeError, ValueError):
        return False
