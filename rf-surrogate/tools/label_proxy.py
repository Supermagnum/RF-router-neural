"""Proxy RF labels from cheap features + cascade priors (NOT openEMS).

openEMS/CSXCAD are not installed on this host. This module writes result.sNp /
sim.json with solver=\"proxy-cascade-v0\" so the training pipeline can pilot.
Replace with tools/openems_label.py when openEMS is available on DL730.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def labels_from_features(feat: dict, band: str) -> dict:
    """Heuristic labels in dB — geometry penalties around known good rules."""
    # Prior "good" in-band from cascade analysis of Design-B (~20 / 17 dB e2e)
    if "VHF" in (band or "") and "UHF" not in (band or ""):
        s21 = 16.5
        f0 = 145e6
    elif "VHF" in (band or ""):
        s21 = 18.0
        f0 = 300e6
    else:
        s21 = 20.0
        f0 = 435e6

    s11 = -12.0
    iso = -40.0
    h2 = -70.0
    h3 = -80.0

    # Penalties
    cv = feat.get("shuntC_via_min_mm")
    if cv is not None and cv > 0.5:
        s21 -= min(3.0, (cv - 0.5) * 1.5)
        s11 += min(6.0, (cv - 0.5) * 2.0)  # worse (less negative)
        h2 += min(15.0, (cv - 0.5) * 5.0)

    pm = feat.get("pa_to_match_mm") or 0
    # if PA too close to input-side cluster incorrectly — use inout as proxy
    ang = feat.get("inductor_pair_min_angle_deg")
    dL = feat.get("inductor_pair_min_mm")
    if ang is not None and dL is not None and dL < 2.0 and ang < 30:
        # parallel coupled inductors
        s21 -= 0.8
        h2 += 8.0
        iso += 5.0

    if feat.get("bend_count", 0) > 20:
        s21 -= 0.3
        s11 += 1.0

    zerr = feat.get("z50_width_rel_error") or 0
    s21 -= min(1.5, zerr * 2)
    s11 += min(4.0, zerr * 5)

    # clamp S11 to negative-ish
    s11 = min(s11, -1.0)

    return {
        "S21_dB": float(s21),
        "S11_dB": float(s11),
        "isolation_dB": float(iso),
        "H2_rej_dB": float(-h2 if h2 > 0 else h2),  # store as rejection magnitude positive
        "H3_rej_dB": float(80.0 if h3 < 0 else h3),
        "f0_Hz": float(f0),
        "label_source": "proxy-cascade-v0",
    }


def write_snp_and_sim(sdir: Path, labels: dict) -> None:
    f0 = labels["f0_Hz"]
    freqs = np.linspace(f0 * 0.9, f0 * 1.1, 11)
    # trivial S with constant |S21|/|S11|
    s21 = 10 ** (labels["S21_dB"] / 20)
    s11 = 10 ** (labels["S11_dB"] / 20)
    lines = ["! proxy S2P", "# HZ S DB R 50"]
    for f in freqs:
        lines.append(
            f"{f:.1f} {labels['S11_dB']:.3f} 0.0 {labels['S21_dB']:.3f} 0.0 "
            f"{labels['S21_dB']:.3f} 0.0 {labels['S11_dB']:.3f} 0.0"
        )
    (sdir / "result.s2p").write_text("\n".join(lines) + "\n")
    sim = {
        "solver": "proxy-cascade-v0",
        "openEMS": False,
        "note": "CSXCAD/openEMS not installed; proxy labels only",
        "mesh": None,
        "ports": ["P1_RF_IN", "P2_RF_OUT"],
        "frequency_Hz": [float(freqs[0]), float(freqs[-1])],
        "labels": labels,
    }
    (sdir / "sim.json").write_text(json.dumps(sim, indent=2))


def label_samples(samples_dir: Path) -> dict:
    n = 0
    for sdir in sorted(samples_dir.iterdir()):
        if not sdir.is_dir() or (sdir / "DROPPED").exists():
            continue
        fj = sdir / "features.json"
        if not fj.exists():
            continue
        feat = json.loads(fj.read_text())
        band = feat.get("band") or "UHF"
        lab = labels_from_features(feat, band)
        write_snp_and_sim(sdir, lab)
        n += 1
    return {"labeled": n}


if __name__ == "__main__":
    print(json.dumps(label_samples(Path(__file__).resolve().parents[1] / "samples"), indent=2))
