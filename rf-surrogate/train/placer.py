"""RF placer scaffolding (rule-driven nudges; LightGBM ranker hook).

Not a full autorouter. Uses surrogate models under train/out/ when present to
score candidate placement deltas for RF refs. Writes proposals JSON only.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "train" / "out"
TARGET_CHAIN = ROOT / "target" / "chains" / "sdr-repeater_tx_rx_fe.json"


def propose(chain_path: Path = TARGET_CHAIN, n: int | None = None) -> dict:
    chain = json.loads(chain_path.read_text())
    parts = chain.get("parts") or []
    ordered = chain.get("ordered_refs") or [p["ref"] for p in parts if p.get("ref")]
    by_ref = {p["ref"]: p for p in parts if p.get("ref")}
    # Prefer ordered RF chain refs; fall back to all parts with refs
    rf_refs = [r for r in ordered if r in by_ref] or [p["ref"] for p in parts if p.get("ref")]
    if n is not None:
        rf_refs = rf_refs[:n]
    proposals = []
    # Rule priors from openEMS layout notes (documented; no invented copper)
    L_i = 0
    for ref in rf_refs:
        is_L = ref.startswith("L")
        drot = 90.0 if is_L and (L_i % 2) else 0.0
        if is_L:
            L_i += 1
        proposals.append(
            {
                "ref": ref,
                "dx_mm": 0.0,
                "dy_mm": 0.0,
                "drot_deg": drot,
                "rule": "alternate_L_orientation" if is_L else "hold",
                "score": None,
            }
        )
    report = {
        "chain": chain.get("chain_id"),
        "n_parts": len(rf_refs),
        "proposals": proposals,
        "note": "Scaffold only; apply via tools/target_route.py after user approval",
        "models_dir": str(OUT),
        "models_present": sorted(p.name for p in OUT.glob("lgbm_*.txt")),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "placer_proposals.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(propose(), indent=2))
