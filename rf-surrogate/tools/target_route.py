"""Produce target output boards under target/out/ (RF re-place + optional autoroute).

Uses KiCadRoutingTools (vendored under tools/KiCadRoutingTools) with the
krt-venv interpreter when available. Never writes into refs/ or SDR-repeater.

Outputs (target/out/ only):
  - sdr-repeater_routed.kicad_pcb
  - sdr-repeater_rfplaced.kicad_pcb (+ _rfplaced_routed.kicad_pcb if routed)
  - ROUTING_STATUS.json, target_run.json, DRC JSON reports
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "target"
OUT = TARGET / "out"
KRT = ROOT / "tools" / "KiCadRoutingTools"
KRT_PY = ROOT / "tools" / "krt-venv" / "bin" / "python"


def _drc(pcb: Path) -> dict:
    report = OUT / (pcb.stem + ".drc.json")
    try:
        r = subprocess.run(
            [
                "kicad-cli",
                "pcb",
                "drc",
                "--format",
                "json",
                "--output",
                str(report),
                str(pcb),
            ],
            capture_output=True,
            text=True,
            timeout=180,
        )
        data = json.loads(report.read_text()) if report.exists() else {}
        viol = data.get("violations") or []
        return {
            "ok": r.returncode == 0 and len(viol) == 0,
            "n_violations": len(viol),
            "stderr": (r.stderr or "")[-300:],
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _copper_counts(pcb: Path) -> dict:
    """Prefer pcbnew; fall back to sexpr counts."""
    try:
        import pcbnew  # type: ignore

        b = pcbnew.LoadBoard(str(pcb))
        tracks = list(b.Tracks())
        n_via = sum(1 for t in tracks if t.Type() == pcbnew.PCB_VIA_T)
        n_trk = len(tracks) - n_via
        return {"tracks": n_trk, "vias": n_via, "zones": len(list(b.Zones())), "via_pcbnew": True}
    except Exception:
        text = pcb.read_text(encoding="utf-8", errors="replace")
        return {
            "tracks": text.count("(segment "),
            "vias": text.count("(via"),
            "zones": text.count("(zone "),
            "via_pcbnew": False,
        }


def apply_rf_place(src: Path, dst: Path) -> dict:
    """Alternate +90° on even-indexed L* in the target RF chain (out/ only)."""
    sys.path.insert(0, str(ROOT / "train"))
    from placer import propose  # type: ignore

    report = propose()
    moves = {
        p["ref"]: (0.0, 0.0, float(p["drot_deg"]))
        for p in report["proposals"]
        if p.get("drot_deg")
    }
    text = src.read_text(encoding="utf-8", errors="replace")
    for ref, (dx, dy, drot) in moves.items():
        pat = re.compile(rf'(\(property\s+"Reference"\s+"{re.escape(ref)}"[^\)]*\))')
        m = pat.search(text)
        if not m:
            continue
        start = text.rfind("(footprint ", 0, m.start())
        if start < 0:
            continue
        depth = 0
        end = None
        for i, ch in enumerate(text[start:], start):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end is None:
            continue
        block = text[start:end]

        def at_sub(mm: re.Match, _drot=drot, _dx=dx, _dy=dy) -> str:
            x, y = float(mm.group(1)), float(mm.group(2))
            rest = mm.group(3) or ""
            if rest.strip():
                parts = rest.split()
                rot = float(parts[0]) + _drot
                return f"(at {x + _dx:.6f} {y + _dy:.6f} {rot:.4f}" + (
                    " " + " ".join(parts[1:]) if len(parts) > 1 else ""
                )
            return f"(at {x + _dx:.6f} {y + _dy:.6f} {_drot:.4f}"

        new_block = re.sub(
            r"\(at\s+([-+eE0-9.]+)\s+([-+eE0-9.]+)([^)]*)",
            at_sub,
            block,
            count=1,
        )
        text = text[:start] + new_block + text[end:]
    dst.write_text(text)
    meta = {"moves": {k: list(v) for k, v in moves.items()}, "n_proposals": len(report["proposals"])}
    (OUT / "rfplace_applied.json").write_text(json.dumps(meta, indent=2))
    return meta


def run_krt_autoroute(src: Path, dst: Path, *, effort: float = 1.5) -> dict:
    if not (KRT / "py_router" / "autoroute.py").exists():
        return {"ok": False, "error": "KiCadRoutingTools missing under tools/"}
    if not KRT_PY.exists():
        return {"ok": False, "error": f"krt-venv python missing: {KRT_PY}"}
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(KRT_PY),
        str(KRT / "py_router" / "autoroute.py"),
        str(src),
        str(dst),
        "--keep-placement",
        "--effort-factor",
        str(effort),
    ]
    log = OUT / "route_log.txt"
    with log.open("a") as lf:
        lf.write(f"CMD {' '.join(cmd)}\n")
        r = subprocess.run(cmd, cwd=str(KRT), stdout=lf, stderr=subprocess.STDOUT, text=True)
    return {"ok": r.returncode == 0, "rc": r.returncode, "log": str(log), "dst": str(dst)}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--route", action="store_true", help="Run KiCadRoutingTools autoroute")
    ap.add_argument("--rfplace-only", action="store_true", help="Only write RF-placed copy")
    ap.add_argument("--effort", type=float, default=1.5)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    src = TARGET / "sdr-repeater.kicad_pcb"
    for name in ("sdr-repeater.kicad_pro", "sdr-repeater.kicad_dru"):
        s = TARGET / name
        if s.exists():
            shutil.copy2(s, OUT / name)

    copper0 = _copper_counts(src)
    rf_meta = apply_rf_place(src, OUT / "sdr-repeater_rfplaced.kicad_pcb")

    route_info: dict = {
        "routing": "NOT_PERFORMED",
        "reason": None,
        "source_commit": (TARGET / "SOURCE_COMMIT.txt").read_text().strip()
        if (TARGET / "SOURCE_COMMIT.txt").exists()
        else None,
        "copper_source": copper0,
        "router": "KiCadRoutingTools",
        "krt_present": (KRT / "py_router" / "autoroute.py").exists(),
        "krt_venv": KRT_PY.exists(),
    }

    routed = OUT / "sdr-repeater_routed.kicad_pcb"
    rf_routed = OUT / "sdr-repeater_rfplaced_routed.kicad_pcb"

    if args.rfplace_only and not args.route:
        shutil.copy2(src, routed)  # placeholder until route finishes elsewhere
        route_info["routing"] = "NOT_PERFORMED"
        route_info["reason"] = "rfplace-only; autoroute not requested this invocation"
    elif args.route:
        r1 = run_krt_autoroute(src, routed, effort=args.effort)
        route_info["route_keep_placement"] = r1
        if r1.get("ok") and routed.exists():
            route_info["routing"] = "PERFORMED"
            route_info["reason"] = "KiCadRoutingTools autoroute --keep-placement"
            route_info["copper_routed"] = _copper_counts(routed)
        else:
            route_info["routing"] = "FAILED"
            route_info["reason"] = r1.get("error") or f"rc={r1.get('rc')}"
            if not routed.exists():
                shutil.copy2(src, routed)
        # Optional: route the RF-placed board too (can be long)
        r2 = run_krt_autoroute(OUT / "sdr-repeater_rfplaced.kicad_pcb", rf_routed, effort=args.effort)
        route_info["route_rfplaced"] = r2
        if not (r2.get("ok") and rf_routed.exists()):
            shutil.copy2(OUT / "sdr-repeater_rfplaced.kicad_pcb", rf_routed)
    else:
        # Default: status/docs refresh without launching a multi-hour route
        if not routed.exists():
            shutil.copy2(src, routed)
        if not rf_routed.exists():
            shutil.copy2(OUT / "sdr-repeater_rfplaced.kicad_pcb", rf_routed)
        if routed.exists() and _copper_counts(routed).get("tracks", 0) > copper0.get("tracks", 0) + 50:
            route_info["routing"] = "PERFORMED"
            route_info["reason"] = "existing routed output has additional tracks vs source"
            route_info["copper_routed"] = _copper_counts(routed)
        else:
            route_info["routing"] = "NOT_PERFORMED"
            route_info["reason"] = (
                "pass --route to run KiCadRoutingTools; or wait for in-progress route_log.txt"
            )

    (OUT / "ROUTING_STATUS.json").write_text(json.dumps(route_info, indent=2))
    results = {
        "routed_only": {"path": str(routed), "drc": _drc(routed), "copper": _copper_counts(routed)},
        "rfplaced": {"path": str(OUT / "sdr-repeater_rfplaced.kicad_pcb"), "rfplace": rf_meta},
        "rfplaced_routed": {
            "path": str(rf_routed),
            "drc": _drc(rf_routed) if rf_routed.exists() else None,
            "copper": _copper_counts(rf_routed) if rf_routed.exists() else None,
        },
        "note": route_info,
    }
    (OUT / "target_run.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
