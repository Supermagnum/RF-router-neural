"""Generate placement variants from example chains into samples/<id>/."""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
REF_CHAINS = ROOT / "reference" / "chains"

if str(ROOT / "gen") not in sys.path:
    sys.path.insert(0, str(ROOT / "gen"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from geometry_records import enrich_generated_sample  # noqa: E402

# Top-level copper primitives left behind after footprint moves fail modern DRC.
# Placement candidates keep routes.json from the chain; board copper is stripped.
_STRIP_TOPLEVEL = ("segment", "via", "zone", "arc", "filled_polygon")


def _strip_toplevel_copper(text: str) -> str:
    """Remove only root-level copper items so DRC judges placement collisions.

    Must ignore nested forms and parentheses inside quoted strings, otherwise
    boards with complex zones/graphics become unreadable to kicad-cli.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    depth = 0
    in_str = False
    escape = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == "(":
            # peek atom
            j = i + 1
            while j < n and text[j] in " \t\n\r":
                j += 1
            k = j
            while k < n and text[k] not in " \t\n\r()":
                k += 1
            atom = text[j:k]
            # root children sit at depth==1 once inside (kicad_pcb ...)
            if depth == 1 and atom in _STRIP_TOPLEVEL:
                nest = 0
                p = i
                in_s = False
                esc = False
                while p < n:
                    c = text[p]
                    if in_s:
                        if esc:
                            esc = False
                        elif c == "\\":
                            esc = True
                        elif c == '"':
                            in_s = False
                        p += 1
                        continue
                    if c == '"':
                        in_s = True
                        p += 1
                        continue
                    if c == "(":
                        nest += 1
                    elif c == ")":
                        nest -= 1
                        if nest == 0:
                            p += 1
                            break
                    p += 1
                i = p
                continue
            depth += 1
            out.append(ch)
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            out.append(ch)
            i += 1
            continue
        out.append(ch)
        i += 1
    # Drop bare ';' comment lines (legacy / hand-edited boards). KiCad 10
    # sexpr loader rejects them with Expecting '('.
    cleaned: list[str] = []
    for ln in "".join(out).splitlines(True):
        if ln.lstrip().startswith(";"):
            continue
        cleaned.append(ln)
    return "".join(cleaned)


def _mutate_pcb_text(text: str, moves: dict[str, tuple[float, float, float]]) -> str:
    """Shift footprint (at x y rot) for given Reference property values.

    Fragile but adequate for KiCad sexpr boards: locate footprint blocks containing
    the Reference property and rewrite their top-level (at ...).
    """

    def repl_footprint(block: str, dx: float, dy: float, drot: float) -> str:
        def at_sub(m: re.Match) -> str:
            x, y = float(m.group(1)), float(m.group(2))
            rest = m.group(3) or ""
            if rest.strip():
                # has rotation
                parts = rest.split()
                rot = float(parts[0]) + drot
                return f"(at {x + dx:.6f} {y + dy:.6f} {rot:.4f}" + (
                    " " + " ".join(parts[1:]) if len(parts) > 1 else ""
                )
            return f"(at {x + dx:.6f} {y + dy:.6f}"

        # only first (at ...) in footprint (placement)
        return re.sub(
            r"\(at\s+([-+eE0-9.]+)\s+([-+eE0-9.]+)([^)]*)",
            at_sub,
            block,
            count=1,
        )

    # Split roughly by footprint — use regex finditer on footprint blocks is hard;
    # instead for each ref, find property Reference "REF" and walk back to footprint.
    for ref, (dx, dy, drot) in moves.items():
        # Find Reference property occurrence
        pat = re.compile(
            rf'(\(property\s+"Reference"\s+"{re.escape(ref)}"[^\)]*\))',
        )
        m = pat.search(text)
        if not m:
            # legacy fp_text
            pat2 = re.compile(
                rf'(\(fp_text\s+reference\s+"{re.escape(ref)}"[^\)]*\))'
            )
            m = pat2.search(text)
        if not m:
            continue
        # walk back to nearest footprint or legacy module block
        start = text.rfind("(footprint ", 0, m.start())
        start_mod = text.rfind("(module ", 0, m.start())
        if start_mod > start:
            start = start_mod
        if start < 0:
            continue
        # find matching close — naive paren depth from start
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
        text = text[:start] + repl_footprint(block, dx, dy, drot) + text[end:]
    return text


def _drc_count(pcb_path: Path) -> tuple[int | None, str]:
    """Return (violation_count, msg). None count means DRC could not run."""
    report = pcb_path.with_suffix(".drc.json")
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
                str(pcb_path),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        return None, f"drc_exec:{e}"
    if not report.exists():
        return None, r.stderr[-500:] or f"drc_rc={r.returncode}"
    try:
        data = json.loads(report.read_text())
    except json.JSONDecodeError:
        return None, "bad_drc_json"
    # KiCad 9/10 json: violations list
    viol = data.get("violations") or data.get("errors") or []
    n = len(viol) if isinstance(viol, list) else int(data.get("num_violations", 0) or 0)
    return n, f"violations={n}"


def _drc_ok(
    pcb_path: Path,
    *,
    baseline: int | None = None,
    slack: int = 0,
) -> tuple[bool, str]:
    """Pass if zero violations, or (when baseline given) within slack of source.

    Many example boards already trip modern KiCad DRC (legacy mask/clearance).
    Relative gate keeps useful placement variants without requiring a clean source.
    """
    n, msg = _drc_count(pcb_path)
    if n is None:
        return False, msg
    if baseline is None:
        return n == 0, msg
    limit = baseline + max(0, slack)
    return n <= limit, f"{msg} baseline={baseline} slack={slack}"


def generate_from_chain(
    chain_path: Path,
    pcb_src: Path,
    *,
    n_good: int = 8,
    n_bad: int = 1,
    seed: int = 0,
) -> list[dict]:
    rng = random.Random(seed)
    chain = json.loads(chain_path.read_text())
    text0 = pcb_src.read_text(encoding="utf-8", errors="replace")
    refs = [p["ref"] for p in chain["parts"] if p.get("ref")]
    # Prefer passives for perturbation
    passives = [r for r in refs if re.match(r"^[LCR]\d+", r)]
    if not passives:
        passives = refs[:12]

    plans: list[tuple[str, dict[str, tuple[float, float, float]]]] = []
    # Anchor: identity placement (must pass relative DRC after Cu strip)
    plans.append(("anchor_0", {}))
    # (a) small perturbations on a few passives only (avoid courtyard pile-ups)
    n_pert = max(1, n_good // 2)
    for i in range(n_pert):
        moves = {}
        subset = passives[:] if len(passives) <= 3 else rng.sample(passives, k=min(3, len(passives)))
        for r in subset:
            moves[r] = (
                rng.uniform(-1.0, 1.0) * rng.choice([0.05, 0.1, 0.15]),
                rng.uniform(-1.0, 1.0) * rng.choice([0.05, 0.1, 0.15]),
                rng.uniform(-5, 5),
            )
        plans.append((f"pert_{i}", moves))
    # (b) rule-driven spacing / orientation on 1–2 parts
    n_rule = max(1, n_good - n_pert)
    for i in range(n_rule):
        moves = {}
        subset = passives[:2] if passives else []
        for j, r in enumerate(subset):
            spacing = 0.1 + 0.05 * i
            ang = 90.0 if (j + i) % 2 else 0.0
            moves[r] = (spacing if j % 2 == 0 else 0.0, spacing if j % 2 else 0.0, ang)
        plans.append((f"rule_{i}", moves))
    # (c) deliberate bad (~10%)
    for i in range(n_bad):
        moves = {}
        for r in passives[:3]:
            moves[r] = (rng.uniform(2.5, 5.0), rng.uniform(2.5, 5.0), rng.uniform(0, 180))
        # couple inductors parallel
        Ls = [r for r in passives if r.startswith("L")]
        if len(Ls) >= 2:
            moves[Ls[0]] = (0.0, 0.0, 0.0)
            moves[Ls[1]] = (0.35, 0.0, 0.0)  # parallel close
        plans.append((f"bad_{i}", moves))

    SAMPLES.mkdir(parents=True, exist_ok=True)
    # Baseline DRC on copper-stripped source (same gate as candidates).
    base_dir = SAMPLES / f"_baseline_{uuid.uuid4().hex[:8]}"
    base_dir.mkdir(parents=True, exist_ok=True)
    base_pcb = base_dir / "board.kicad_pcb"
    base_pcb.write_text(_strip_toplevel_copper(text0))
    baseline_n, baseline_msg = _drc_count(base_pcb)
    # Clean up baseline scratch; keep count only.
    for p in base_dir.iterdir():
        p.unlink()
    base_dir.rmdir()
    if baseline_n is None:
        baseline_n = 0

    results = []
    for tag, moves in plans:
        sid = f"{chain['repo'].replace('/','_')}__{chain['chain_id']}__{tag}__{uuid.uuid4().hex[:8]}"
        sdir = SAMPLES / sid
        sdir.mkdir(parents=True, exist_ok=True)
        new_text = _strip_toplevel_copper(_mutate_pcb_text(text0, moves))
        pcb_out = sdir / "board.kicad_pcb"
        pcb_out.write_text(new_text)
        placement = {
            "family": {
                "repo": chain["repo"],
                "chain": chain["chain_id"],
                "generator": tag.split("_")[0],
                "tag": tag,
            },
            "moves_mm_deg": {k: {"dx": v[0], "dy": v[1], "drot": v[2]} for k, v in moves.items()},
            "license": chain.get("license"),
            "band": chain.get("band"),
            "source_pcb": str(pcb_src),
            "drc_baseline": baseline_n,
            "drc_baseline_msg": baseline_msg,
        }
        (sdir / "placement.json").write_text(json.dumps(placement, indent=2))
        # Keep chain traces, then enrich with zones and placed-part records.
        routes = dict(chain.get("routes") or {})
        (sdir / "routes.json").write_text(json.dumps(routes, indent=2))
        # Modest slack for DRC noise; bad_* variants stay strict (no slack)
        slack = 0 if tag.startswith("bad_") else max(2, int(0.05 * (baseline_n or 0)))
        ok, msg = _drc_ok(pcb_out, baseline=baseline_n, slack=slack)
        enrich_generated_sample(sdir, source_pcb=pcb_src, restore_zones=True)
        meta = {"id": sid, "drc_ok": ok, "drc_msg": msg, **placement["family"]}
        (sdir / "meta.json").write_text(json.dumps(meta, indent=2))
        results.append(meta)
        if not ok:
            # keep failed samples tagged but mark drop
            (sdir / "DROPPED").write_text(msg)
    return results


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Generate placement variants from reference chains")
    ap.add_argument(
        "--chain",
        type=str,
        default=None,
        help="Only process this chain JSON basename or glob (e.g. mlab-modules__RFSWITCH01_rf_switch.json)",
    )
    ap.add_argument("--n-good", type=int, default=None, help="Override good variant count")
    ap.add_argument("--n-bad", type=int, default=None, help="Override bad variant count")
    args = ap.parse_args()

    # Map chain json → pcb path via board_path field
    all_meta = []
    chains = sorted(REF_CHAINS.glob("*.json"))
    if args.chain:
        chains = [c for c in chains if args.chain in c.name]
        if not chains:
            raise SystemExit(f"no chain matched --chain {args.chain!r} under {REF_CHAINS}")
    for cj in chains:
        chain = json.loads(cj.read_text())
        pcb = Path(chain["board_path"])
        if not pcb.is_absolute():
            pcb = ROOT / pcb
        if not pcb.exists():
            print("skip missing pcb", pcb)
            continue
        # fewer variants for large boards
        n_fp = chain.get("n_footprints_total", 50)
        n_good = args.n_good if args.n_good is not None else (4 if n_fp > 200 else 8)
        n_bad = args.n_bad if args.n_bad is not None else 1
        print(f"generate {cj.name} n_good={n_good} n_bad={n_bad}")
        metas = generate_from_chain(cj, pcb, n_good=n_good, n_bad=n_bad, seed=hash(cj.name) % 10_000)
        all_meta.extend(metas)
    summary = {
        "n": len(all_meta),
        "drc_pass": sum(1 for m in all_meta if m["drc_ok"]),
        "drc_fail": sum(1 for m in all_meta if not m["drc_ok"]),
    }
    (SAMPLES / "generate_summary.json").write_text(json.dumps({"summary": summary, "items": all_meta}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
