#!/usr/bin/env python3
"""Collect distinct finished KiCad boards for v24 placement training."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "v24_netplace"
BOARD_DIR = OUT / "boards"
EXCLUDE_RE = re.compile(r"(?i)(sdr-repeater|sdr_repeater|openht)")
KEEP_FAMILY_RE = re.compile(r"(?i)(linht|meshsat)")
SKIP_PATH_RE = re.compile(
    r"(?i)(before-routing|preroute|unrouted|_autosave|backup|"
    r"/qa/|/tests?/|/fixtures?/|/samples/.*/tests/|"
    r"block_check|/tools/newstroke|/font\.kicad_pcb)"
)
SKIP_UNFINISHED_RE = re.compile(r"(?i)(before-routing|preroute|unrouted|_autosave|backup)")
OPEN_LICENSES = {
    "mit",
    "mit license",
    "apache-2.0",
    "apache license 2.0",
    "gpl-2.0",
    "gpl-3.0",
    "gnu general public license v3.0",
    "gnu general public license v2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "bsd 3-clause \"new\" or \"revised\" license",
    "cern-ohl-p-2.0",
    "cern-ohl-s-2.0",
    "cern-ohl-w-2.0",
    "cern-ohl-1.2",
    "cern open hardware licence version 2 - strongly reciprocal",
    "cern open hardware licence version 2 - permissive",
    "cern open hardware licence version 2 - weakly reciprocal",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "cc-by-nc-sa-4.0",
    "cc0-1.0",
    "cc0 1.0 universal",
    "isc",
    "unlicense",
    "tapr-ohl-1.0",
}
RF_HINT = re.compile(
    r"(?i)(rf|lna|sdr|uhf|vhf|antenna|radio|transceiver|filter|433|868|915|"
    r"lora|wifi|ism|mixer|hf\b|gnss|gps)"
)


def run(cmd, cwd=None, timeout=120):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def sniff_license_text(text: str) -> str:
    t = text[:2500].lower()
    if "cc0 1.0" in t or "creative commons legal code cc0" in t:
        return "CC0-1.0"
    if "attribution-noncommercial-sharealike" in t:
        return "CC-BY-NC-SA-4.0"
    if "attribution-sharealike" in t:
        return "CC-BY-SA-4.0"
    if "attribution 4.0" in t or "cc-by-4.0" in t:
        return "CC-BY-4.0"
    if "cern open hardware" in t:
        return "CERN-OHL"
    if "tapr open hardware license" in t:
        return "TAPR-OHL-1.0"
    if "apache license" in t:
        return "Apache-2.0"
    if "gnu general public license" in t and "version 3" in t:
        return "GPL-3.0"
    if "gnu general public license" in t:
        return "GPL-2.0"
    if "permission is hereby granted, free of charge" in t:
        return "MIT"
    if "bsd 2-clause" in t or "bsd-2-clause" in t:
        return "BSD-2-Clause"
    if "redistribution and use in source and binary" in t:
        return "BSD-3-Clause"
    if "permission to use, copy, modify, and/or distribute" in t:
        return "ISC"
    return ""


def license_near(pcb: Path) -> str:
    cur = pcb.parent
    for _ in range(8):
        for name in (
            "LICENSE",
            "LICENSE.txt",
            "LICENSE.md",
            "LICENCE",
            "COPYING",
            "LICENSE-HARDWARE",
        ):
            p = cur / name
            if p.is_file() and p.stat().st_size < 250000:
                sniffed = sniff_license_text(p.read_text(errors="replace"))
                if sniffed:
                    return sniffed
        if cur == ROOT or cur.parent == cur:
            break
        cur = cur.parent
    return ""


def is_open_license(lic: str) -> bool:
    key = (lic or "").strip().lower()
    if not key or key in {"unknown-local", "noassertion", "other", "none"}:
        return False
    if key in OPEN_LICENSES:
        return True
    return any(tok in key for tok in ("mit", "gpl", "cern", "bsd", "apache", "cc-by", "cc0", "tapr"))


def cheap_part_count(pcb: Path) -> int:
    text = pcb.read_text(encoding="utf-8", errors="replace")
    return text.count("(footprint ") + text.count("(module ")


def local_index() -> dict:
    index = {}
    idx = ROOT / "refs" / "index.csv"
    if idx.exists():
        with idx.open() as f:
            for rec in csv.DictReader(f):
                index[rec.get("local_dir") or ""] = rec
    return index


def consider_pcb(pcb: Path, repo: str, commit: str, license_hint: str, source: str) -> dict | None:
    rel = str(pcb.relative_to(ROOT))
    blob = f"{rel} {repo}"
    keep_family = bool(KEEP_FAMILY_RE.search(blob))
    if EXCLUDE_RE.search(blob):
        return None
    if keep_family:
        if SKIP_UNFINISHED_RE.search(rel):
            return None
    elif SKIP_PATH_RE.search(rel):
        return None
    if "kicad-source-mirror" in rel and "/demos/" not in rel.replace("\\", "/"):
        return None
    if pcb.stat().st_size < 2000:
        return None
    n_parts = cheap_part_count(pcb)
    if n_parts < 4:
        return None
    if n_parts > 400 and not keep_family:
        return None
    lic = license_hint if is_open_license(license_hint) else license_near(pcb)
    if not is_open_license(lic):
        return None
    return {
        "id": rel.replace("/", "__"),
        "pcb": rel,
        "repo": repo,
        "commit": commit,
        "license": lic,
        "source": source,
        "sha256": file_hash(pcb),
        "n_parts": n_parts,
        "rf_hint": bool(RF_HINT.search(blob)),
    }


def local_boards() -> list[dict]:
    rows = []
    refs = ROOT / "refs"
    index = local_index()
    if not refs.exists():
        return rows
    for pcb in refs.rglob("*.kicad_pcb"):
        repo_dir = pcb.relative_to(refs).parts[0]
        if repo_dir == "new_sources":
            parts = pcb.relative_to(refs).parts
            repo_dir = "/".join(parts[:2]) if len(parts) > 1 else repo_dir
        meta = index.get(pcb.relative_to(refs).parts[0]) or {}
        rec = consider_pcb(
            pcb,
            repo=meta.get("repo_url") or repo_dir,
            commit=meta.get("commit") or "",
            license_hint=meta.get("license") or "",
            source="local_refs",
        )
        if rec:
            rows.append(rec)
    return rows


def clone_boards() -> list[dict]:
    rows = []
    if not BOARD_DIR.exists():
        return rows
    for dest in sorted(BOARD_DIR.iterdir()):
        if not dest.is_dir():
            continue
        commit = ""
        r = run(["git", "rev-parse", "HEAD"], cwd=dest, timeout=20)
        if r.returncode == 0:
            commit = r.stdout.strip()
        repo = dest.name.replace("__", "/")
        lic = license_near(dest / "LICENSE") or license_near(next(dest.rglob("*.kicad_pcb"), dest / "x"))
        # license_near on a dummy path still walks dest if LICENSE exists
        if not lic:
            lic = license_near(dest / "dummy.kicad_pcb")
        for pcb in dest.rglob("*.kicad_pcb"):
            rec = consider_pcb(pcb, repo=repo, commit=commit, license_hint=lic, source="github_clone")
            if rec:
                rows.append(rec)
    return rows


def gh_search(query: str, limit: int = 50) -> list[dict]:
    r = run(
        ["gh", "api", f"search/repositories?q={query}&per_page={min(limit, 50)}"],
        timeout=60,
    )
    if r.returncode != 0:
        return []
    data = json.loads(r.stdout or "{}")
    out = []
    for item in data.get("items") or []:
        lic = ((item.get("license") or {}) or {}).get("spdx_id") or ""
        out.append(
            {
                "full_name": item.get("full_name"),
                "clone_url": item.get("clone_url"),
                "license": lic,
                "default_branch": item.get("default_branch") or "main",
            }
        )
    return out


def clone_repo(full_name: str, dest: Path) -> bool:
    if dest.exists():
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = run(
        ["git", "clone", "--depth", "1", f"https://github.com/{full_name}.git", str(dest)],
        timeout=90,
    )
    return r.returncode == 0


def harvested_from_clone(dest: Path, meta: dict) -> list[dict]:
    rows = []
    commit = ""
    r = run(["git", "rev-parse", "HEAD"], cwd=dest, timeout=20)
    if r.returncode == 0:
        commit = r.stdout.strip()
    lic = meta.get("license") or license_near(dest / "LICENSE") or license_near(dest / "dummy.kicad_pcb")
    for pcb in dest.rglob("*.kicad_pcb"):
        rec = consider_pcb(
            pcb,
            repo=meta.get("full_name") or dest.name.replace("__", "/"),
            commit=commit,
            license_hint=lic,
            source="github_clone",
        )
        if rec:
            rows.append(rec)
    return rows


def dedup(rows: list[dict]) -> list[dict]:
    """Keep every collected board path. Do not drop clones or revision copies."""
    uniq = []
    seen_path = set()
    rows = sorted(rows, key=lambda r: (0 if r.get("rf_hint") else 1, r.get("n_parts") or 0, r["pcb"]))
    for rec in rows:
        path = rec["pcb"]
        if path in seen_path:
            continue
        seen_path.add(path)
        uniq.append(rec)
    return uniq


def extra_clone(existing: set[str], budget_s: float = 20 * 60) -> list[dict]:
    queries = [
        "kicad+lna+pcb",
        "kicad+rf+pcb+license:mit",
        "kicad+sdr+hardware",
        "kicad+transceiver+pcb",
        "kicad+antenna+pcb",
        "kicad+mixer+pcb",
        "kicad+lora+pcb+license:mit",
        "kicad+uhf+pcb",
        "kicad+vhf+pcb",
        "topic:kicad+rf+license:gpl-3.0",
        "hackrf+kicad_pcb",
        "kicad+ism+radio+pcb",
        "filename:kicad_pcb+lna",
        "kicad+filter+pcb+rf",
        "topic:kicad+topic:pcb+radio",
    ]
    seen_repo = set(existing)
    candidates = []
    for q in queries:
        for item in gh_search(q, 50):
            name = item.get("full_name") or ""
            if not name or name in seen_repo:
                continue
            if EXCLUDE_RE.search(name):
                continue
            if name.lower() in {"kicad/kicad-source-mirror", "kicad/kicad"}:
                continue
            lic = item.get("license") or ""
            if lic and not is_open_license(lic) and lic.lower() not in {"other", "noassertion"}:
                continue
            seen_repo.add(name)
            candidates.append(item)
        time.sleep(0.3)

    rows = []
    t0 = time.time()
    for item in candidates:
        if time.time() - t0 > budget_s:
            break
        name = item["full_name"]
        dest = BOARD_DIR / name.replace("/", "__")
        if not clone_repo(name, dest):
            continue
        rows.extend(harvested_from_clone(dest, item))
    return rows


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--clone-budget-s", type=float, default=20 * 60)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    rows = local_boards() + clone_boards()
    uniq = dedup(rows)
    existing = set()
    for rec in uniq:
        existing.add(str(rec.get("repo") or ""))
    for dest in BOARD_DIR.iterdir() if BOARD_DIR.exists() else []:
        if dest.is_dir():
            existing.add(dest.name.replace("__", "/"))

    cloned_more = 0
    if not args.offline and len(uniq) < 200:
        extra = extra_clone(existing, budget_s=args.clone_budget_s)
        cloned_more = len({r["repo"] for r in extra})
        rows.extend(extra)
        uniq = dedup(rows)

    rf_n = sum(1 for r in uniq if r.get("rf_hint"))
    manifest = {
        "n_records_raw": len(rows),
        "n_distinct": len(uniq),
        "n_rf_hint": rf_n,
        "n_cloned_more_repos": cloned_more,
        "excluded": ["SDR-repeater", "OpenHT-hw"],
        "filter": {
            "min_parts": 4,
            "max_parts": 400,
            "open_license_required": True,
            "skip_kicad_qa": True,
            "skip_generated_variants": False,
            "keep_linht": True,
            "keep_meshsat_variants": True,
            "keep_clones": True,
        },
        "boards": uniq,
    }
    (OUT / "board_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("n_records_raw", "n_distinct", "n_rf_hint", "n_cloned_more_repos")}, indent=2))


if __name__ == "__main__":
    main()
