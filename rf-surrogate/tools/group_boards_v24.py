#!/usr/bin/env python3
"""Assign group_id, design_id and training weights to the v24 board manifest.

Grouping uses board content: identical file hashes, near-identical footprint
sets, and near-identical pad-net signatures. Filename alone is not used.
All meshsat boards share one group for splitting. No board is removed.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from board_graph_v24 import build_graph  # noqa: E402

OUT = ROOT / "out" / "v24_netplace"
MANIFEST = OUT / "board_manifest.json"
GROUP_REPORT = OUT / "group_report.json"
CACHE = OUT / "graphs"


def compact_graph(g: dict) -> dict:
    for part in g["parts"]:
        cy = part.get("courtyard") or {}
        part["courtyard"] = {
            "w_mm": cy.get("w_mm"),
            "h_mm": cy.get("h_mm"),
            "bbox": cy.get("bbox"),
            "pts": [],
        }
        for pad in part.get("pads") or []:
            pad.pop("x_mm", None)
            pad.pop("y_mm", None)
    g.pop("keepouts", None)
    return g

# Near-identical copies share a design_id.
DESIGN_FP = 0.92
DESIGN_PAD = 0.90
# Revisions of the same design, or a near-identical netlist, share a group.
GROUP_FP = 0.75
GROUP_PAD = 0.70
GROUP_CAP = 0.10


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            self.p[ra] = rb
        elif self.r[ra] > self.r[rb]:
            self.p[rb] = ra
        else:
            self.p[rb] = ra
            self.r[ra] += 1


def jaccard(a: Counter, b: Counter) -> float:
    if not a and not b:
        return 1.0
    keys = set(a) | set(b)
    inter = sum(min(a[k], b[k]) for k in keys)
    union = sum(max(a[k], b[k]) for k in keys)
    return inter / union if union else 1.0


def norm_repo(repo: str) -> str:
    r = (repo or "").strip()
    r = r.replace("https://github.com/", "").replace("http://github.com/", "")
    r = r.replace(".git", "")
    return r.lower()


def is_meshsat(rec: dict) -> bool:
    blob = f"{rec.get('repo','')} {rec.get('pcb','')} {rec.get('id','')}".lower()
    return "meshsat" in blob


def is_linht(rec: dict) -> bool:
    blob = f"{rec.get('repo','')} {rec.get('pcb','')} {rec.get('id','')}".lower()
    return "linht" in blob


def load_graph(rec: dict) -> dict | None:
    pcb = ROOT / rec["pcb"]
    cache_p = CACHE / (rec["id"][:180] + ".json")
    if cache_p.exists():
        return json.loads(cache_p.read_text())
    if not pcb.exists():
        return None
    try:
        g = compact_graph(build_graph(pcb))
    except Exception as exc:
        print("graph fail", rec["pcb"], exc)
        return None
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(g) + "\n")
    return g


def signature_from_graph(g: dict) -> dict:
    fps: Counter = Counter()
    pads: Counter = Counter()
    refs: Counter = Counter()
    for part in g.get("parts") or []:
        fp = (part.get("footprint") or "").split(":")[-1]
        fps[fp] += 1
        refs[(part.get("reference") or "", fp, part.get("value") or "")] += 1
        for pad in part.get("pads") or []:
            pads[(fp, str(pad.get("number") or ""), pad.get("net_name") or "")] += 1
    return {
        "n_parts": len(g.get("parts") or []),
        "fps": fps,
        "pads": pads,
        "refs": refs,
    }


def signature_from_pcb(pcb: Path) -> dict | None:
    try:
        g = build_graph(pcb)
    except Exception as exc:
        print("parse fail", pcb, exc)
        return None
    return signature_from_graph(g)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def content_match(sig: dict, other: dict) -> tuple[float, float]:
    return jaccard(sig["fps"], other["fps"]), jaccard(sig["pads"], other["pads"])


def near_identical(fp_j: float, pad_j: float) -> bool:
    return fp_j >= DESIGN_FP and pad_j >= DESIGN_PAD


def revision_or_near(fp_j: float, pad_j: float) -> bool:
    return fp_j >= GROUP_FP and pad_j >= GROUP_PAD


def assign_ids(boards: list[dict], sigs: list[dict | None]) -> None:
    n = len(boards)
    groups = UnionFind(n)
    designs = UnionFind(n)

    sha_map: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(boards):
        sha_map[rec.get("sha256") or ""].append(i)
    for idxs in sha_map.values():
        for j in idxs[1:]:
            groups.union(idxs[0], j)
            designs.union(idxs[0], j)

    meshsat_idx = [i for i, rec in enumerate(boards) if is_meshsat(rec)]
    for j in meshsat_idx[1:]:
        groups.union(meshsat_idx[0], j)

    for i in range(n):
        if sigs[i] is None:
            continue
        for j in range(i + 1, n):
            if sigs[j] is None:
                continue
            fp_j, pad_j = content_match(sigs[i], sigs[j])
            same_repo = norm_repo(boards[i].get("repo") or "") == norm_repo(
                boards[j].get("repo") or ""
            )
            if near_identical(fp_j, pad_j):
                groups.union(i, j)
                designs.union(i, j)
            elif revision_or_near(fp_j, pad_j):
                # Same-repo revisions and cross-repo forks with a similar netlist.
                groups.union(i, j)
            elif same_repo and fp_j >= 0.85 and pad_j >= 0.60:
                groups.union(i, j)

    # Same design_id must stay inside one group_id.
    for i in range(n):
        for j in range(i + 1, n):
            if designs.find(i) == designs.find(j):
                groups.union(i, j)

    group_root_name: dict[int, str] = {}
    design_root_name: dict[int, str] = {}
    g_n = 0
    d_n = 0
    for i in range(n):
        gr = groups.find(i)
        if gr not in group_root_name:
            if any(is_meshsat(boards[k]) for k in range(n) if groups.find(k) == gr):
                group_root_name[gr] = "g_meshsat"
            else:
                g_n += 1
                group_root_name[gr] = f"g{g_n:04d}"
        dr = designs.find(i)
        if dr not in design_root_name:
            d_n += 1
            design_root_name[dr] = f"d{d_n:04d}"
        boards[i]["group_id"] = group_root_name[gr]
        boards[i]["design_id"] = design_root_name[dr]


def apply_weights(boards: list[dict]) -> dict:
    design_members: dict[str, list[int]] = defaultdict(list)
    group_designs: dict[str, set[str]] = defaultdict(set)
    for i, rec in enumerate(boards):
        design_members[rec["design_id"]].append(i)
        group_designs[rec["group_id"]].add(rec["design_id"])

    for rec in boards:
        n_copy = len(design_members[rec["design_id"]])
        rec["design_weight"] = 1.0 / n_copy
        rec["train_weight"] = rec["design_weight"]

    group_weight = {
        gid: float(len(dids)) for gid, dids in group_designs.items()
    }
    total = float(sum(group_weight.values()))
    meshsat_before = group_weight.get("g_meshsat", 0.0)
    file_share_before = (
        sum(1 for rec in boards if rec["group_id"] == "g_meshsat") / max(1, len(boards))
    )

    # Cap any group at 10 percent of the remaining total. Iterate because the
    # total shrinks when a group is scaled down.
    scales = {gid: 1.0 for gid in group_weight}
    for _ in range(20):
        effective = {gid: group_weight[gid] * scales[gid] for gid in group_weight}
        total_now = sum(effective.values()) or 1.0
        changed = False
        for gid, w in effective.items():
            cap = GROUP_CAP * total_now
            if w > cap + 1e-12:
                scales[gid] *= cap / w
                changed = True
        if not changed:
            break

    for rec in boards:
        rec["train_weight"] = rec["design_weight"] * scales[rec["group_id"]]

    effective = {gid: group_weight[gid] * scales[gid] for gid in group_weight}
    total_after = sum(effective.values()) or 1.0
    meshsat_after = effective.get("g_meshsat", 0.0)
    return {
        "n_designs": len(design_members),
        "n_groups": len(group_designs),
        "total_weight_before_cap": total,
        "total_weight_after_cap": total_after,
        "meshsat_file_share": file_share_before,
        "meshsat_weight_before": meshsat_before,
        "meshsat_share_before": meshsat_before / total if total else 0.0,
        "meshsat_weight_after": meshsat_after,
        "meshsat_share_after": meshsat_after / total_after if total_after else 0.0,
        "group_cap": GROUP_CAP,
        "group_scales": scales,
        "group_weight_before": group_weight,
        "group_weight_after": effective,
    }


def excluded_content_hits(boards: list[dict], sigs: list[dict | None]) -> dict:
    targets = {
        "SDR-repeater": ROOT / "target" / "sdr-repeater.kicad_pcb",
        "OpenHT-hw": ROOT / "refs" / "new_sources" / "openht_hw" / "OpenHT-RF" / "OpenHT-RF.kicad_pcb",
    }
    hits = {name: [] for name in targets}
    target_sigs = {}
    target_sha = {}
    for name, path in targets.items():
        if not path.exists():
            continue
        target_sha[name] = file_sha256(path)
        target_sigs[name] = signature_from_pcb(path)
    sha_index = defaultdict(list)
    for i, rec in enumerate(boards):
        sha_index[rec.get("sha256") or ""].append(i)
    for name, sha in target_sha.items():
        for i in sha_index.get(sha, []):
            hits[name].append({"id": boards[i]["id"], "reason": "identical_sha256"})
        tsig = target_sigs.get(name)
        if tsig is None:
            continue
        for i, sig in enumerate(sigs):
            if sig is None:
                continue
            fp_j, pad_j = content_match(sig, tsig)
            if near_identical(fp_j, pad_j) or (fp_j >= 0.98 and pad_j >= 0.98):
                rec = {
                    "id": boards[i]["id"],
                    "reason": "near_identical_content",
                    "fp_jaccard": fp_j,
                    "pad_jaccard": pad_j,
                }
                if rec["id"] not in {h["id"] for h in hits[name]}:
                    hits[name].append(rec)
    return {
        "targets": {k: str(v) for k, v in targets.items()},
        "sha256": target_sha,
        "hits": hits,
    }


def largest_groups(boards: list[dict], k: int = 10) -> list[dict]:
    by = defaultdict(list)
    for rec in boards:
        by[rec["group_id"]].append(rec)
    rows = []
    for gid, members in by.items():
        designs = sorted({m["design_id"] for m in members})
        rows.append(
            {
                "group_id": gid,
                "n_files": len(members),
                "n_designs": len(designs),
                "design_ids": designs,
                "example_pcbs": [m["pcb"] for m in members[:6]],
            }
        )
    rows.sort(key=lambda r: (-r["n_files"], r["group_id"]))
    return rows[:k]


def main() -> None:
    if not MANIFEST.exists():
        raise SystemExit("missing board_manifest.json")
    manifest = json.loads(MANIFEST.read_text())
    boards = manifest.get("boards") or []
    if len(boards) != 360:
        raise SystemExit(f"expected 360 boards, found {len(boards)}")

    sigs: list[dict | None] = []
    for rec in boards:
        g = load_graph(rec)
        sigs.append(signature_from_graph(g) if g else None)

    assign_ids(boards, sigs)
    weight_info = apply_weights(boards)
    content = excluded_content_hits(boards, sigs)

    missing_group = [b["id"] for b in boards if not b.get("group_id") or not b.get("design_id")]
    if missing_group:
        raise SystemExit(f"boards missing group/design: {missing_group[:5]}")
    if len(boards) != 360:
        raise SystemExit("board count changed")

    n_designs = len({b["design_id"] for b in boards})
    n_groups = len({b["group_id"] for b in boards})
    top = largest_groups(boards, 10)
    meshsat_n = sum(1 for b in boards if b["group_id"] == "g_meshsat")
    linht_groups = sorted({b["group_id"] for b in boards if is_linht(b)})

    manifest["n_files"] = 360
    manifest["n_designs"] = n_designs
    manifest["n_groups"] = n_groups
    manifest["grouping"] = {
        "design_fp_jaccard": DESIGN_FP,
        "design_pad_jaccard": DESIGN_PAD,
        "group_fp_jaccard": GROUP_FP,
        "group_pad_jaccard": GROUP_PAD,
        "filename_alone": False,
        "meshsat_one_group": True,
        "group_cap": GROUP_CAP,
    }
    manifest["weights"] = {
        "design_total_weight": 1.0,
        "meshsat_file_share": weight_info["meshsat_file_share"],
        "meshsat_share_before": weight_info["meshsat_share_before"],
        "meshsat_share_after": weight_info["meshsat_share_after"],
        "meshsat_weight_before": weight_info["meshsat_weight_before"],
        "meshsat_weight_after": weight_info["meshsat_weight_after"],
        "total_weight_before_cap": weight_info["total_weight_before_cap"],
        "total_weight_after_cap": weight_info["total_weight_after_cap"],
    }
    manifest["excluded_content_check"] = content
    manifest["boards"] = boards
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    report = {
        "n_files": 360,
        "n_designs": n_designs,
        "n_groups": n_groups,
        "n_meshsat_files": meshsat_n,
        "linht_groups": linht_groups,
        "largest_groups": top,
        "weights": manifest["weights"],
        "excluded_content_check": content,
        "n_graphs_missing": sum(1 for s in sigs if s is None),
    }
    GROUP_REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if k != "largest_groups"}, indent=2))
    print("largest_groups:")
    for row in top:
        print(
            f"  {row['group_id']}: files={row['n_files']} designs={row['n_designs']} "
            f"examples={row['example_pcbs'][:3]}"
        )


if __name__ == "__main__":
    main()
