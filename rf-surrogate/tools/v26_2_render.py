#!/usr/bin/env python3
"""Render recovered boards with fixed, masked and target parts in different colours."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v26_2_clean"
OUT = ROOT / "out" / "v26_2" / "recovered"


def _xy(part: dict) -> tuple[float, float]:
    return float(part.get("x_mm") or 0.0), float(part.get("y_mm") or 0.0)


def render_graph(graph: dict, dest: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 8))
    outline = (graph.get("outline") or {}).get("panel_outlines") or []
    if not outline:
        ring = (graph.get("outline") or {}).get("outline") or []
        outline = [{"outline": ring}]
    for rec in outline:
        pts = rec.get("outline") or []
        if len(pts) >= 3:
            ax.add_patch(
                MplPolygon(pts, closed=True, fill=False, edgecolor="#444444", linewidth=1.0)
            )
    for part in graph.get("parts") or []:
        x, y = _xy(part)
        if part.get("ignored"):
            color = "#9e9e9e"
            marker = "x"
        elif part.get("masked"):
            color = "#d62728"
            marker = "s"
        elif part.get("fixed") or part.get("locked"):
            color = "#1f77b4"
            marker = "D"
        elif part.get("placement_target"):
            color = "#2ca02c"
            marker = "o"
        else:
            color = "#bbbbbb"
            marker = "."
        ax.scatter([x], [y], c=color, marker=marker, s=28, zorder=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title)
    ax.set_xlabel("x mm")
    ax.set_ylabel("y mm")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(dest, dpi=120)
    plt.close(fig)


def main() -> None:
    recovered = json.loads((ROOT / "out" / "v26_2" / "recovered_boards.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for rec in recovered.get("boards") or []:
        gid = rec["id"][:180]
        graph = json.loads((DATA / "graphs" / f"{gid}.json").read_text())
        stem = rec["pcb"].replace("/", "__").replace(" ", "_")
        dest = OUT / f"{rec['design_id']}_{stem}.png"
        render_graph(
            graph,
            dest,
            f"{rec['design_id']} {rec.get('decision')} masked={rec.get('n_masked')}",
        )
        n += 1
        print(dest.relative_to(ROOT), flush=True)
    print(f"rendered {n}")


if __name__ == "__main__":
    main()
