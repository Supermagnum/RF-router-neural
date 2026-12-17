"""Minimal KiCad PCB sexp parser for footprints, nets, segments, vias, zones."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _tokenize(text: str) -> list[str]:
    token_re = re.compile(r'"([^"\\]|\\.)*"|[()]|[^\s()]+')
    out: list[str] = []
    for m in token_re.finditer(text):
        t = m.group(0)
        if t.startswith('"'):
            out.append(t[1:-1].encode("utf-8").decode("unicode_escape") if "\\" in t else t[1:-1])
        else:
            out.append(t)
    return out


_tokenize = _tokenize


def _parse(tokens: list[str], i: int = 0) -> tuple[Any, int]:
    if tokens[i] != "(":
        raise ValueError(f"expected '(' at {i}")
    i += 1
    if i >= len(tokens) or tokens[i] in ("(", ")"):
        raise ValueError("empty / bad list")
    head = tokens[i]
    i += 1
    items: list[Any] = [head]
    while i < len(tokens) and tokens[i] != ")":
        if tokens[i] == "(":
            child, i = _parse(tokens, i)
            items.append(child)
        else:
            items.append(tokens[i])
            i += 1
    if i >= len(tokens):
        raise ValueError("unclosed list")
    return items, i + 1


def parse_pcb(path: Path) -> list[Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    tokens = _tokenize(text)
    tree, _ = _parse(tokens, 0)
    return tree


def _find_all(node: Any, name: str) -> list[list[Any]]:
    out: list[list[Any]] = []
    if isinstance(node, list) and node:
        if node[0] == name:
            out.append(node)
        for ch in node[1:]:
            out.extend(_find_all(ch, name))
    return out


def _prop(node: list[Any], key: str, default: Any = None) -> Any:
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == key:
            return ch[1] if len(ch) > 1 else default
    return default


def _net_id(
    node: list[Any],
    default: int = -1,
    *,
    name_to_id: dict[str, int] | None = None,
    nets: dict[int, str] | None = None,
) -> int:
    """Resolve KiCad net forms: (net <id> \"name\"), (net <id>), or (net \"name\").

    Newer KiCad boards (e.g. version 20260206) often use name-only (net \"RF_OUT\")
    on pads/segments/vias with no numeric net table. When name_to_id is provided,
    string nets are assigned stable integer ids.
    """
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == "net":
            if len(ch) < 2:
                return default
            token = ch[1]
            try:
                return int(token)
            except (TypeError, ValueError):
                name = str(token)
                if name_to_id is None:
                    return default
                if name not in name_to_id:
                    nid = (max(name_to_id.values()) + 1) if name_to_id else 0
                    name_to_id[name] = nid
                    if nets is not None:
                        nets[nid] = name
                return name_to_id[name]
    return default


def _at(node: list[Any]) -> tuple[float, float, float]:
    for ch in node[1:]:
        if isinstance(ch, list) and ch and ch[0] == "at":
            x = float(ch[1])
            y = float(ch[2])
            rot = float(ch[3]) if len(ch) > 3 else 0.0
            return x, y, rot
    return 0.0, 0.0, 0.0


@dataclass
class Footprint:
    ref: str
    value: str
    path: str
    layer: str
    x: float
    y: float
    rot: float
    pads: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Board:
    path: str
    version: str
    footprints: list[Footprint]
    segments: list[dict[str, Any]]
    vias: list[dict[str, Any]]
    nets: dict[int, str]
    stackup_thickness_mm: float | None


def load_board(path: Path) -> Board:
    tree = parse_pcb(path)
    version = str(_prop(tree, "version", ""))
    thickness = None
    for g in _find_all(tree, "general"):
        t = _prop(g, "thickness")
        if t is not None:
            thickness = float(t)

    nets: dict[int, str] = {}
    name_to_id: dict[str, int] = {}
    # Top-level numeric net table when present: (net <id> "name")
    for n in _find_all(tree, "net"):
        if len(n) >= 3:
            try:
                nid = int(n[1])
                name = str(n[2])
                nets[nid] = name
                name_to_id[name] = nid
            except (TypeError, ValueError):
                pass

    fps: list[Footprint] = []
    for ch in tree[1:]:
        if not (isinstance(ch, list) and ch and ch[0] == "footprint"):
            continue
        ref = ""
        value = ""
        for pr in _find_all(ch, "property"):
            if len(pr) >= 3 and pr[1] == "Reference":
                ref = str(pr[2])
            if len(pr) >= 3 and pr[1] == "Value":
                value = str(pr[2])
        for ft in _find_all(ch, "fp_text"):
            if len(ft) >= 3 and ft[1] == "reference":
                ref = str(ft[2])
            if len(ft) >= 3 and ft[1] == "value":
                value = str(ft[2])
        x, y, rot = _at(ch)
        layer = str(_prop(ch, "layer", "F.Cu"))
        pads = []
        for pad in _find_all(ch, "pad"):
            if not isinstance(pad, list) or len(pad) < 4:
                continue
            px, py, prot = _at(pad)
            pads.append(
                {
                    "number": str(pad[1]),
                    "type": str(pad[2]),
                    "shape": str(pad[3]),
                    "x": x + px,  # approx; ignores rotation transform
                    "y": y + py,
                    "rot": rot + prot,
                    "net": _net_id(pad, name_to_id=name_to_id, nets=nets),
                    "size": _prop(pad, "size"),
                }
            )
        fps.append(
            Footprint(
                ref=ref,
                value=value,
                path=str(ch[1]) if len(ch) > 1 else "",
                layer=layer,
                x=x,
                y=y,
                rot=rot,
                pads=pads,
            )
        )

    segs = []
    for s in _find_all(tree, "segment"):
        st = next((c for c in s[1:] if isinstance(c, list) and c and c[0] == "start"), None)
        en = next((c for c in s[1:] if isinstance(c, list) and c and c[0] == "end"), None)
        if not st or not en:
            continue
        segs.append(
            {
                "x1": float(st[1]),
                "y1": float(st[2]),
                "x2": float(en[1]),
                "y2": float(en[2]),
                "width": float(_prop(s, "width", 0) or 0),
                "layer": str(_prop(s, "layer", "")),
                "net": _net_id(s, name_to_id=name_to_id, nets=nets),
            }
        )

    vias = []
    for v in _find_all(tree, "via"):
        at = next((c for c in v[1:] if isinstance(c, list) and c and c[0] == "at"), None)
        if not at:
            continue
        size_raw = _prop(v, "size", 0)
        drill_raw = _prop(v, "drill", 0)
        vias.append(
            {
                "x": float(at[1]),
                "y": float(at[2]),
                "size": float(size_raw if size_raw is not None else 0),
                "drill": float(drill_raw if drill_raw is not None else 0),
                "net": _net_id(v, name_to_id=name_to_id, nets=nets),
            }
        )

    return Board(
        path=str(path),
        version=version,
        footprints=fps,
        segments=segs,
        vias=vias,
        nets=nets,
        stackup_thickness_mm=thickness,
    )
