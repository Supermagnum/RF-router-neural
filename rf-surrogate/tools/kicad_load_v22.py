"""Load a KiCad PCB with the existing parser.

KiCad 4/5 files store footprints as (module ...). The campaign parser only
collects top-level (footprint ...). For those files this helper writes a
temporary alias under out/goahead11/parse_cache/ and never edits the clone.
"""

from __future__ import annotations

from pathlib import Path

from kicad_pcb_parse import Board, load_board

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "out" / "goahead11" / "parse_cache"


def load_board_v22(path: Path) -> tuple[Board, dict]:
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    meta = {
        "path": str(path),
        "legacy_module_alias": False,
        "opened": False,
        "error": None,
    }
    try:
        board = load_board(path)
    except Exception as e:
        meta["error"] = f"{type(e).__name__}: {e}"
        raise

    if len(board.footprints) == 0 and "(module " in text:
        CACHE.mkdir(parents=True, exist_ok=True)
        alias = CACHE / (path.stem + "__module_alias.kicad_pcb")
        alias.write_text(text.replace("(module ", "(footprint "), encoding="utf-8")
        board = load_board(alias)
        board.path = str(path)
        meta["legacy_module_alias"] = True

    meta["opened"] = True
    meta["version"] = board.version
    meta["n_footprints"] = len(board.footprints)
    meta["n_segments"] = len(board.segments)
    meta["n_vias"] = len(board.vias)
    return board, meta
