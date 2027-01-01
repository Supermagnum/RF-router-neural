"""Shared helpers for the v26 cleaned training-data rebuild."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "v26_clean"
OUT = ROOT / "out" / "v26_clean"
SAMPLES = ROOT / "samples"
MANIFEST = ROOT / "out" / "v24_netplace" / "board_manifest.json"
GRAPH_CACHE = ROOT / "out" / "v24_netplace" / "graphs"

PATH_RE = re.compile(r"/home/[^\"'\s]+")
USER_RE = re.compile(r"/home/([^/\"'\s]+)")
SECRET_RE = re.compile(
    r"(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16})"
)

REDISTRIBUTABLE = {
    "MIT",
    "MIT License",
    "BSD-2-Clause",
    "BSD-3-Clause",
    'BSD 3-Clause "New" or "Revised" License',
    "Apache-2.0",
    "CERN-OHL",
    "CERN-OHL-P-2.0",
    "CERN-OHL-S-2.0",
    "CERN-OHL-1.2",
    "CERN Open Hardware Licence Version 2 - Strongly Reciprocal",
    "CERN Open Hardware Licence Version 2 - Permissive",
    "Solderpad-Hardware-2.1",
    "GPL-2.0",
    "GPL-3.0",
    "GNU General Public License v3.0",
    "CC-BY-4.0",
    "CC-BY-SA-4.0",
    "CC-BY-NC-SA-4.0",
}

LICENSE_NORMALIZE = {
    "MIT License": "MIT",
    'BSD 3-Clause "New" or "Revised" License': "BSD-3-Clause",
    "GNU General Public License v3.0": "GPL-3.0",
    "CERN Open Hardware Licence Version 2 - Strongly Reciprocal": "CERN-OHL-S-2.0",
    "CERN Open Hardware Licence Version 2 - Permissive": "CERN-OHL-P-2.0",
    "CERN-OHL": "CERN-OHL",
}

NEW_SOURCES_REPO = {
    "kv4p_ht": "VanceVagell/kv4p-ht",
    "adsbee": "PantsForBirds/adsbee",
    "hackrf": "greatscottgadgets/hackrf",
    "pocketsdr": "osqzss/PocketSDR",
    "alicjamusial_lna": "alicjamusial/LNA",
    "anyleaf_elrs": "AnyLeaf/elrs-hardware",
    "ulna_lband": "cfbird/ULNA-Lband-2S",
    "satnogs_comms": "librespacefoundation/satnogs-comms-hardware",
    "limerfe": "myriadrf/LimeRFE",
    "sts1_rf_module": "SpaceTeam/STS1_RF_Module",
    "openlst_hw": "OpenLST/openlst-hw",
    "lna1109": "greatscottgadgets/hackrf",
}

LINHT_MARKERS = ("linht-hw", "linht_hw", "side-pcb", "side_pcb", "m17-project/linht-hw")
SDR_MARKERS = ("sdr-repeater", "sdr_repeater")
OPENHT_MARKERS = ("openht-hw", "openht_hw")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items() if k not in {"source_pcb_abs", "local_path"}}
    if isinstance(obj, list):
        return [sanitize_obj(v) for v in obj]
    if isinstance(obj, str):
        text = PATH_RE.sub("[local-path]", obj)
        return USER_RE.sub("[local-user]", text)
    return obj


def write_json(path: Path, obj: Any, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = sanitize_obj(obj)
    if indent is None:
        text = json.dumps(payload, separators=(",", ":")) + "\n"
    else:
        text = json.dumps(payload, indent=indent) + "\n"
    path.write_text(text)


def rel_to_root(path: Path | str) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(ROOT.resolve()))
    except Exception:
        text = str(path)
        marker = "/rf-surrogate/"
        if marker in text:
            return text.split(marker, 1)[1]
        return PATH_RE.sub("[local-path]", text)


def normalize_repo(repo: str) -> str:
    text = (repo or "").strip()
    text = text.replace("https://github.com/", "").replace("http://github.com/", "")
    text = text.replace("https://gitlab.com/", "").replace(".git", "")
    return text.strip("/")


def family_key_from_repo(repo: str, pcb: str = "", sample_id: str = "") -> str:
    blob = " ".join([repo or "", pcb or "", sample_id or ""]).lower()
    if any(m in blob for m in SDR_MARKERS):
        return "excluded/SDR-repeater"
    if any(m in blob for m in OPENHT_MARKERS):
        return "excluded/OpenHT-hw"
    if any(m in blob for m in LINHT_MARKERS):
        return "M17-Project/LinHT-hw"
    repo_n = normalize_repo(repo)
    if repo_n.startswith("new_sources/"):
        key = repo_n.split("/", 1)[1]
        repo_n = NEW_SOURCES_REPO.get(key, repo_n)
    if not repo_n:
        for key, canon in NEW_SOURCES_REPO.items():
            if f"new_sources/{key}" in blob or f"new_sources__{key}" in blob:
                repo_n = canon
                break
    if repo_n:
        return repo_n
    if "meshsat" in blob:
        return "meshsat/meshsat-fieldkit"
    return "unknown"


def canonical_repo(repo: str, pcb: str = "") -> str:
    return family_key_from_repo(repo, pcb, "")


def source_url(repo: str, pcb: str = "") -> str:
    canon = canonical_repo(repo, pcb)
    if canon.startswith("http"):
        return canon
    if "/" in canon and not canon.startswith("new_sources/"):
        if canon.startswith("librespacefoundation/"):
            return "https://gitlab.com/librespacefoundation/satnogs-comms/satnogs-comms-hardware"
        return f"https://github.com/{canon}"
    return ""


def is_linht(text: str) -> bool:
    blob = (text or "").lower()
    return any(m in blob for m in LINHT_MARKERS)


def is_sdr(text: str) -> bool:
    blob = (text or "").lower()
    return any(m in blob for m in SDR_MARKERS)


def license_allows_publish(license_name: str | None) -> bool:
    if not license_name:
        return False
    name = str(license_name).strip()
    if name in REDISTRIBUTABLE:
        return True
    norm = LICENSE_NORMALIZE.get(name, name)
    return norm in REDISTRIBUTABLE or name in REDISTRIBUTABLE


def looks_like_secret(text: str) -> bool:
    if SECRET_RE.search(text or ""):
        return True
    if PATH_RE.search(text or ""):
        return True
    return False
