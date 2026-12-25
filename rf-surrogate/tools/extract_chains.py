"""Extract RF-ish chains from example / target PCBs into JSON."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from kicad_pcb_parse import Board, Footprint, load_board

ROOT = Path(__file__).resolve().parents[1]
REF_CHAINS = ROOT / "reference" / "chains"
TARGET_CHAINS = ROOT / "target" / "chains"

RF_REF = re.compile(
    r"^(U|FL|J|L|C|R|FB|ATT|SW|Q)\d+",
    re.I,
)
RF_VALUE = re.compile(
    r"(?i)(grf5604|pe42820|pe4312|lfcn|bpf|saw|lna|sma|ufl|mmcx|rd0|ra07|"
    r"spf5189|sky133|gali|pga-?103|cc1200|sx12|atten|switch|filter)"
)


def _is_rf_part(fp: Footprint) -> bool:
    blob = f"{fp.ref} {fp.value} {fp.path}"
    if RF_VALUE.search(blob):
        return True
    # match/passives near PA: keep all L/C with RF-ish refs in match areas via value
    if re.match(r"^(L|C|R|FB)\d+", fp.ref, re.I) and fp.value:
        return True
    if re.match(r"^(U|FL|J|SW)\d+", fp.ref, re.I):
        return True
    return False


def _nearest_via(fp: Footprint, vias: list[dict], max_mm: float = 5.0) -> dict | None:
    best = None
    best_d = max_mm
    for v in vias:
        d = math.hypot(fp.x - v["x"], fp.y - v["y"])
        if d < best_d:
            best_d = d
            best = {**v, "distance_mm": d}
    return best


def board_to_chain_json(
    board: Board,
    *,
    repo: str,
    chain_id: str,
    band: str,
    license_tag: str,
    ordered_refs: list[str] | None = None,
    routed: bool = True,
) -> dict:
    fps = {f.ref: f for f in board.footprints if f.ref}
    rf_fps = [f for f in board.footprints if _is_rf_part(f)]
    if ordered_refs:
        parts = []
        for r in ordered_refs:
            f = fps.get(r)
            if f:
                parts.append(f)
    else:
        # spatial sort left-to-right as weak chain order
        parts = sorted(rf_fps, key=lambda f: (f.x, f.y))

    part_rows = []
    for f in parts:
        part_rows.append(
            {
                "ref": f.ref,
                "value": f.value,
                "footprint": f.path,
                "x": f.x,
                "y": f.y,
                "rotation": f.rot,
                "layer": f.layer,
                "pads": f.pads,
                "nearest_gnd_via": _nearest_via(f, board.vias),
            }
        )

    segs = board.segments if routed else []
    vias = board.vias if routed else []
    route = {
        "segments": segs,
        "vias": vias,
        "total_length_mm": sum(
            math.hypot(s["x2"] - s["x1"], s["y2"] - s["y1"]) for s in segs
        ),
        "n_segments": len(segs),
        "n_vias": len(vias),
    }

    board_path = Path(board.path)
    try:
        board_path_out = str(board_path.resolve().relative_to(ROOT))
    except ValueError:
        board_path_out = str(board_path)

    return {
        "repo": repo,
        "chain_id": chain_id,
        "band": band,
        "license": license_tag,
        "board_path": board_path_out,
        "kicad_version": board.version,
        "stackup_thickness_mm": board.stackup_thickness_mm,
        "ordered_refs": [p["ref"] for p in part_rows],
        "parts": part_rows,
        "net_names": board.nets,
        "routes": route,
        "routed": bool(segs or vias),
        "n_footprints_total": len(board.footprints),
        "n_rf_parts": len(part_rows),
    }


# Curated example boards (paths relative to refs/)
EXAMPLES = [
    {
        "repo": "M17-Project/LinHT-hw",
        "rel": "M17-Project__LinHT-hw/linht-hw.kicad_pcb",
        "chain": "uhf_fe",
        "band": "UHF",
        "license": "Other",
        "ordered": None,
    },
    {
        "repo": "countclankula/trx_2m_revA",
        "rel": "countclankula__trx_2m_revA/kicad/trx.kicad_pcb",
        "chain": "vhf_trx",
        "band": "VHF",
        "license": "NOASSERTION",
        "ordered": None,
    },
    {
        "repo": "uzzambutt/NorthernStudios-Low-Noise-Amplifier",
        "rel": "uzzambutt__NorthernStudios-Low-Noise-Amplifier/LNA/LNA.kicad_pcb",
        "chain": "lna",
        "band": "VHF+UHF",
        "license": "MIT",
        "ordered": None,
    },
    {
        "repo": "simonyiszk/70cm_preamp",
        "rel": "simonyiszk__70cm_preamp/70cm_preamp.kicad_pcb",
        "chain": "uhf_lna",
        "band": "UHF",
        "license": "NOASSERTION",
        "ordered": None,
    },
    {
        "repo": "mangobanaani/cirradio",
        "rel": "mangobanaani__cirradio/hardware/cirradio-devboard/cirradio-devboard.kicad_pcb",
        "chain": "uhf_fe",
        "band": "UHF",
        "license": "MIT",
        "ordered": None,
    },
    {
        "repo": "mlab-modules/RFSWITCH01",
        "rel": "mlab-modules__RFSWITCH01/hw/sch_pcb/RFSWITCH01.kicad_pcb",
        "chain": "rf_switch",
        "band": "UHF",
        "license": "GPL-3.0",
        "ordered": None,
    },
    {
        "repo": "zeroerrata/wideband-lna-433",
        "rel": "zeroerrata__wideband-lna-433/kicad/wideband_lna_saw433.kicad_pcb",
        "chain": "lna_433",
        "band": "UHF",
        "license": "CERN-OHL-P-2.0",
        "ordered": None,
    },
    {
        "repo": "do1xx/sawfilter-mini-open",
        "rel": "do1xx__sawfilter-mini-open/hardware/3030/sawfilter-mini-3030-open.kicad_pcb",
        "chain": "saw",
        "band": "UHF",
        "license": "Other",
        "ordered": None,
    },
    {
        "repo": "Zachnad0/KICAD_VHF-FM-2m-TxRx-STM32",
        "rel": "Zachnad0__KICAD_VHF-FM-2m-TxRx-STM32/VHF-FM-2m-TxRx-STM32.kicad_pcb",
        "chain": "vhf_rx",
        "band": "VHF",
        "license": "MIT",
        "ordered": None,
    },
    {
        "repo": "WA1CYB/SDR_Gen2",
        "rel": "WA1CYB__SDR_Gen2/AMSAT_SDR.kicad_pcb",
        "chain": "vhf_sdr",
        "band": "VHF",
        "license": "MIT",
        "ordered": None,
    },
    {
        "repo": "rigplane/rig-iq",
        "rel": "rigplane__rig-iq/kicad/rig-iq-lite/rig-iq-lite.kicad_pcb",
        "chain": "vu_lite",
        "band": "VHF+UHF",
        "license": "CERN-OHL-S-2.0",
        "ordered": None,
    },
    {
        "repo": "meshsat/meshsat-fieldkit",
        "rel": "meshsat__meshsat-fieldkit/v2/ecad/pcb-e2-rfjunction/pcb-e2-rfjunction.kicad_pcb",
        "chain": "rfjunction",
        "band": "VHF+UHF",
        "license": "CERN-OHL-S-2.0",
        "ordered": None,
    },
    {
        "repo": "Isno-Open/OpenSuperRF",
        "rel": "Isno-Open__OpenSuperRF/hardware/super/isno-super-v1.0.kicad_pcb",
        "chain": "uhf_super",
        "band": "UHF",
        "license": "CERN-OHL-S-2.0",
        "ordered": None,
    },
    {
        "repo": "wa1hco/Synthesizer-VHF",
        "rel": "wa1hco__Synthesizer-VHF/hardware/Synthesizer-VHF.kicad_pcb",
        "chain": "vhf_synth",
        "band": "VHF",
        "license": "GPL-3.0",
        "ordered": None,
    },
    {
        "repo": "maelh/radio-frequency-prototype-boards",
        "rel": "maelh__radio-frequency-prototype-boards/RF_ProtoBoard/RF_ProtoBoard.kicad_pcb",
        "chain": "rf_proto",
        "band": "VHF+UHF",
        "license": "BSD-3-Clause",
        "ordered": None,
    },
    {
        "repo": "tejeez/rf-frontends",
        "rel": "tejeez__rf-frontends/70cm_2W_PA/70cm_pa.kicad_pcb",
        "chain": "uhf_pa",
        "band": "UHF",
        "license": "MIT",
        "ordered": None,
    },
    {
        "repo": "oresat/oresat-c3-rf",
        "rel": "oresat__oresat-c3-rf/KiCad/amp-PA-GRF5504-with-detect.kicad_pcb",
        "chain": "uhf_pa",
        "band": "UHF",
        "license": "MIT",
        "ordered": None,
    },
]


def extract_all() -> dict:
    refs = ROOT / "refs"
    REF_CHAINS.mkdir(parents=True, exist_ok=True)
    TARGET_CHAINS.mkdir(parents=True, exist_ok=True)
    summary = {"examples": [], "target": None, "errors": []}

    for ex in EXAMPLES:
        path = refs / ex["rel"]
        if not path.exists():
            summary["errors"].append(f"missing {path}")
            continue
        try:
            board = load_board(path)
            data = board_to_chain_json(
                board,
                repo=ex["repo"],
                chain_id=ex["chain"],
                band=ex["band"],
                license_tag=ex["license"],
                ordered_refs=ex["ordered"],
                routed=True,
            )
            out = REF_CHAINS / f"{ex['repo'].replace('/', '__')}_{ex['chain']}.json"
            out.write_text(json.dumps(data, indent=2))
            summary["examples"].append(
                {
                    "file": str(out.relative_to(ROOT)),
                    "n_rf": data["n_rf_parts"],
                    "routed": data["routed"],
                    "n_seg": data["routes"]["n_segments"],
                }
            )
        except Exception as e:
            summary["errors"].append(f"{ex['repo']}: {e}")

    # Target — unrouted by definition for training exclusion
    tpath = ROOT / "target" / "sdr-repeater.kicad_pcb"
    board = load_board(tpath)
    # Prefer known PA / switch refs if present
    prefer = [
        r
        for r in [
            "U1",
            "U2",
            "U5",
            "U6",
            "U7",
            "U8",
            "FL1",
            "J1",
            "L1",
            "L2",
            "L3",
            "L4",
            "L5",
            "L6",
            "L7",
            "L8",
            "L9",
            "L10",
            "L11",
            "L12",
            "L13",
        ]
        if any(f.ref == r for f in board.footprints)
    ]
    data = board_to_chain_json(
        board,
        repo="Supermagnum/SDR-repeater",
        chain_id="tx_rx_fe",
        band="VHF+UHF",
        license_tag="TARGET_EXCLUDED",
        ordered_refs=prefer or None,
        routed=False,
    )
    data["routes"] = {"segments": [], "vias": [], "total_length_mm": 0, "n_segments": 0, "n_vias": 0}
    data["routed"] = False
    data["note"] = "Target unrouted; excluded from training"
    tout = TARGET_CHAINS / "sdr-repeater_tx_rx_fe.json"
    tout.write_text(json.dumps(data, indent=2))
    summary["target"] = {"file": str(tout.relative_to(ROOT)), "n_rf": data["n_rf_parts"]}
    return summary


if __name__ == "__main__":
    s = extract_all()
    print(json.dumps(s, indent=2))
