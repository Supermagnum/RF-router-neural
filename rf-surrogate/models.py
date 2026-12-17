"""Load vendor Touchstone models for the SDR-repeater RF cascade.

Parts live under ``models/<part>/``. Each part is exposed as ``skrf.Network``
objects keyed by operating state (switch path, DSA step, PA supply voltage).

Port conventions (from vendor READ_ME files):

* PE42820: P1=RFC, P2=RF1, P3=RF2
* PE4312:  P1=Pin, P2=Pout
* GRF5604: P1=RFin, P2=Vcc1, P3=Vcc2/RFout
  (terminate Vcc1 with the schematic feed network, or 50 Ohm as a fallback,
  to recover the RFin–RFout 2-port used for cascading)
* RDC-20-52-10W+: P1=IN, P2=OUT, P3=CPL FWD, P4=CPL REV
* LFCN-490+ / BPF-C141+: standard 2-port
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import skrf as rf

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
Z0 = 50.0

# Designator aliases used in RF-flow.md
PART_DIRS = {
    "PE42820": MODELS / "PE42820",
    "PE4312": MODELS / "PE4312",
    "GRF5604": MODELS / "GRF5604",
    "LFCN-490+": MODELS / "LFCN-490+",
    "BPF-C141+": MODELS / "BPF-C141+",
    "RDC-20-52-10W+": MODELS / "RDC-20-52-10W+",
}


def _matched_load(frequency: rf.Frequency, z0: float = Z0) -> rf.Network:
    """1-port matched termination (Gamma=0)."""
    s = np.zeros((len(frequency.f), 1, 1), dtype=complex)
    return rf.Network(frequency=frequency, s=s, z0=z0, name="Z0_load")


def terminate_ports(ntwk: rf.Network, port_indices: list[int], z0: float = Z0) -> rf.Network:
    """Terminate the given 0-based ports in ``z0`` and return the reduced Network."""
    out = ntwk
    # Terminate highest index first so remaining port indices stay stable.
    for idx in sorted(port_indices, reverse=True):
        load = _matched_load(out.frequency, z0=z0)
        out = rf.network.connect(out, idx, load, 0)
    return out


def _parse_vcc_token(token: str) -> float:
    """Parse ``2p5v`` / ``5p0v`` style tokens into volts."""
    m = re.fullmatch(r"(\d+)p(\d+)v", token.lower())
    if not m:
        raise ValueError(f"unrecognized Vcc token: {token}")
    return float(f"{m.group(1)}.{m.group(2)}")


def _parse_att_db(token: str) -> float:
    m = re.fullmatch(r"(\d+(?:\.\d+)?)dB", token, flags=re.IGNORECASE)
    if not m:
        raise ValueError(f"unrecognized attenuation token: {token}")
    return float(m.group(1))


def read_minicircuits_snp(path: Path) -> rf.Network:
    """Read Mini-Circuits Touchstone with frequency on its own line.

    scikit-rf rejects that layout; flatten into a standard Network in memory.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    freq_unit = "ghz"
    s_form = "ri"
    z0 = Z0
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            parts = s[1:].lower().split()
            # e.g. "# MHZ S DB R 50"
            if parts:
                freq_unit = parts[0]
            if "db" in parts:
                s_form = "db"
            elif "ma" in parts:
                s_form = "ma"
            else:
                s_form = "ri"
            if "r" in parts:
                i = parts.index("r")
                z0 = float(parts[i + 1])
            break

    scale = {"hz": 1.0, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}[freq_unit]

    freqs: list[float] = []
    blocks: list[list[float]] = []
    cur_f: float | None = None
    cur: list[float] = []

    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("!") or s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) == 1:
            if cur_f is not None:
                blocks.append(cur)
                freqs.append(cur_f)
            cur_f = float(toks[0]) * scale
            cur = []
        else:
            cur.extend(float(x) for x in toks)
    if cur_f is not None:
        blocks.append(cur)
        freqs.append(cur_f)

    if not freqs:
        raise ValueError(f"no frequency points in {path}")

    nvals = len(blocks[0])
    nports = int(round(np.sqrt(nvals / 2)))
    if nports * nports * 2 != nvals:
        raise ValueError(f"{path}: expected 2*N^2 values per freq, got {nvals}")

    s = np.zeros((len(freqs), nports, nports), dtype=complex)
    for fi, vals in enumerate(blocks):
        if len(vals) != nvals:
            raise ValueError(f"{path}: inconsistent value count at f={freqs[fi]}")
        flat = []
        it = iter(vals)
        for a, b in zip(it, it):
            if s_form == "db":
                mag = 10 ** (a / 20.0)
                flat.append(mag * np.exp(1j * np.deg2rad(b)))
            elif s_form == "ma":
                flat.append(a * np.exp(1j * np.deg2rad(b)))
            else:
                flat.append(complex(a, b))
        s[fi] = np.asarray(flat, dtype=complex).reshape(nports, nports)

    freq = rf.Frequency.from_f(freqs, unit="Hz")
    return rf.Network(frequency=freq, s=s, z0=z0, name=path.stem)


def load_touchstone(path: Path) -> rf.Network:
    """Load a Touchstone file, with Mini-Circuits multiline fallback."""
    try:
        return rf.Network(str(path))
    except (ValueError, OSError):
        return read_minicircuits_snp(path)


# ---------------------------------------------------------------------------
# Per-part loaders
# ---------------------------------------------------------------------------


def load_pe42820(models_dir: Path | None = None) -> dict[str, rf.Network]:
    """Return ``{"RF1": ntwk, "RF2": ntwk}`` (3-port, ON path in the key)."""
    d = models_dir or PART_DIRS["PE42820"]
    out: dict[str, rf.Network] = {}
    for path in sorted(d.glob("*.s3p")):
        m = re.search(r"_(RF[12])__", path.name, flags=re.IGNORECASE)
        if not m:
            continue
        key = m.group(1).upper()
        ntwk = load_touchstone(path)
        ntwk.name = f"PE42820_{key}"
        out[key] = ntwk
    if set(out) != {"RF1", "RF2"}:
        raise FileNotFoundError(f"expected RF1 and RF2 S3P under {d}, got {sorted(out)}")
    return out


def pe42820_through(ntwk_3p: rf.Network, path: str) -> rf.Network:
    """Reduce SPDT S3P to the ON through 2-port (RFC, RFx), unused port in 50 Ohm.

    ``path`` is ``RF1`` or ``RF2``. Port order of the result: (RFC, RFx).
    """
    path = path.upper()
    if path == "RF1":
        # terminate RF2 (index 2) -> ports (RFC, RF1)
        return terminate_ports(ntwk_3p, [2])
    if path == "RF2":
        # terminate RF1 (index 1) -> ports (RFC, RF2)
        return terminate_ports(ntwk_3p, [1])
    raise ValueError(f"path must be RF1 or RF2, got {path}")


def load_pe4312(models_dir: Path | None = None) -> dict[float, rf.Network]:
    """Return ``{attenuation_dB: Network}`` for each DSA step."""
    d = models_dir or PART_DIRS["PE4312"]
    out: dict[float, rf.Network] = {}
    for path in sorted(d.glob("*.s2p")):
        m = re.search(r"_(\d+(?:\.\d+)?)dB_", path.name, flags=re.IGNORECASE)
        if not m:
            continue
        att = float(m.group(1))
        ntwk = load_touchstone(path)
        ntwk.name = f"PE4312_{att:.2f}dB"
        out[att] = ntwk
    if not out:
        raise FileNotFoundError(f"no PE4312 S2P files under {d}")
    return dict(sorted(out.items()))


def load_grf5604(models_dir: Path | None = None) -> dict[float, rf.Network]:
    """Return ``{Vcc_volts: 3-port Network}`` keyed by supply voltage."""
    d = models_dir or PART_DIRS["GRF5604"]
    out: dict[float, rf.Network] = {}
    for path in sorted(d.glob("*.s3p")):
        m = re.search(r"_Vcc12_(\d+p\d+v)_", path.name, flags=re.IGNORECASE)
        if not m:
            continue
        vcc = _parse_vcc_token(m.group(1))
        ntwk = load_touchstone(path)
        ntwk.name = f"GRF5604_{vcc:.1f}V"
        out[vcc] = ntwk
    if not out:
        raise FileNotFoundError(f"no GRF5604 S3P files under {d}")
    return dict(sorted(out.items()))


def grf5604_rf_two_port(
    ntwk_3p: rf.Network,
    vcc1_term: rf.Network | float | None = None,
) -> rf.Network:
    """Reduce GRF5604 S3P to RFin–RFout by terminating Vcc1 (port 2).

    Per ``GRF5604_DC2322_READ_ME.txt`` / ADS 3-port guide:
    Port 1 = RFin, Port 2 = Vcc1, Port 3 = Vcc2/RFout.

    ``vcc1_term`` may be:
    * a 1-port ``Network`` (schematic feed: series choke to AC-bypassed rail)
    * a float resistance (Ohms) for a matched real termination
    * ``None`` → 50 Ohm (Bias-T Z0 used during S3P collection)
    """
    if vcc1_term is None:
        two = terminate_ports(ntwk_3p, [1], z0=Z0)
    elif isinstance(vcc1_term, (int, float)):
        two = terminate_ports(ntwk_3p, [1], z0=float(vcc1_term))
    else:
        if vcc1_term.nports != 1:
            raise ValueError("vcc1_term Network must be 1-port")
        term = vcc1_term
        if not np.allclose(term.f, ntwk_3p.f):
            term = term.interpolate(ntwk_3p.frequency, kind="linear", coords="polar")
        two = rf.network.connect(ntwk_3p, 1, term, 0)
    two.name = (ntwk_3p.name or "GRF5604") + "_RFin_RFout"
    return two


def load_lfcn490(models_dir: Path | None = None, unit: int = 1) -> rf.Network:
    d = models_dir or PART_DIRS["LFCN-490+"]
    path = d / f"LFCN-490+_Unit{unit}.s2p"
    if not path.is_file():
        raise FileNotFoundError(path)
    ntwk = load_touchstone(path)
    ntwk.name = f"LFCN-490+_Unit{unit}"
    return ntwk


def load_bpf_c141(models_dir: Path | None = None) -> rf.Network:
    """Load BPF-C141+ at +25 C only (other temps remain on disk unused)."""
    d = models_dir or PART_DIRS["BPF-C141+"]
    matches = list(d.glob("*Plus25degC*")) + list(d.glob("*Plus25*"))
    if not matches:
        raise FileNotFoundError(f"no +25C S2P under {d}")
    ntwk = load_touchstone(matches[0])
    ntwk.name = "BPF-C141+_25C"
    return ntwk


def load_rdc(models_dir: Path | None = None) -> rf.Network:
    """Load RDC-20-52-10W+ 4-port (IN/OUT/CPL FWD/CPL REV)."""
    d = models_dir or PART_DIRS["RDC-20-52-10W+"]
    path = d / "RDC-20-52-10W+.s4p"
    if not path.is_file():
        raise FileNotFoundError(path)
    ntwk = load_touchstone(path)
    ntwk.name = "RDC-20-52-10W+"
    return ntwk


def rdc_mainline(ntwk_4p: rf.Network) -> rf.Network:
    """Through path IN–OUT with both coupled ports terminated in 50 Ohm."""
    # Terminate CPL REV (3) then CPL FWD (2) -> remaining (IN, OUT)
    two = terminate_ports(ntwk_4p, [3, 2])
    two.name = "RDC_mainline"
    return two


def load_all(models_dir: Path | None = None) -> dict:
    """Load every part into a nested dict keyed by part then state."""
    root = models_dir or MODELS
    pe42820 = load_pe42820(root / "PE42820")
    pe4312 = load_pe4312(root / "PE4312")
    grf = load_grf5604(root / "GRF5604")
    return {
        "PE42820": pe42820,
        "PE4312": pe4312,
        "GRF5604": grf,
        "GRF5604_2port": {v: grf5604_rf_two_port(n) for v, n in grf.items()},
        "LFCN-490+": {"default": load_lfcn490(root / "LFCN-490+")},
        "BPF-C141+": {"25C": load_bpf_c141(root / "BPF-C141+")},
        "RDC-20-52-10W+": {"4port": load_rdc(root / "RDC-20-52-10W+")},
        "RDC_mainline": {"default": rdc_mainline(load_rdc(root / "RDC-20-52-10W+"))},
    }


if __name__ == "__main__":
    catalog = load_all()
    for part, states in catalog.items():
        print(f"{part}: {len(states)} state(s) -> {list(states)[:8]}{'...' if len(states) > 8 else ''}")
        sample = next(iter(states.values()))
        print(
            f"  sample nports={sample.nports} "
            f"f={sample.f[0]/1e6:.1f}-{sample.f[-1]/1e6:.1f} MHz "
            f"npts={len(sample.f)}"
        )
