# Design notes draft (pending schematic apply)

## Stability / models

- μ unknown above 2 GHz (GRF5604 S3P limit 10 MHz–2.000 GHz). Verify unconditional stability and OOB gain on the EVB / harmonic bench; do not extrapolate the S3P.
- Vendor Touchstone for match/stab inductors was not available unattended (Coilcraft / Würth download wall). Cascade used datasheet SRF+Q+pad RLC until S2P is placed under `PCB/analysis/models/vendor/<MPN>/`.

## openEMS / layout (harmonic rejection within 20 dB of schematic)

Coupling-sensitive pairs:

| Pair | Min spacing / orientation |
|------|---------------------------|
| PA output match ↔ RFIN (same can) | ≥ 8–10 mm edge–edge; orthogonal axes; shield wall / grounded fence between IN and OUT if the can allows |
| LPF input ↔ output (VHF L11–L13 / shunt C) | ≥ 1.5× body length between first and last L; 90° on adjacent air-cores; no shared copper pour under both ends |
| Lfeed ↔ match series L | 90° axes; ≥ 5 mm centers for WE-CAIR / 0807SQ |

Ground vias within 0.5 mm of pad: every shunt match C (C1/C2/C3), Lfeed return to VCC bypass, LF damper GND pad, stab/RFIN shunt returns, PE42820 RF GND paddle, GRF5604 EP. Air-core lands: via fence on both pad returns, not under the coil ID.

## VHF RFIN (frozen after MC re-centre)

5-element ladder (E24): **39 pF – 47 nH – 62 pF – 75 nH – 20 pF**
(MC N=500, 144–148 MHz average |S11|: p05/mean/p95 ≈ −26.2 / −19.0 / −13.9 dB; e2e Δ vs prior 5-elem ≤ 0.03 dB)
